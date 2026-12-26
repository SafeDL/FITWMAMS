"""Reconstruct observed states for the frozen exiD and inD cohorts."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ads.common.lanelet_native import WorldInput
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    FRAMES,
    occupancy_mask,
    tangent,
)
from process_dataset.shared.geometry import wrap


def _recorded_trace(scene, raw, *, present=None):
    """Reconstruct speed and controls with the same backward difference in both domains."""
    state = np.asarray(raw[: len(scene.size)], dtype=np.float64).transpose(1, 0, 2)
    speed = np.linalg.norm(state[..., 3:5], axis=-1)
    frames = np.arange(FRAMES)
    earlier = np.maximum(0, frames - 3)
    elapsed = np.maximum(frames - earlier, 1)[:, None] * DT
    acceleration = (speed - speed[earlier]) / elapsed
    yaw_rate = wrap(state[..., 2] - state[earlier, :, 2]) / elapsed
    if present is not None:
        # CaRL masks differences across entry and exit. VectorPlanner uses the raw trace.
        observed = present & present[earlier]
        acceleration = np.where(observed, acceleration, 0.0)
        yaw_rate = np.where(observed, yaw_rate, 0.0)
    slip = (yaw_rate * scene.size[None, :, 0] / (2 * np.maximum(speed, 0.3))).clip(
        -0.40, 0.40
    )
    steering = np.arctan(2 * np.tan(np.arcsin(slip)))
    return np.dstack((state[..., :3], speed, acceleration, steering))


def recorded_world(scene, raw):
    return SimpleNamespace(
        scene=scene,
        size=scene.size,
        trace=_recorded_trace(scene, raw),
        present=occupancy_mask(scene),
        frame=0,
    )


@lru_cache(maxsize=1)
def actor_slots(run, recording):
    with np.load(run / "slots/recordings" / f"{recording:02d}.npz") as payload:
        return payload["actors"]


def recorded_inputs(observations, row):
    """Reader for supervised observations within a Train window, never a simulator rollout."""
    scene, state, _ = observations.scene(row["recording_id"], row["slot_index"])
    present = occupancy_mask(scene)
    trace = _recorded_trace(scene, state, present=present)
    log = SimpleNamespace(
        scene=scene,
        size=scene.size,
        count=len(scene.size),
        trace=trace,
        present=present,
        frame=0,
    )
    return WorldInput(log)


def local_poses(poses, anchor):
    heading = anchor[2]
    offset = poses[..., :2] - anchor[:2]
    return np.stack(
        (
            offset @ tangent(heading),
            offset @ tangent(heading + np.pi / 2),
            wrap(poses[..., 2] - heading),
        ),
        axis=-1,
    )
