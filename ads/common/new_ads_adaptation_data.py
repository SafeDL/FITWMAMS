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


def recorded_world(scene, raw):
    state = raw[: len(scene.size)].transpose(1, 0, 2).astype(np.float64)
    speed = np.linalg.norm(state[..., 3:5], axis=-1)
    earlier = np.maximum(0, np.arange(FRAMES) - 3)
    elapsed = np.maximum(np.arange(FRAMES) - earlier, 1)[:, None] * DT
    acceleration = (speed - speed[earlier]) / elapsed
    yaw_rate = wrap(state[..., 2] - state[earlier, :, 2]) / elapsed
    slip = (yaw_rate * scene.size[None, :, 0] / (2 * np.maximum(speed, 0.3))).clip(-0.40, 0.40)
    steering = np.arctan(2 * np.tan(np.arcsin(slip)))
    trace = np.dstack((state[..., :3], speed, acceleration, steering))
    return SimpleNamespace(scene=scene, size=scene.size, trace=trace, present=occupancy_mask(scene), frame=0)


@lru_cache(maxsize=1)
def actor_slots(run, recording):
    with np.load(run / "slots/recordings" / f"{recording:02d}.npz") as payload:
        return payload["actors"]


def recorded_inputs(observations, row):
    """Reader for supervised observations within a Train window, never a simulator rollout."""
    scene, state, _ = observations.scene(row["recording_id"], row["slot_index"])
    state = np.asarray(state[: len(scene.size)], dtype=np.float64).transpose(1, 0, 2)
    present = occupancy_mask(scene)
    pose = state[..., :3]
    speed = np.linalg.norm(state[..., 3:5], axis=-1)
    previous = np.maximum(np.arange(FRAMES) - 3, 0)
    elapsed = np.maximum(np.arange(FRAMES) - previous, 1)[:, None] * DT
    contiguous = present & present[previous]
    acceleration = np.where(contiguous, (speed - speed[previous]) / elapsed, 0.0)
    yaw_rate = np.where(contiguous, wrap(pose[..., 2] - pose[previous, :, 2]) / elapsed, 0.0)
    slip = (yaw_rate * scene.size[None, :, 0] / (2 * np.maximum(speed, 0.3))).clip(-0.40, 0.40)
    steering = np.arctan(2 * np.tan(np.arcsin(slip)))
    trace = np.stack((pose[..., 0], pose[..., 1], pose[..., 2], speed, acceleration, steering), axis=-1)
    log = SimpleNamespace(
        scene=scene, size=scene.size, count=len(scene.size), trace=trace, present=present, frame=0
    )
    return WorldInput(log)


def local_poses(poses, anchor):
    heading = anchor[2]
    offset = poses[..., :2] - anchor[:2]
    return np.stack(
        (offset @ tangent(heading), offset @ tangent(heading + np.pi / 2), wrap(poses[..., 2] - heading)),
        axis=-1,
    )
