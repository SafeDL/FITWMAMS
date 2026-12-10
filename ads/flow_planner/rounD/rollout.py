"""Geometry checks and native evidence shared by rounD closed-loop experiments."""

import numpy as np

from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def layout(world):
    route = world.scene.paths[0]
    return int(world.scene.graph.classify(int(route.lane(world.scene.initial_s()[0]))))


def clean_before(world):
    """Exclude physically contaminated background prefixes before focal terminal."""
    trace = world.valid_trace()
    before = trace[:-1] if world.first_violation is not None else trace
    present = world.present[:len(before), 1:]
    sizes = np.broadcast_to(world.size[None, 1:], (*present.shape, 2))
    feasible = world.scene.graph.on_road(before[:, 1:, :3][present], sizes[present]).all()
    i, j = np.triu_indices(world.count - 1, 1)
    if len(i):
        gaps = oriented_box_gap(before[:, i + 1, :3], world.size[i + 1], before[:, j + 1, :3], world.size[j + 1])
        separated = ((gaps > 0) | ~(present[:, i] & present[:, j])).all()
        return bool(feasible and separated)
    return bool(feasible)


def write_labels(path, labels, item):
    # npz separates metadata from large native tensors and keeps all timestamps.
    if not labels:
        return
    frames, observations, poses, mask = zip(*labels)
    features = {key: np.stack([o["features"][key] for o in observations]) for key in observations[0]["features"]}
    np.savez_compressed(path, frames=frames, ego=np.stack(poses), valid=np.stack(mask),
                        offset=np.asarray([o["offset"] for o in observations]),
                        identity=item["instance_id"], **features)


def rollout_arrays(world):
    return dict(
        trace=world.valid_trace(),
        commands=world.commands[:world.frame],
        present=world.present[:world.frame + 1],
        takeovers=np.asarray([[r["frame"], r["slot"], r["support"]] for r in world.takeovers]),
        occupancy_release=world.occupancy_release,
        first_violation=-1 if world.first_violation is None else world.first_violation,
    )


def save_rollout(path, world):
    np.savez_compressed(path, **rollout_arrays(world))
