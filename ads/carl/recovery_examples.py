"""Encode paired CaRL adaptation decisions and measured near-boundary recoveries."""

import numpy as np

from ads.carl import base_adaptation as behavior
from ads.carl import native_base_adaptation as recovery
from ads.common.control import carl_action_commands
from ads.common.lanelet_native import due
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import FRAMES, tangent
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED


def examples(adapter, inputs, row, rng, *, assets):
    """Factual paired decisions and a legal near-curb recovery when feasible."""
    world = inputs.world
    log = world.trace[:, 0].copy()
    length = world.size[0, 0]
    adapter.reset(inputs, PolicyRandomContext("carl", SEED, "training", row["instance_id"]))
    # One general driving anchor plus one sampled with turning-rate emphasis.
    possible = np.asarray([f for f in range(5, FRAMES - 7) if due(f)])
    curvature = np.abs(wrap(log[possible + 3, 2] - log[possible - 3, 2]))
    curvature += .01
    nominal = int(rng.choice(possible))
    curvature[possible == nominal] = 0
    turning = int(rng.choice(possible, p=curvature / curvature.sum()))
    for frame, attempt_edge in ((nominal, False), (turning, False), (turning, True)):
        previous, second = behavior.previous_decision(frame), behavior.next_decision(frame)
        offset, heading = recovery.perturbation(world, log, frame, rng) if attempt_edge else (0., 0.)
        if attempt_edge and not offset:
            continue
        # Use physically consistent steering/speed observations from the reached
        # synthetic state at the second decision; never expose logged future poses as inputs.
        world.trace[:, 0] = log
        for t in range(frame - 2, frame + 1):
            world.trace[t, 0] = recovery.pose_offset(log[t], offset, heading)
        state = world.trace[frame, 0].copy()
        world.frame = frame
        adapter.action = behavior.targets(log, previous, frame, log[previous], length)
        first, _ = adapter.encode(inputs.build())
        first_label = behavior.targets(log, frame, second, state, length, lateral=offset, heading=heading)
        if attempt_edge:
            accel, rate = carl_action_commands(first_label, steering=state[5], speed=state[3], acceleration=state[4])
            for t in range(frame + 1, second + 1):
                world.trace[t, 0] = recovery.held_step(world.trace[t - 1, 0], accel, rate, length, assets)
        world.frame = second
        adapter.action = first_label
        next_features, _ = adapter.encode(inputs.build())
        later = world.trace[second, 0]
        lateral = (later[:2] - log[second, :2]) @ tangent(log[second, 2] + np.pi / 2)
        next_label = behavior.targets(log, second, behavior.next_decision(second), later, length,
                                      lateral=lateral, heading=wrap(later[2] - log[second, 2]))
        if attempt_edge:
            accel, rate = carl_action_commands(next_label, steering=later[5], speed=later[3], acceleration=later[4])
            for t in range(second + 1, frame + 6):
                world.trace[t, 0] = recovery.held_step(world.trace[t - 1, 0], accel, rate, length, assets)
            if not all(recovery.legal(world, t, world.trace[t, 0]) for t in range(frame, frame + 6)):
                world.trace[:, 0] = log
                continue
        future = world.trace[frame + 1:frame + 6, 0, :4].copy()
        future[:, :3] = local_poses(future[:, :3], state[:3])
        world.trace[:, 0] = log
        yield {**{k: np.stack((v, next_features[k])) for k, v in first.items()},
               "target": np.stack((first_label, next_label)), "future": future.astype(np.float32),
               "initial": state[3:].astype(np.float32), "hold": np.int64(second - frame),
               "length": np.float32(length), "frame": np.int64(frame),
               "perturbation": np.asarray((offset, heading), dtype=np.float32)}
