"""CaRL behavior cloning and 25 Hz execution alignment on exiD Train logs."""

import numpy as np
import torch
from torch.nn import functional as F

from ads.carl.repair_objective import actor
from ads.common.control import CARL_MAX_STEERING
from ads.common.curved_execution_loss import advance, constrain
from ads.common.lanelet_native import due
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.new_ads_admission import ACCEL_TAU, STEER_TAU
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import DT, FRAMES, tangent
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED


TRAINABLE = ("features_extractor.", "policy_head.", "dist_mu.", "dist_sigma.")


def next_decision(frame):
    return next(k for k in range(frame + 1, frame + 4) if due(k))


def previous_decision(frame):
    return next(k for k in range(frame - 1, max(frame - 4, -1), -1) if due(k))


def targets(log, frame, end, state, length, *, lateral=0., heading=0.):
    duration = (end - frame) * DT
    future = log[end]
    acceleration = (future[3] - log[frame, 3]) / duration
    count = end - frame
    accel_history = (1. - DT / (DT + ACCEL_TAU)) ** np.arange(1, count + 1)
    acceleration = (acceleration - accel_history.mean() * state[4]) / (1 - accel_history.mean())
    yaw_rate = wrap(future[2] - log[frame, 2]) / duration
    yaw_rate -= 1.45 * heading + .6 * lateral / max(state[3], 6.)
    slip = np.arcsin(np.clip(yaw_rate * length / (2 * max(state[3], .3)), -.3, .3))
    steering = np.arctan(2 * np.tan(slip))
    steer_response = DT / (DT + STEER_TAU) * DT / .1 * (count + 1) / 2
    target_steering = state[5] + (steering - state[5]) / steer_response
    return np.asarray((acceleration / (2.4 if acceleration >= 0 else 3.2),
                       target_steering / CARL_MAX_STEERING), np.float32).clip(-.98, .98)


def examples(adapter, inputs, row, rng):
    world = inputs.world
    log = world.trace[:, 0].copy()
    path = world.scene.paths[0]
    length = world.size[0, 0]
    anchors = [rng.integers(lo, hi) for lo, hi in ((6, 46), (46, 94), (94, 140))]
    if row["task"] != "free_mainline":
        keys = path.lane(path.to_frenet(log[:, :3])[:, 0])
        roles = [world.scene.graph.lanes[int(key)].role for key in keys]
        destination = {"through"} if row["task"] == "merge" else {"interchange", "offramp"}
        change = next(i for i, role in enumerate(roles) if role in destination)
        anchors += [change - 30, change - 15, change + 8]
    anchors = dict.fromkeys(next_decision(int(np.clip(frame, 5, FRAMES - 10)) - 1) for frame in anchors)
    adapter.reset(inputs, PolicyRandomContext(adapter.algorithm, SEED, "training", row["instance_id"]))
    for index, frame in enumerate(anchors):
        second = next_decision(frame)
        previous = previous_decision(frame)
        world.frame = frame
        adapter.action = targets(log, previous, frame, log[previous], length)
        lateral, heading = (float(rng.uniform(-.32, .32)), float(rng.uniform(-.028, .028))) if index % 2 else (0., 0.)
        state = log[frame].copy()
        state[:2] += lateral * tangent(state[2] + np.pi / 2)
        state[2] = wrap(state[2] + heading)
        if not world.scene.graph.on_road(state[:3], world.size[0]):
            state = log[frame].copy()
            lateral = heading = 0.
        world.trace[frame, 0] = state
        features, _ = adapter.encode(inputs.build())
        world.trace[frame, 0] = log[frame]
        first_action = targets(log, frame, second, state, length, lateral=lateral, heading=heading)
        adapter.action = targets(log, frame, second, log[frame], length)
        world.frame = second
        next_features, _ = adapter.encode(inputs.build())
        second_action = targets(log, second, next_decision(second), log[second], length)
        future = log[frame + 1:frame + 6].copy()
        decay = np.exp(-1.8 * DT * np.arange(1, 6))
        future[:, :2] += (lateral * decay)[:, None] * tangent(future[:, 2] + np.pi / 2)
        future[:, 2] = wrap(future[:, 2] + heading * decay)
        future[:, :3] = local_poses(future[:, :3], state[:3])
        yield {**{k: np.stack((v, next_features[k])) for k, v in features.items()},
               "target": np.stack((first_action, second_action)), "future": future[:, :4].astype(np.float32),
               "initial": state[3:].astype(np.float32), "hold": np.int64(second - frame),
               "length": np.float32(length), "frame": np.int64(frame),
               "perturbation": np.asarray((lateral, heading), np.float32)}


def aligned(action, initial, hold, length, control, limit):
    speed, acceleration, steering = initial.unbind(-1)
    yaw = torch.zeros_like(speed)
    position = torch.zeros_like(action[:, 0])
    requested_accel = acceleration
    requested_rate = steering
    prediction = []
    for step in range(5):
        replan = torch.ones_like(hold, dtype=torch.bool) if step == 0 else hold == step
        selected = action[:, int(step != 0)]
        raw = selected[:, 0] * torch.where(selected[:, 0] >= 0., 2.4, 3.2)
        raw = torch.where(speed + .1 * raw < 0., -speed - .75 * acceleration, raw).clamp(-3.2, 2.4)
        rate = (selected[:, 1] * CARL_MAX_STEERING - steering) / .1
        requested_accel = torch.where(replan, raw, requested_accel)
        requested_rate = torch.where(replan, rate, requested_rate)
        acceleration = acceleration + DT / (DT + ACCEL_TAU) * (requested_accel - acceleration)
        steering = steering + DT / (DT + STEER_TAU) * DT * requested_rate
        acceleration, steering = constrain(acceleration, steering, speed, control, limit)
        position, yaw, speed = advance(position, yaw, speed, acceleration, steering, length, limit)
        prediction.append(torch.cat((position, yaw[:, None], speed[:, None]), dim=1))
    return torch.stack(prediction, dim=1)


def objective(network, batch, control, speed_limit):
    observations = {k: batch[k].flatten(0, 1) for k in ("bev_semantics", "measurements", "value_measurements")}
    policy, _ = actor(network, observations)
    policy = policy.reshape(-1, 2, 2)
    scale = policy.new_tensor([1., 12.])
    cloning = F.smooth_l1_loss(scale * policy, scale * batch["target"], beta=.12)
    predicted = aligned(policy, batch["initial"], batch["hold"], batch["length"], control, speed_limit)
    difference = (predicted - batch["future"]) * policy.new_tensor([.5, 8., 14., 2.])
    execution = F.smooth_l1_loss(difference, torch.zeros_like(difference), beta=.15)
    return cloning + .65 * execution, {"action_cloning": cloning.detach(), "execution_alignment": execution.detach()}
