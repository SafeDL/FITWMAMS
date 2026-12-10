"""Train-only CaRL pose recovery and constrained following supervision."""

import numpy as np
import shapely
import torch
from torch.nn import functional as F

from ads.carl.base_adaptation import aligned, next_decision, previous_decision, targets
from ads.carl.repair_objective import actor
from ads.common.control import carl_action_commands
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.new_ads_admission import ACCEL_TAU, STEER_TAU
from ads.common.new_ads_cases import observed_constraint
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import DT, FRAMES, tangent
from process_dataset.shared.geometry import corners, wrap
from process_dataset.shared.recording_split import SEED
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def legal(world, frame, state):
    if not world.scene.graph.on_road(state[:3], world.size[0]):
        return False
    others = np.flatnonzero(world.present[frame, 1:]) + 1
    return all(oriented_box_gap(state[:3], world.size[0], world.trace[frame, i, :3], world.size[i]) > 0
               for i in others)


def pose_offset(state, lateral, heading):
    state = state.copy()
    state[:2] += lateral * tangent(state[2] + np.pi / 2)
    state[2] = wrap(state[2] + heading)
    return state


def perturbation(world, log, frame, rng):
    magnitude = rng.uniform(.5, 1.)
    heading = rng.uniform(-.025, .025)
    boundary = world.scene.graph.drivable.boundary
    best, best_gap = 0., boundary.distance(shapely.Polygon(corners(log[frame, :3], world.size[0])))
    for lateral in (magnitude, -magnitude):
        state = pose_offset(log[frame], lateral, heading)
        if legal(world, frame, state):
            gap = boundary.distance(shapely.Polygon(corners(state[:3], world.size[0])))
            if gap < best_gap and gap <= 1.:
                best, best_gap = lateral, gap
    return (best, heading) if best else (0., 0.)


def held_step(state, acceleration_request, rate, length, assets):
    x, y, yaw, speed, acceleration, steering = state
    acceleration += DT / (DT + ACCEL_TAU) * (acceleration_request - acceleration)
    acceleration = np.clip(acceleration, max(-speed / DT, -assets.control.brake_limit),
                           min(max(0., (assets.speed_limit - speed) / DT), assets.control.accel_limit))
    steering = np.clip(steering + DT / (DT + STEER_TAU) * DT * rate,
                       -assets.control.steering_limit, assets.control.steering_limit)
    beta = np.arctan(.5 * np.tan(steering))
    xy = np.array([x, y]) + DT * speed * tangent(yaw + beta)
    return np.r_[xy, wrap(yaw + 2 * DT * speed * np.sin(beta) / length), speed + DT * acceleration,
                 acceleration, steering]


def teach(adapter, inputs, frame, previous_action):
    world = inputs.world
    world.frame = frame
    adapter.action = previous_action
    features, _ = adapter.encode(inputs.build())
    teacher, _ = adapter.policy.predict(features)
    states = world.trace[frame]
    front = observed_constraint(states[:, None, :3], states[:, None, 3], world.present[frame, :, None],
                                world.size, crossing=False)[0]
    return features, teacher, bool(front and teacher[0] <= -.5)


def examples(adapter, inputs, row, rng, assets):
    world = inputs.world
    log = world.trace[:, 0].copy()
    length = world.size[0, 0]
    anchors = [rng.integers(lo, hi) for lo, hi in ((6, 46), (46, 94), (94, 140))]
    if row["task"] != "free_mainline":
        route = world.scene.paths[0]
        kinds = [world.scene.graph.lanes[int(k)].role for k in route.lane(route.to_frenet(log[:, :3])[:, 0])]
        target = {"through"} if row["task"] == "merge" else {"interchange", "offramp"}
        change = next(i for i, kind in enumerate(kinds) if kind in target)
        anchors += [change - 30, change - 15, change + 8]
    anchors = dict.fromkeys(next_decision(int(np.clip(f, 5, FRAMES - 10)) - 1) for f in anchors)
    adapter.reset(inputs, PolicyRandomContext(adapter.algorithm, SEED, "training", row["instance_id"]))
    for i, frame in enumerate(anchors):
        previous, second = previous_decision(frame), next_decision(frame)
        lateral, heading = perturbation(world, log, frame, rng) if i % 2 else (0., 0.)
        for t in range(previous - 2, frame + 1):
            world.trace[t, 0] = pose_offset(log[t], lateral, heading)
        state = world.trace[frame, 0].copy()
        last = targets(log, previous, frame, log[previous], length)
        features, teacher, brake = teach(adapter, inputs, frame, last)
        label = targets(log, frame, second, state, length, lateral=lateral, heading=heading)
        if lateral:
            label[1] = teacher[1]
            acceleration, rate = carl_action_commands(label, steering=state[5], speed=state[3], acceleration=state[4])
            for t in range(frame + 1, second + 1):
                world.trace[t, 0] = held_step(world.trace[t - 1, 0], acceleration, rate, length, assets)
            if not all(legal(world, t, world.trace[t, 0]) for t in range(frame, second + 1)):
                world.trace[:, 0] = log
                continue
        later = world.trace[second, 0]
        next_features, next_teacher, next_brake = teach(adapter, inputs, second, label)
        residual = later[:2] - log[second, :2]
        next_label = targets(log, second, next_decision(second), later, length,
                             lateral=residual @ tangent(log[second, 2] + np.pi / 2),
                             heading=wrap(later[2] - log[second, 2]))
        if lateral:
            next_label[1] = next_teacher[1]
        future = log[frame + 1:frame + 6].copy()
        decay = np.exp(-1.8 * DT * np.arange(1, 6))
        future[:, :2] += (lateral * decay)[:, None] * tangent(future[:, 2] + np.pi / 2)
        future[:, 2] = wrap(future[:, 2] + heading * decay)
        future[:, :3] = local_poses(future[:, :3], state[:3])
        world.trace[:, 0] = log
        yield {**{k: np.stack((v, next_features[k])) for k, v in features.items()},
               "target": np.stack((label, next_label)), "teacher": np.stack((teacher, next_teacher)),
               "brake": np.array([brake, next_brake]), "edge": np.bool_(lateral != 0.),
               "perturbation": np.float32([lateral, heading]), "future": future[:, :4].astype(np.float32),
               "initial": state[3:].astype(np.float32), "hold": np.int64(second - frame),
               "length": np.float32(length), "frame": np.int64(frame)}


def objective(network, batch, control, speed_limit):
    features = {k: batch[k].flatten(0, 1) for k in ("bev_semantics", "measurements", "value_measurements")}
    policy = actor(network, features)[0].reshape(-1, 2, 2)
    scale = policy.new_tensor([1., 12.])
    cloning = F.smooth_l1_loss(scale * policy, scale * batch["target"], beta=.12)
    forecast = aligned(policy, batch["initial"], batch["hold"], batch["length"], control, speed_limit)
    diff = (forecast - batch["future"]) * policy.new_tensor([.5, 8., 14., 2.])
    execution = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.15)
    mask = batch["brake"]
    excess = F.relu(policy[..., 0] - batch["teacher"][..., 0])
    brake = (excess * mask).sum() / mask.sum().clamp_min(1)
    return cloning + .65 * execution + .5 * brake, {"cloning": cloning.detach(), "execution": execution.detach(),
                                                     "brake_bound": brake.detach(), "brake_times": mask.sum(),
                                                     "edge_pairs": batch["edge"].sum()}
