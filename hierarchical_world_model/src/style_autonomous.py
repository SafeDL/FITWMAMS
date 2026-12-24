"""Scoped post-admission executors. Install inside the frozen conformal gate."""

from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch
from numba import njit

from hierarchical_world_model.exid_ind import curved_world as curved
from hierarchical_world_model.exid_ind.curved_support import discrete_forecast
from hierarchical_world_model.rounD import world as ring

from . import style_encoder as style
from .scene_geometry import SceneGeometry
from .stochastic_drivers.lane_trajectory import (
    frenet_feedback,
    limit_realized_lateral_acceleration,
)
from .takeover import TakeoverController

V1 = "既有规则基座"
V2 = "变分因果风格编码器加原物理基座"
V3 = "风格条件紧凑平滑 Frenet 走廊网格规划器"
V4 = "风格条件可微物理基座加走廊限幅神经残差"
VARIANTS = (V1, V2, V3, V4)
models = lru_cache(None)(style.load)
encoder_for = lru_cache(None)(style.load_encoder)


HORIZON = 2.0
SHIELD_STEPS = 10


@njit(cache=True)
def quintic(side, drift, goal, elapsed):
    phase = elapsed / HORIZON
    distance = goal - side
    first = HORIZON * drift
    cubic = 10 * distance - 6 * first
    quartic = -15 * distance + 8 * first
    fifth = 6 * distance - 3 * first
    position = (
        side + first * phase + phase**3 * (cubic + phase * (quartic + phase * fifth))
    )
    velocity = (
        first + phase**2 * (3 * cubic + phase * (4 * quartic + 5 * phase * fifth))
    ) / HORIZON
    acceleration = (
        phase * (6 * cubic + phase * (12 * quartic + 20 * phase * fifth)) / HORIZON**2
    )
    return position, velocity, acceleration


@njit(cache=True)
def travel(speed, accel, elapsed):
    duration = min(elapsed, speed / -accel) if accel < 0 else elapsed
    return duration * (speed + 0.5 * accel * duration)


@njit(cache=True)
def candidate(index):
    grid = 10 if index == 0 else 0 if index == 10 else index
    return grid // 3, 0.35 * (grid % 3 - 1)


@njit(cache=True)
def profiles(speed, side, drift, physical, goal):
    plans = np.empty((15, 10, 2))
    accelerations = np.empty(15)
    for index in range(15):
        profile, offset = candidate(index)
        accel = (
            -6.0
            if profile == 0
            else max(-6.0, min(4.0, physical + (profile - 3) * 0.8))
        )
        accelerations[index] = min(accel, physical) if physical < -1 else accel
        target = goal + offset
        for tick in range(10):
            elapsed = HORIZON * (tick + 1) / 10
            plans[index, tick, 0] = travel(speed, accelerations[index], elapsed)
            plans[index, tick, 1] = quintic(side, drift, target, elapsed)[0]
    return plans, accelerations


@njit(cache=True)
def overlaps(first, second, size, other_size):
    dx, dy = second[0] - first[0], second[1] - first[1]
    cosine = abs(np.cos(first[2] - second[2]))
    sine = abs(np.sin(first[2] - second[2]))

    def projected(angle, own, peer):
        along = abs(dx * np.cos(angle) + dy * np.sin(angle))
        across = abs(dy * np.cos(angle) - dx * np.sin(angle))
        return (
            2 * along < own[0] + cosine * peer[0] + sine * peer[1]
            and 2 * across < own[1] + sine * peer[0] + cosine * peer[1]
        )

    return projected(first[2], size, other_size) and projected(
        second[2], other_size, size
    )


def world_screen(scene, slot, indices, states, sizes, plans, accelerations):
    times = np.arange(1, 11) * (HORIZON / 10)
    path = scene.paths[slot]
    origin = path.to_frenet(states[slot, :3])[0]
    drift = np.gradient(plans[..., 1], HORIZON / 10, axis=1)
    speeds = states[slot, 3] + accelerations[:, None] * times
    angles = np.arctan2(drift, np.maximum(speeds, 0.5))
    poses = path.from_frenet(
        origin + plans[..., 0].ravel(), plans[..., 1].ravel(), angles.ravel()
    )
    legal = scene.graph.on_road(poses, sizes[slot]).reshape(plans.shape[:2])
    peers = np.empty((len(indices), 10, 3))
    for index, peer in enumerate(indices):
        route = scene.paths[peer]
        progress, side, _ = route.to_frenet(states[peer, :3])
        peers[index] = route.from_frenet(progress + states[peer, 3] * times, side)
    return legal, poses.reshape(*legal.shape, 3), peers


@njit(cache=True)
def lattice(
    speed, side, drift, previous, physical, goal, low, high, peers, legal, world=None
):
    best = np.inf
    result = (physical, 0.0)
    collision = False
    plans, accelerations = profiles(speed, side, drift, physical, goal)
    for index, accel in enumerate(accelerations):
        _, offset = candidate(index)
        score = (
            (accel - physical) ** 2
            + 0.15 * (accel - previous) ** 2
            + 0.4 * (goal + offset - side) ** 2
            + 0.2 * (offset / 0.35) ** 2
        )
        for tick in range(10):
            elapsed = HORIZON * (tick + 1) / 10
            progress, lateral = plans[index, tick]
            if not low <= lateral <= high or not legal[index, tick]:
                score = np.inf
                break
            for number, peer in enumerate(peers):
                if world is not None:
                    poses, forecasts, size = world
                    hit = overlaps(
                        poses[index, tick], forecasts[number, tick], size, peer
                    )
                else:
                    hit = (
                        abs(peer[0] + elapsed * peer[2] - progress) < peer[4]
                        and abs(peer[1] + elapsed * peer[3] - lateral) < peer[5]
                    )
                if hit:
                    collision = True
                    score = np.inf
                    break
            if score == np.inf:
                break
        if score < best:
            best = score
            result = accel, offset
    return (-6.0, 0.0) if best == np.inf and collision else result


def shield(own, size, base, delta, bounds, scene=None, path=None):
    for factor in (1.0, 0.5, 0.25, 0.0):
        candidate = base + factor * delta
        if scene is None:
            ticks = curved.DT * np.arange(1, SHIELD_STEPS + 1)
            speeds = np.maximum(0.0, own[3] + ticks * candidate[0])
            heading = own[2] + ticks * candidate[1]
            side = own[1] + np.cumsum(curved.DT * speeds * np.sin(heading))
            margin = 0.5 * size[0] * abs(np.sin(heading))
            vy = speeds[-1] * np.sin(heading[-1])
            stop_lat = vy * abs(vy) / 5.0
            if (
                bounds[0] <= side[-1] + stop_lat <= bounds[1]
                and ((side - margin >= bounds[0]) & (side + margin <= bounds[1])).all()
            ):
                return candidate
        else:
            poses = discrete_forecast(own, size[0], candidate)[:SHIELD_STEPS]
            side = path.to_frenet(poses)[:, 1]
            if (
                (side >= bounds[0]) & (side <= bounds[1])
            ).all() and scene.graph.on_road(poses, size).all():
                return candidate
    return base


def own_corridor(corridor, forced):
    return np.zeros((1, 6)) if forced else corridor


@torch.inference_mode()
def infer(domain, inputs, shift):
    encoder = encoder_for(domain)
    history, context, gates = [torch.from_numpy(array) for array in inputs]
    mean, sigma = encoder(history, context, gates)
    vehicle = context[0].long()
    theta = encoder.decode(mean, sigma, vehicle, shift).numpy()
    return theta, (
        gates[2].item(),
        sigma[5].item(),
        encoder.sd0[vehicle, 5].item(),
        abs((mean[5] - encoder.mu0[vehicle, 5]).item()),
    )


def ramp(command, previous, age):
    if age >= 4 or command[0] < previous[0] - 0.5:
        return command
    return previous + (command - previous) * ((age + 1) / 5)


@torch.inference_mode()
def adjust(
    variant,
    cache,
    age,
    command,
    previous,
    states,
    valid,
    sizes,
    slot,
    goal,
    bounds,
    scene=None,
):
    theta = cache["theta"]
    path = scene.paths[slot] if scene else None
    own = states[slot]
    if variant == V4 or (variant == V3 and age % 5 == 0):
        row, _, side, _ = style.observe(states, valid, sizes, slot, path)
        side = side if scene else own[1]
        if variant == V4:
            base = ramp(command, previous, age)
            yaw = command[1]
            if scene:
                yaw = 2 * own[3] * np.sin(np.arctan(0.5 * np.tan(yaw))) / sizes[slot, 0]
            features = np.float32(
                [*theta, own[3], row[1], row[6], row[8], side - goal, command[0], yaw]
            )
            delta = models(cache.get('domain', 'highD'))[1](
                torch.from_numpy(features)
            ).numpy()
            if base[0] < -0.5 or (
                row[5] > 0 and 1.0 / max(row[6], 1e-6) < max(8.0, own[3] * 1.4)
            ):
                delta[0] = min(delta[0], 0.0)
            if scene:
                sine = (yaw + delta[1]) * sizes[slot, 0] / (2 * max(own[3], 0.5))
                steering = np.arctan(2 * np.tan(np.arcsin(np.clip(sine, -1, 1))))
                delta[1] = (
                    np.clip(steering, -cache["limit"], cache["limit"]) - command[1]
                )
            return shield(own, sizes[slot], base, delta, bounds, scene, path)
        else:
            indices = np.flatnonzero(valid & (np.arange(len(valid)) != slot))
            others = states[indices]
            if scene:
                legal, poses, forecasts = world_screen(
                    scene,
                    slot,
                    indices,
                    states,
                    sizes,
                    *profiles(own[3], side, row[1], command[0], goal),
                )
                world = poses, forecasts, sizes[slot]
                peers = sizes[indices]
            else:
                world = None
                legal = np.ones((15, 10), bool)
                peers = np.column_stack(
                    (
                        others[:, 0] - own[0],
                        others[:, 1],
                        others[:, 3] * np.cos(others[:, 2]),
                        others[:, 3] * np.sin(others[:, 2]),
                        (sizes[indices] + sizes[slot]) / 2,
                    )
                )
            cache["plan"] = (
                *lattice(
                    own[3],
                    side,
                    row[1],
                    previous[0],
                    command[0],
                    goal,
                    *bounds,
                    peers,
                    legal,
                    world,
                ),
                side,
                row[1],
                goal,
                age,
            )
    if variant == V3:
        acceleration, offset, side, drift, target, start = cache["plan"]
        elapsed = (age - start) * curved.DT
        if offset == 0.0:
            turn = command[1]
        elif scene:
            progress = path.to_frenet(own[:3])[0]
            move = max(2.2, own[3] * 0.34)
            lookahead = min(HORIZON, elapsed + move / max(own[3], 0.5))
            reference, velocity, _ = quintic(side, drift, target + offset, lookahead)
            pose = path.from_frenet(
                progress + move, reference, np.arctan2(velocity, max(own[3], 0.5))
            )
            rear = pose[:2] - sizes[slot, 0] / 2 * curved.tangent(pose[2])
            turn = curved.steer_for_target(cache["vehicle"], rear, cache["limit"])
        else:
            reference, velocity, normal = quintic(
                side, drift, target + offset, elapsed + curved.DT
            )
            speed = max(own[3], 0.5)
            lane = cache["lane"]
            state = cache["state"]
            turn = frenet_feedback(
                state,
                *[
                    state.new_tensor(value)
                    for value in (reference, velocity / speed, normal / speed**2)
                ],
                frequency=lane.frequency,
                acceleration_limit=lane.acceleration_limit,
                jerk_limit=lane.jerk_limit,
            ).item()
        if command[0] < -1.0:
            acceleration = min(acceleration, command[0])
        command = np.array([acceleration, turn])
    return ramp(command, previous, age)


def straight(states):
    return np.stack(
        (
            states[..., 0],
            states[..., 1],
            np.arctan2(states[..., 3], states[..., 2]),
            np.hypot(states[..., 2], states[..., 3]),
        ),
        -1,
    )


@contextmanager
def highway(variant, shift):
    original = TakeoverController.forward
    drive = TakeoverController.driver_acceleration

    def inject(controller, context, theta, *args):
        frame = context.response_index
        for batch, index in (controller.admission_frame == frame).nonzero().tolist():
            slot = index + 1
            states, valid = zip(*controller.style_history)
            size = context.vehicle_dimensions[batch].cpu().numpy()
            inputs = style.prefix(
                np.stack([sample[batch] for sample in states]),
                np.stack([mask[batch] for mask in valid]),
                size,
                slot,
                len(states) - 1,
                size[slot, 0] > 7,
                (
                    controller.posted_limits[batch]
                    if hasattr(controller, "posted_limits")
                    else 0.0
                ),
            )
            parameter, audit = infer("highD", inputs, shift)
            theta[batch, index] = theta.new_tensor(parameter[:5])
            politeness, bias = style.social("highD", parameter[5] * 2 / np.pi, 0.0)
            controller.mobil_politeness[batch, index] = float(politeness)
            controller.mobil_plan_keep_bias_mps2[batch, index] -= float(bias)
            geometry = SceneGeometry.from_map_polylines(
                context.map_polylines[batch].cpu().numpy(),
                context.map_polyline_valid[batch].cpu().numpy(),
            )
            controller.styles[batch, index] = dict(
                theta=parameter, audit=audit, bounds=geometry.lateral_bounds
            )
        return drive(controller, context, theta, *args)

    def run(controller, context, **kwargs):
        frame = context.response_index
        if not frame:
            controller.styles = {}
            controller.style_history = []
            if controller.theta.ndim == 2:
                controller.theta = (
                    controller.theta[None].expand(len(context.current), -1, -1).clone()
                )
            for key in ("mobil_politeness", "mobil_plan_keep_bias_mps2"):
                setattr(
                    controller,
                    key,
                    torch.full_like(
                        controller.theta[..., 0], float(getattr(controller, key))
                    ),
                )
        current = straight(context.current.cpu().numpy())
        valid = context.current_valid.cpu().numpy()
        controller.style_history.append((current, valid.copy()))
        controller.style_history = controller.style_history[-46:]
        output = original(controller, context, **kwargs)
        if not controller.styles:
            return output
        for (batch, index), cache in controller.styles.items():
            slot = index + 1
            if not valid[batch, slot]:
                continue
            size = context.vehicle_dimensions[batch].cpu().numpy()
            action = output.actions[batch, 0, index]
            previous = context.previous_background_actions
            prior = (
                previous[batch, index].cpu().numpy()
                if previous is not None
                else np.zeros(2)
            )
            low, high = cache["bounds"]
            bounds = low + size[slot, 1] / 2, high - size[slot, 1] / 2
            cache.update(
                lane=controller.lane_trajectory, state=context.current[batch, slot]
            )
            command = adjust(
                variant,
                cache,
                frame - int(controller.admission_frame[batch, index]),
                action.cpu().numpy(),
                prior,
                current[batch],
                valid[batch],
                size,
                slot,
                float(controller._autonomous_lane_target_y[batch, index]),
                bounds,
            )
            command[0] = np.clip(
                command[0],
                context.cfg.min_acceleration_mps2,
                context.cfg.max_acceleration_mps2,
            )
            position, drift = context.current[batch, slot, [1, 3]].tolist()
            scale = max(1, current[batch, slot, 3]) * 0.02
            predicted = position + 0.2 * drift
            command[1] = np.clip(
                command[1],
                (bounds[0] - predicted) / scale,
                (bounds[1] - predicted) / scale,
            )
            action.copy_(action.new_tensor(command))
        lane = controller.lane_trajectory
        actions = output.actions[:, 0]
        yaw = limit_realized_lateral_acceleration(
            context.current[:, 1:],
            actions[..., 1],
            actions[..., 0],
            acceleration_limit=lane.acceleration_limit,
            jerk_limit=lane.jerk_limit,
        )
        actions[..., 1] = torch.where(
            output.active,
            yaw.clamp(-context.cfg.max_yaw_rate_rps, context.cfg.max_yaw_rate_rps),
            actions[..., 1],
        )
        return output

    with patch.object(TakeoverController, "driver_acceleration", inject), patch.object(
        TakeoverController, "forward", run
    ):
        yield


@contextmanager
def mapped(domain, variant, shift, forced):
    original = curved.CurvedWorld.step
    native = curved.autonomous_command
    merge = curved.merge_incentive

    def step(world, *args, **kwargs):
        if not world.frame:
            world.styles = {}

        def command(scene, states, vehicles, slot, active, assets, corridor):
            frame = world.frame
            if variant == V1:
                return native(
                    scene,
                    states,
                    vehicles,
                    slot,
                    active,
                    assets,
                    own_corridor(corridor, forced),
                )
            if slot not in world.styles:

                def conflict(values, mask):
                    others = np.flatnonzero(mask & (np.arange(len(mask)) != slot))
                    return curved.gap_proposal(
                        assets.dataset,
                        scene.graph,
                        scene.paths[slot],
                        values[slot],
                        scene.size[slot],
                        [scene.paths[index] for index in others],
                        values[others],
                        distance_cap=72.0,
                    )[1]

                inputs = style.prefix(
                    world.trace[:frame + 1],
                    world.present[:frame + 1],
                    scene.size,
                    slot,
                    frame,
                    scene.classes[slot] != 0,
                    style.local_limit(scene, slot, states[slot], assets.speed_limit),
                    scene.paths[slot],
                    conflict,
                )
                assert domain == assets.dataset
                theta, audit = infer(domain, inputs, shift)
                desired, minimum, headway, accel, brake, angle = theta
                courtesy, accepted = style.social(
                    assets.dataset, angle * 2 / np.pi, inputs[1][2] / 50
                )
                model = curved.NPC(desired, accel, brake, headway, minimum, accepted)
                world.styles[slot] = dict(
                    theta=theta,
                    audit=audit,
                    frame=frame,
                    model=model,
                    courtesy=courtesy,
                    domain=domain,
                )
            cache = world.styles[slot]
            model = cache["model"]

            def incentive(model, state, size, current, target, rivals, sizes):
                value, rear = merge(model, state, size, current, target, rivals, sizes)
                if np.isfinite(rear):
                    progress = target.to_frenet(state[:3])[0]
                    inserted = np.r_[target.from_frenet(progress), state[3:]]
                    benefit = model.follow(
                        state[3],
                        *curved.leader_for(target, inserted, rivals, sizes, size),
                    ) - model.follow(
                        state[3],
                        *curved.leader_for(current, state, rivals, sizes, size),
                    )
                    value = benefit + cache["courtesy"] * (value - benefit) / 0.3
                return value, rear

            with patch.object(curved, "merge_incentive", incentive):
                physical = native(
                    scene,
                    states,
                    vehicles,
                    slot,
                    active,
                    replace(assets, models=(model, model)),
                    own_corridor(corridor, forced),
                )
            previous = world.commands[frame - 1, slot] if frame else np.zeros(2)
            path = scene.paths[slot]
            progress = path.to_frenet(states[slot, :3])[0]
            lane = scene.graph.lanes[int(path.lane(progress))]
            safe = max(
                0.0, (lane.polygon.area / lane.path.s[-1] - scene.size[slot, 1]) / 2
            )
            goal = (
                0.0 if forced else np.interp(progress, corridor[:, 4], corridor[:, 5])
            )
            cache.update(vehicle=vehicles[slot], limit=assets.control.steering_limit)
            return adjust(
                variant,
                cache,
                frame - cache["frame"],
                np.array(physical),
                previous,
                states,
                world.present[frame],
                scene.size,
                slot,
                goal,
                (goal - safe, goal + safe),
                scene,
            )

        with patch.object(curved, "autonomous_command", command):
            return original(world, *args, **kwargs)

    with patch.object(curved.CurvedWorld, "step", step):
        yield


def ring_delay(scene, slot, states, mask):
    peers = np.flatnonzero(mask & (np.arange(len(mask)) != slot))
    distance, arrival, peer = ring.merge_gap(
        scene.paths[slot], states[slot], [scene.paths[index] for index in peers],
        states[peers], frozenset(scene.graph.circulating),
    )
    if peer < 0:
        return np.inf, np.inf
    return distance, abs(arrival - max(0., distance - 1.5) / max(states[slot, 3], 2.))


@contextmanager
def roundabout(variant, shift, forced):
    if variant == V1:
        yield
        return
    assert variant == V2
    original, native = ring.World.step, ring.autonomous

    def step(world, *args, **kwargs):
        if not hasattr(world, 'styles'):
            world.styles = {}
        frame = world.frame

        def command(vehicles, values, slot, scene, npc, limit, present):
            if not world.switched[slot]:
                return native(vehicles, values, slot, scene, npc, limit, present)
            if slot not in world.styles:
                inputs = style.prefix(
                    world.trace[:frame + 1], world.present[:frame + 1], world.size,
                    slot, frame, world.size[slot, 0] > 7, 13.89, scene.paths[slot],
                    conflict=lambda states, mask: ring_delay(scene, slot, states, mask)[1],
                )
                theta, audit = infer('rounD', inputs, shift)
                desired, minimum, headway, accel, brake, angle = theta
                accepted = style.social('rounD', angle * 2 / np.pi, inputs[1][2] / 50)[1]
                model = ring.NPC(desired, accel, brake, headway, minimum, accepted)
                world.styles[slot] = dict(model=model, theta=theta, audit=audit, frame=frame)
            return native(vehicles, values, slot, scene, world.styles[slot]['model'], limit, present)

        with patch.object(ring, 'autonomous', command):
            return original(world, *args, **kwargs)

    with patch.object(ring.World, 'step', step):
        yield


@contextmanager
def execute(domain, variant, shift=0.0, forced=False):
    assert variant in VARIANTS and shift in (-1.5, 0.0, 1.5)
    if domain == 'rounD':
        with roundabout(variant, shift, forced):
            yield
    elif variant == V1 and not (forced and domain in ('exiD', 'inD')):
        yield
    else:
        with (
            highway(variant, shift)
            if domain == "highD"
            else mapped(domain, variant, shift, forced)
        ):
            yield
