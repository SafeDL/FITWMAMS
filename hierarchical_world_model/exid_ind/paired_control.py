"""Causal feasibility along lanelet and roundabout references."""

from contextlib import contextmanager
from copy import copy
from unittest.mock import patch

import numpy as np

from hierarchical_world_model.exid_ind import curved_world as lane
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.src.paired_trajectory import evaluate

DT = ring.DT


def extrapolate(path, state, times):
    s, d, yaw = path.to_frenet(state[:3])
    a = np.clip(state[4], -5.0, 3.0)
    t = times if a >= 0 else np.minimum(times, state[3] / -a)
    return path.from_frenet(
        s + state[3] * t + 0.5 * a * t * t, d * np.exp(-times), yaw * np.exp(-2 * times)
    )


def interpolate(points, times):
    values = np.asarray(points).copy()
    values[..., 2] = np.unwrap(values[..., 2], axis=-1)
    f = np.minimum(
        np.searchsorted(ring.FORECAST, times, side="right"), len(ring.FORECAST) - 1
    )
    fraction = (times - ring.FORECAST[f - 1]) / (
        ring.FORECAST[f] - ring.FORECAST[f - 1]
    )
    return (
        values[..., f - 1, :] * (1 - fraction[:, None])
        + values[..., f, :] * fraction[:, None]
    )


def tracking(world, i, n):
    """Integrate the native tracking controller on a private vehicle copy."""
    vehicle = copy(world.vehicles[i])
    vehicle.position = vehicle.position.copy()
    control = world.assets.control
    u = np.empty((n, 2))
    state = world.trace[world.frame, i][None].copy()
    for tick in range(n):
        a, steer = ring.track_reference(
            vehicle, world.references[i], world.frame + tick, control
        )
        upper = min(
            control.accel_limit,
            max(0.0, (getattr(world, "speed_limit", np.inf) - vehicle.speed) / DT),
        )
        u[tick] = np.clip(
            a, max(-vehicle.speed / DT, -control.brake_limit), upper
        ), np.clip(steer, -control.steering_limit, control.steering_limit)
        ring.constrained_tracking(
            world.scene.graph,
            state,
            world.size[i : i + 1],
            u[tick : tick + 1],
            [0],
            control,
        )
        a, steer = u[tick]
        beta = np.arctan(0.5 * np.tan(steer))
        vehicle.position += DT * vehicle.speed * ring.tangent(vehicle.heading + beta)
        vehicle.heading += DT * vehicle.speed * np.sin(beta) * 2 / vehicle.LENGTH
        vehicle.speed += DT * a
        state[0, :2] = vehicle.position
        state[0, 2:4] = vehicle.heading, vehicle.speed
    return u


def integrate(state, length, commands):
    # Euler bicycle update used by the local HighwayEnv Vehicle.
    speed = state[3] + DT * np.r_[0.0, np.cumsum(commands[:, 0])]
    beta = np.arctan(0.5 * np.tan(commands[:, 1]))
    yaw = state[2] + DT * np.r_[0.0, np.cumsum(speed[:-1] * np.sin(beta) * 2 / length)]
    xy = state[:2] + np.cumsum(
        DT * speed[:-1, None] * ring.tangent(yaw[:-1] + beta), axis=0
    )
    return np.column_stack((xy, yaw[1:])), speed[1:]


def gates(world, slot, values, is_ring):
    scene = world.scene
    first, second = scene.paths[0], scene.paths[slot]
    a = first.to_frenet(values[0, :3])[0]
    b = second.to_frenet(values[slot, :3])[0]
    if is_ring:
        circulating = frozenset(scene.graph.circulating)
        gap = float(np.clip(0.75 * world.assets.npc.accepted_gap, 0.85, 1.15))
        for entrant, through, u, v, reverse in (
            (first, second, a, b, False),
            (second, first, b, a, True),
        ):
            if through.lane(v) not in circulating:
                continue
            for s, t, p, q in ring.merge_conflict_zones(entrant, through, circulating):
                if u <= s + 1.5 and -world.size[0 if reverse else slot, 0] < t - v < 24:
                    yield (q, p, gap) if reverse else (p, q, gap)
    else:
        gap = world.assets.models[int(scene.classes[slot] != 0)].accepted_gap
        for s, t in lane.conflict_geometry(first, second):
            da, db = s - a, t - b
            if not (
                -5 < da < world.assets.interaction_distance
                and -5 < db < world.assets.interaction_distance
            ):
                continue
            if lane.has_priority(
                world.assets.dataset, scene.graph, first, second, s, t, da, db
            ) or lane.has_priority(
                world.assets.dataset, scene.graph, second, first, t, s, db, da
            ):
                yield first.from_frenet(s), second.from_frenet(t), gap


def arrival(poses, gate, size, times):
    dx = poses[..., :2] - gate[:2]
    axis = ring.tangent(gate[2])
    mask = (abs(dx @ axis) <= 1.45 + size[0] / 2) & (
        abs(dx @ [-axis[1], axis[0]]) <= 1.35 + size[1] / 2
    )
    return np.where(mask, times, np.inf).min(axis=-1)


def paired(world, i, values, rule, is_ring, audit):
    f = world.frame
    scene, size = world.scene, world.size
    n = min(37, 149 - f, max(1, int(scene.activity[i, 1]) - f))
    times = DT * np.arange(1, n + 1)
    errors = interpolate(world.assets.errors, times)
    if not rule.empirical:
        errors = np.zeros_like(errors)
    assert errors.shape == (16, 2, n, 3)
    old = world.references[0, f + 1 : f + n + 1, :3]
    if rule.baseline == "previous" and f >= ring.INTERVAL:
        old = extrapolate(
            scene.paths[0],
            world.trace[f - ring.INTERVAL, 0],
            times + ring.INTERVAL * DT,
        )
    actual = extrapolate(scene.paths[0], values[0], times)
    ego = [ring.perturb(p.astype(float), errors[:, 0]) for p in (old, actual)]
    others = {}
    for j in np.flatnonzero(world.present[f, 1:]) + 1:
        if j == i:
            continue
        # Only already visible traffic. Carry the observed tracking offset forward.
        p = (
            ring.forward(scene.paths[j], values[j])
            if world.switched[j]
            else ring.reference_future(
                world.references[j], f, values[j], scene.paths[j]
            )
        )
        others[j] = np.broadcast_to(interpolate(p, times), (16, n, 3))
    commands = tracking(world, i, n)
    cfg = world.assets.control
    lo = np.array([-cfg.brake_limit, -cfg.steering_limit])
    hi = np.array([cfg.accel_limit, cfg.steering_limit])
    zones = list(gates(world, i, values, is_ring))

    def rollout(offset):
        u = commands + np.asarray(offset) * (hi - lo)
        if np.any((u < lo - 1e-8) | (u > hi + 1e-8)):
            return None
        pose, speed = integrate(values[i], size[i, 0], u)
        if (
            speed.min() < -1e-7
            or speed.max()
            > max(values[i, 3], getattr(world, "speed_limit", np.inf)) + 1e-7
        ):
            return None
        return ring.perturb(pose, errors[:, 1])

    def order(opponent, path):
        safe = np.ones(len(path), bool)
        for p, q, gap in zones:
            a = arrival(opponent, p, size[0], times)
            b = arrival(path, q, size[i], times)
            both = np.isfinite(a) & np.isfinite(b)
            safe[both] &= abs(a[both] - b[both]) >= gap
        return safe

    def on_road(pose):
        return scene.graph.on_road(pose, size[i]).all(-1)

    return evaluate(
        rule,
        size,
        i,
        ego,
        others,
        rollout,
        on_road,
        order,
        audit=audit,
        diagnose=f < 25,
    )


def check(world, values, rule, is_ring, record, audit):
    f = world.frame
    observed = values[0]
    nominal = world.references[0, f]
    dx = float(np.linalg.norm(observed[:2] - nominal[:2]))
    dv = float(abs(observed[3] - nominal[3]))
    deviated = dx >= world.assets.deviation_m or dv >= world.assets.deviation_speed
    # Retain the existing deviation gate. Diagnose common infeasibility at entry.
    if not deviated and f:
        return
    if is_ring and deviated and world.deviated_frame < 0:
        world.deviated_frame = f
    for i in np.flatnonzero(world.present[f, 1:] & ~world.switched[1:]) + 1:
        limit = 28 if is_ring else world.assets.interaction_distance
        if np.linalg.norm(observed[:2] - values[i, :2]) > limit:
            continue
        result = paired(world, i, values, rule, is_ring, audit)
        record(0, f, i, result)
        if not deviated or not result.trigger:
            continue
        row = dict(
            frame=f,
            slot=int(i),
            support=1.0,
            nominal_support=0.0,
            state_jump_m=0.0,
            paired=True,
        )
        if is_ring:
            if world.first_conflict_frame < 0:
                world.first_conflict_frame = f
            row.update(
                merge_support=0.0,
                following_support=0.0,
                trigger_pos_delta_m=dx,
                trigger_speed_delta_mps=dv,
            )
        else:
            row.update(
                arrival_support=0.0,
                release_support=0.0,
                position_delta_m=dx,
                speed_delta_mps=dv,
            )
        world.switched[i] = True
        world.takeovers.append(row)


@contextmanager
def install(domain, rule, record, *, audit=False):
    """Preserve native pressure, release, role and action-effect checks."""
    is_ring = domain == "rounD"
    cls, name = (
        (ring.World, "check_takeover") if is_ring else (lane.CurvedWorld, "_takeover")
    )
    original = getattr(cls, name)

    def gate(world, values, external):
        if (
            world.mode != "selective"
            or not external
            or not world.present[world.frame, 0]
        ):
            return original(world, values, external)
        start = len(world.takeovers)
        first = getattr(world, "first_conflict_frame", None)
        original(world, values, external)
        candidates = world.takeovers[start:]
        del world.takeovers[start:]
        for row in candidates:
            world.switched[row["slot"]] = False
        if is_ring:
            world.first_conflict_frame = first
        check(world, values, rule, is_ring, record, audit)
        for row in candidates:
            slot = row["slot"]
            if world.switched[slot]:
                continue
            if is_ring:
                keep = row["following_support"] > 0
            else:
                from hierarchical_world_model.comparison.nominal import curved_signals

                info = curved_signals(world, row)
                keep = info["following"] > 0 or info["release"] > 0
            if keep:
                if is_ring and world.first_conflict_frame < 0:
                    world.first_conflict_frame = world.frame
                world.switched[slot] = True
                world.takeovers.append(row)

    with patch.object(cls, name, gate):
        yield
