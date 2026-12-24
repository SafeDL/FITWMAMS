"""Route-relative M2 forecasts and certified first commands for lanelets and rings."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numba import njit

from hierarchical_world_model.exid_ind import paired_control as pc
from hierarchical_world_model.exid_ind.paired_control import DT, lane, ring
from hierarchical_world_model.rounD.world import constrained_tracking
from hierarchical_world_model.src.weighted_feasibility import (
    ARMS,
    OFFSETS,
    Decision,
    Forecast,
    library,
    solve,
)


@njit(cache=True)
def sequence(state, length, ref, f, look, first, params):
    """Native pursuit feedback along the reference, with the executed map filter at t=0."""
    x, y, h, v = state[:4]
    gain, speed_gain, brake, accel, limit, vmax = params
    commands = np.empty((len(look), 2))
    for t in range(len(look)):
        if not t:
            a, steer = first
        else:
            k = f + t
            kn = min(k + 1, len(ref) - 1)
            target = ref[min(k + look[t], len(ref) - 1)]
            dx, dy = target[0] - x, target[1] - y
            if dx * dx + dy * dy < 0.25:
                steer = 0.9 * ((target[2] - h + np.pi) % (2 * np.pi) - np.pi)
            else:
                dx += 0.5 * length * (np.cos(h) - np.cos(target[2]))
                dy += 0.5 * length * (np.sin(h) - np.sin(target[2]))
                steer = np.arctan2(
                    2 * length * (np.cos(h) * dy - np.sin(h) * dx),
                    max(dx * dx + dy * dy, 0.2),
                )
            steer = min(limit, max(-limit, steer))
            local = (ref[k, 0] - x) * np.cos(ref[k, 2]) + (ref[k, 1] - y) * np.sin(
                ref[k, 2]
            )
            a = (
                speed_gain * (ref[k, 3] - v)
                + gain * local
                + 0.55 * (ref[kn, 3] - ref[k, 3]) / DT
            )
            a = min(accel, max(0.0, (vmax - v) / DT), max(a, -brake, -v / DT))
        commands[t, 0], commands[t, 1] = a, steer
        beta = np.arctan(0.5 * np.tan(steer))
        x += DT * v * np.cos(h + beta)
        y += DT * v * np.sin(h + beta)
        h += 2 * DT * v * np.sin(beta) / length
        v += DT * a
    return commands


def auxiliary(world, i, values, is_ring, errors, counts, alpha):
    """Keep only the frozen following/release signals. No replay of Emp admission."""
    ego, actor = values[[0, i]]
    scene, f = world.scene, world.frame
    current = ring.forward(scene.paths[0], ego)
    prior = world.references[0, np.minimum(f + ring.FORECAST_FRAMES, 149), :3]
    ref = ring.reference_future(world.references[i], f, actor, scene.paths[i])
    a, b = world.size[[0, i]]
    if not is_ring:
        near = min(
            np.linalg.norm(x[:, :2] - ref[:, :2], axis=1).min()
            for x in (current, prior)
        )
        if near > (a[0] + b[0]) / 2 + max(
            2.5, 0.4 * actor[3]
        ) or lane.spatially_disjoint_opposing(
            scene, i, ego, actor, current, prior, ref
        ):
            return False, False
    new, old, other = [
        ring.perturb(p.astype(float), errors) for p in (current, prior, ref)
    ]
    mass = np.outer(counts, counts)

    def above(condition):
        return 100 * mass[condition].sum() > alpha * mass.sum()

    new, old, other = new[:, None], old[:, None], other[None]
    if is_ring:
        axis = ring.tangent(actor[2])
        displacement = ego[:2] - actor[:2]
        if (
            not 0.1 < displacement @ axis < 24
            or abs(displacement @ [-axis[1], axis[0]]) > 2.4
            or abs(lane.wrap(ego[2] - actor[2])) > 0.45
        ):
            return False, False
    axis = ring.tangent(other[..., 2])
    normal = np.stack((-axis[..., 1], axis[..., 0]), -1)
    delta, before = [p[..., :2] - other[..., :2] for p in (new, old)]
    along = (delta * axis).sum(-1)
    width = (a[1] + b[1]) / 2 + 0.12
    if is_ring:
        pressure = (
            (abs((delta * normal).sum(-1)) < 0.53 * (a[1] + b[1]))
            & (along - (a[0] + b[0]) / 2 < 1.1 + 0.4 * actor[3])
            & (((before * axis).sum(-1) - along) > 0.65)
        ).any(-1)
        return above(pressure), False
    pressure = (
        (along > 0)
        & (along < (a[0] + b[0]) / 2 + 0.38 * actor[3] + 0.8)
        & (abs((delta * normal).sum(-1)) < width)
        & (
            ((before * axis).sum(-1) > along + 0.7)
            | (abs((before * normal).sum(-1)) >= width)
        )
        & (abs(lane.wrap(new[..., 2] - other[..., 2])) < 0.62)
    ).any(-1)
    release = np.zeros_like(pressure)
    for p, q, gap in pc.gates(world, i, values, False):
        own = ring.occupancy_start(other, q, b)
        with np.errstate(invalid="ignore"):
            base = abs(ring.occupancy_start(old, p, a) - own)
            actual = abs(ring.occupancy_start(new, p, a) - own)
        release |= (base < gap) & (base + 0.35 < actual)
    return above(pressure), above(release)


def decide(world, i, values, is_ring, rule, bank, audit):
    f, scene = world.frame, world.scene
    n = min(37, 149 - f)
    times = DT * np.arange(1, n + 1)
    state = values[i]
    size = world.size
    cfg = world.assets.control
    errors, counts = bank
    none = Decision(False, False, False, 0, False, 1), None, None

    def predict(j, path):
        return Forecast(path.astype(float), size[j], errors[0, :, :n], counts[0], True)

    forward = ring.forward(scene.paths[0], values[0])
    reference = world.references[0, np.minimum(f + ring.FORECAST_FRAMES, 149), :3]
    if not is_ring:
        # The frozen map-scope guards: unrelated or opposing traffic is out of scope.
        route = ring.reference_future(world.references[i], f, state, scene.paths[i])
        near = min(
            np.linalg.norm(x[:, :2] - route[:, :2], axis=1).min()
            for x in (forward, reference)
        )
        if near > (size[0, 0] + size[i, 0]) / 2 + max(
            2.5, 0.4 * state[3]
        ) or lane.spatially_disjoint_opposing(
            scene, i, values[0], state, forward, reference, route
        ):
            return none
    actual = pc.interpolate(forward, times)
    nominal = world.references[0, np.minimum(f + np.arange(1, n + 1), 149), :3]
    ego = [predict(0, p) for p in (nominal, actual)]
    zones = list(pc.gates(world, i, values, is_ring))
    horizon = times[-1]
    reach = state[3] * horizon + 0.5 * cfg.accel_limit * horizon**2
    radius = 2 * np.hypot(errors[0, :, :n, 0], errors[0, :, :n, 1]).max()

    def others():
        found = []
        for j in np.flatnonzero(world.present[f, 1:]) + 1:
            if j == i:
                continue
            p = (
                ring.forward(scene.paths[j], values[j])
                if world.switched[j]
                else ring.reference_future(
                    world.references[j], f, values[j], scene.paths[j]
                )
            )
            path = pc.interpolate(p, times)
            bound = (
                reach + radius + 0.5 * (np.linalg.norm(size[i]) + np.linalg.norm(size[j]))
            )
            if (
                audit
                or np.linalg.norm(path[:, :2] - state[:2], axis=1).min() <= bound + 1e-8
            ):
                found.append(predict(j, path))
        return found

    def order(x1, y1, x0, y0, single=False):
        """Gate order conflicts; the paired form counts only worsened ones."""
        bad = np.zeros((len(x1), len(y1)), bool)
        for p, q, gap in zones:
            with np.errstate(invalid="ignore"):
                d1 = np.abs(
                    pc.arrival(x1, q, size[i], times)[:, None]
                    - pc.arrival(y1, p, size[0], times)
                )
                if single:
                    bad |= d1 < gap
                    continue
                d0 = np.abs(
                    pc.arrival(x0, q, size[i], times)[:, None]
                    - pc.arrival(y0, p, size[0], times)
                )
                bad |= (d1 < gap) & (d1 + 0.20 < d0)
        return bad

    vehicle = world.vehicles[i]
    vmax = getattr(world, "speed_limit", np.inf)
    ref = world.references[i]
    first = np.array([ring.track_reference(vehicle, ref, f, cfg)])
    first[0] = np.clip(
        first[0],
        [max(-cfg.brake_limit, -state[3] / DT), -cfg.steering_limit],
        [min(cfg.accel_limit, max(0.0, (vmax - state[3]) / DT)), cfg.steering_limit],
    )
    constrained_tracking(
        scene.graph, values[i : i + 1], size[i : i + 1], first, [0], cfg
    )
    curvature = abs(vehicle.path.curvature(ref[f : f + n, 4]))
    look = np.maximum(
        3, np.rint(cfg.lookahead_s / (1 + 11 * curvature) / DT).astype(int)
    )
    commands = sequence(
        state,
        size[i, 0],
        ref,
        f,
        look,
        first[0],
        (
            cfg.position_gain,
            cfg.speed_gain,
            cfg.brake_limit,
            cfg.accel_limit,
            cfg.steering_limit,
            vmax,
        ),
    )
    length = size[i, 0]
    start = {}
    base = pc.integrate(state, length, commands)[0]

    def rollout(k):
        if not k:
            start[0] = commands[0]
            return predict(i, base)
        u = commands + [OFFSETS[k][0], 0.0]
        if (
            u[:, 0].min() < -cfg.brake_limit - 1e-8
            or u[:, 0].max() > cfg.accel_limit + 1e-8
        ):
            return None
        pose, speed = pc.integrate(state, length, u)
        if speed.min() < -1e-7 or speed.max() > max(state[3], vmax) + 1e-7:
            return None
        if not scene.graph.on_road(pose, size[i]).all():
            return None
        start[k] = u[0]
        return predict(i, pose)

    result, _ = solve(
        rule,
        rollout,
        ego,
        others,
        order if zones else None,
        audit=audit,
        diagnose=f < 25,
    )
    return result, start.get(result.adjustment), first[0]


@contextmanager
def install(domain, rule, record, audit=False, m=None):
    is_ring = domain == "rounD"
    module, cls, name = (
        (ring, ring.World, "check_takeover")
        if is_ring
        else (lane, lane.CurvedWorld, "_takeover")
    )
    original = getattr(cls, name)
    constrained = module.constrained_tracking
    bank = library(domain, rule.arm == ARMS[-1], m)
    from hierarchical_world_model.rounD import interaction_handover as roles

    with np.load(
        f"results/hierarchical_world_model/{domain}/paired_handover/paired_error_bank.npz"
    ) as data:
        raw = (
            data["paths" if m is None else f"paths_{m}"][0].astype(float)
            if rule.arm != ARMS[-1]
            else np.zeros_like(data["paths"][0, :1], dtype=float)
        )
    counts = bank[1][0]

    def priority(world, values, i):
        cfg = world.assets.control
        actor = values[i]
        path = world.scene.paths[i]
        keep = ring.track_reference(
            world.vehicles[i], world.references[i], world.frame, cfg
        )[0]
        action = ring.autonomous(
            world.vehicles,
            values,
            i,
            world.scene,
            world.assets.npc,
            cfg.steering_limit,
            world.present[world.frame],
        )[0]
        ego = ring.perturb(ring.forward(world.scene.paths[0], values[0]), raw)
        hits = []
        for acc in np.clip(
            [keep, action], max(-cfg.brake_limit, -actor[3] / DT), cfg.accel_limit
        ):
            other = ring.perturb(roles.forecast_after_action(path, actor, acc), raw)
            hits.append(
                (
                    ring.oriented_box_gap(
                        ego[:, None], world.size[0], other[None], world.size[i]
                    )
                    <= 0
                ).any(-1)
            )
        mass = np.outer(counts, counts)
        saved = int(mass[hits[0] & ~hits[1]].sum())
        lost = int(mass[~hits[0] & hits[1]].sum())
        return saved > lost, saved, lost

    pending = {}

    def gate(world, values, external):
        if (
            world.mode != "selective"
            or not external
            or not world.present[world.frame, 0]
        ):
            return original(world, values, external)
        f = world.frame
        ref = world.references[0, f]
        dx = np.linalg.norm(values[0, :2] - ref[:2])
        dv = abs(values[0, 3] - ref[3])
        if dx < world.assets.deviation_m and dv < world.assets.deviation_speed:
            return
        if is_ring and world.deviated_frame < 0:
            world.deviated_frame = f
        ids = np.flatnonzero(world.present[f, 1:] & ~world.switched[1:]) + 1
        distance = np.linalg.norm(values[ids, :2] - values[0, :2], axis=1)
        for i in ids[
            distance <= (28 if is_ring else world.assets.interaction_distance)
        ]:
            result, command, first = decide(
                world, i, values, is_ring, rule, bank, audit
            )
            following, release = auxiliary(
                world, i, values, is_ring, raw, counts, rule.alpha_pct
            )
            adjust = bool(
                rule.compliant and result.adjustment and not (following or release)
            )
            record(0, f, i, replace(result, executed=adjust))
            if not hasattr(world, "m2_counts"):
                world.m2_counts = np.zeros(6, dtype=int)
            world.m2_counts += [
                1,
                adjust,
                result.trigger,
                result.preexisting,
                result.deadlock,
                result.infeasible_both,
            ]
            if not (result.trigger or following or release):
                if rule.compliant and result.adjustment:
                    pending[i] = (first, command)
                continue
            row = dict(
                frame=f,
                slot=int(i),
                support=1.0,
                nominal_support=0.0,
                state_jump_m=0.0,
                paired=result.trigger,
                following_support=float(following),
            )
            if is_ring:
                if world.first_conflict_frame < 0:
                    world.first_conflict_frame = f
                row.update(
                    merge_support=0.0,
                    trigger_pos_delta_m=dx,
                    trigger_speed_delta_mps=dv,
                )
            else:
                row.update(
                    arrival_support=0.0,
                    release_support=float(release),
                    position_delta_m=dx,
                    speed_delta_mps=dv,
                )
            world.switched[i] = True
            world.takeovers.append(row)

    def execute(graph, values, size, commands, controlled, cfg):
        constrained(graph, values, size, commands, controlled, cfg)
        for i, (first, command) in pending.items():
            assert i in controlled and np.allclose(
                commands[i], first, atol=1e-9, rtol=0
            )
            commands[i] = command
        pending.clear()

    with patch.object(
        roles.InteractionWorld, "supports_priority_response", priority
    ), patch.object(cls, name, gate), patch.object(
        module, "constrained_tracking", execute
    ):
        yield
