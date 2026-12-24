"""M2 straight-road adapter. The native controller retains pressure and release."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from numba import njit

from hierarchical_world_model.src import plan_applicability as plan
from hierarchical_world_model.src import takeover
from hierarchical_world_model.src.highway import HighwayEnvClosedLoopWorld
from hierarchical_world_model.src.motion import lateral_direction, motion_forecast
from hierarchical_world_model.src.weighted_feasibility import (
    ARMS,
    OFFSETS,
    Decision,
    Forecast,
    library,
    solve,
)


@njit(cache=True)
def integrate(state, commands, reference, gains, bounds, offset, width):
    dt = 0.04
    n = len(commands)
    x, y, vx, vy = state[:4]
    v = np.hypot(vx, vy)
    h = np.arctan2(vy, max(vx, 0.0001))
    lo, hi, rate = bounds
    a_gain, s_gain = gains
    base = offset[0] == 0 and offset[1] == 0
    # Limit lateral departure to at most 2.5% of mapped lane width.
    shift = min(width * 0.025, max(-width * 0.025, offset[1]))
    turn = 2 * shift / (max(1.0, v) * 1.48**2)
    path = np.empty((n, 3))
    for t in range(n):
        c, s = np.cos(h), np.sin(h)
        if base and t:
            rx, ry, rv, rh, ra, rr = reference[t]
            dx, dy = rx - x, ry - y
            error = np.arctan2(np.sin(rh - h), np.cos(rh - h))
            a = ra + 2 * a_gain * (rv - v) + a_gain**2 * (dx * c + dy * s)
            r = rr + 2 * s_gain * error + s_gain**2 * (-dx * s + dy * c) / max(v, 0.5)
            commands[t, 0] = min(hi, max(lo, a))
            commands[t, 1] = min(rate, max(-rate, r))
        a = commands[t, 0] + offset[0]
        r = commands[t, 1] + turn
        if not base and (not lo - 1e-7 <= a <= hi + 1e-7 or abs(r) > rate + 1e-7):
            return None
        nv = min(100.0, max(0.0, v + a * dt))
        t_acc = dt if a == 0 else min(dt, (nv - v) / a)
        distance = nv * dt - 0.5 * a * t_acc**2
        x += distance * c
        y += distance * s
        h += dt * r
        path[t, 0], path[t, 1], path[t, 2] = x, y, h
        v = nv
    return path, commands[0, 0] + offset[0], commands[0, 1] + turn


def nominal(context, origin, times, actual):
    """Ego trend extrapolated from its initial state, the nominal reference."""
    if not context.response_index:
        return actual
    xy, h = motion_forecast(
        origin,
        None,
        None,
        times + context.response_index * context.cfg.dt_s,
        history=origin[:, None],
        history_valid=context.current_valid[:, None, :1],
    )
    return torch.cat((xy, h[..., None]), -1)[:, :, 0].cpu().numpy().astype(float)


@contextmanager
def install(rule, record, audit=False, m=None):
    errors, counts = library("highD", rule.arm == ARMS[-1], m)
    radii = np.hypot(errors[..., 0], errors[..., 1]).max((1, 2))
    context_for = HighwayEnvClosedLoopWorld._controller_context
    forward = takeover.TakeoverController.forward

    def bundle(context, owned, bank, *, horizon_s, dt):
        nonlocal index
        n = min(
            int(horizon_s / dt + 1e-6),
            context.planned_path_xy.shape[1] - context.response_index,
        )
        times = torch.arange(1, n + 1, device=context.current.device) * dt
        pos, heading, groups, changes = plan.forecast_poses(context, owned, times)
        index = groups.cpu().numpy()
        accel = plan.observed_acceleration(
            context.current,
            history=context.history,
            history_valid=context.history_valid,
            dt=dt,
        )
        zero = pos.new_zeros((*groups.shape, 2, 1, n, 3))
        return pos, heading, zero, changes, times, accel

    def interactions(context, forecast, past, started):
        # Release is independent of the error measure. Replace only the median
        # of the following-pressure kernel with its product-weighted value.
        raw, influence, event = plan.interaction_scores(
            context, forecast, past, started
        )
        if past is None:
            return raw, influence, event
        state, valid, dims = (
            context.current,
            context.current_valid,
            context.vehicle_dimensions,
        )
        gap, speed, lead_v, lead = plan.physical_leader_observation(state, valid, dims)
        old = plan.physical_leader_observation(*past, dims)[3]
        t, accel = forecast[-2:]
        b = torch.arange(len(state), device=state.device)[:, None]
        use = (
            (lead >= 0)
            & (old == lead)
            & valid
            & past[1]
            & (accel[b, lead.clamp_min(0), 0] > 0)
            & (gap <= speed * t[-1])
            & (lead_v - speed <= context.cfg.max_acceleration_mps2 * t[-1])
        )
        for b, k in zip(*np.nonzero(use[:, 1:].cpu().numpy())):
            i = k + 1
            j = int(lead[b, i])

            def samples(actor):
                noise = errors[index[b, actor], :, : len(t)].copy()
                noise[..., 1:] *= signs[b, actor]
                return now[b, :, actor] + noise

            x, y = samples(i)[:, None], samples(j)[None]
            h = x[..., 2]
            d = y - x
            along = d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h)
            pred = along - 0.5 * (
                size[b, i, 0]
                + size[b, j, 0] * abs(np.cos(d[..., 2]))
                + size[b, j, 1] * abs(np.sin(d[..., 2]))
            )
            change = np.maximum(0.0, pred - float(gap[b, i]))
            mass = np.outer(counts[index[b, i]], counts[index[b, j]]).ravel()

            def median(values):
                order = values.ravel().argsort()
                return values.ravel()[
                    order[np.searchsorted(2 * mass[order].cumsum(), mass.sum())]
                ]

            value = float(median(change.max(-1))) / max(1.0, float(speed[b, i]))
            raw[b, k, 0] = value
            influence[b, k, 0] = j if value else -1
            event[b, k, 0] = t[int(median(change.argmax(-1)))] if value else -1.0
        return raw, influence, event

    def capture(world, actions):
        context = context_for(world, actions)
        if not context.response_index:
            world.controller.m2_origin = context.current[:, :1].clone()
        world.controller.m2_inputs = (
            world.tracking_reference,
            world.tracking_config,
            world.scene_geometries,
            world.controller.m2_origin,
        )
        return context

    index = signs = size = now = None
    events = []

    def scores(context, owned, bank, *, forecast, forecast_owned, **kwargs):
        nonlocal signs, size, now
        pos, angle, _, _, times, accel = forecast
        now = torch.cat((pos, angle[..., None]), -1).cpu().numpy().astype(float)
        prior = nominal(context, origin, times, now[:, :, 0])
        sign = lateral_direction(context.current, accel)
        trend = pos[:, :, 1:, 1] - context.current[:, None, 1:, 1]
        peak = trend.gather(1, trend.abs().argmax(1, keepdim=True)).squeeze(1)
        sign[:, 1:] = torch.where(
            forecast_owned, sign[:, 1:], torch.where(peak < 0, -1.0, 1.0)
        )
        signs = sign.cpu().numpy()
        size = context.vehicle_dimensions.cpu().numpy().astype(float)
        states = context.current.cpu().numpy().astype(float)
        valid = context.current_valid.cpu().numpy()
        base = context.base_actions[:, 0].cpu().numpy()
        f = context.response_index
        n = len(times)
        ref = reference[:, f : f + n].cpu().numpy()
        cfg = context.cfg
        bounds = (
            cfg.min_acceleration_mps2,
            cfg.max_acceleration_mps2,
            cfg.max_yaw_rate_rps,
        )
        gains = (config.longitudinal_frequency, config.lateral_frequency)
        flag = np.zeros(owned.shape, np.float32)
        radius = np.linalg.norm(size, axis=-1) / 2 + radii[index]
        # Conservative reach: a neighbour that cannot come within envelope
        # distance of the actual ego path needs no integration.
        horizon = float(times[-1])
        reach = (
            np.hypot(states[:, 1:, 2], states[:, 1:, 3]) * horizon
            + 0.5 * cfg.max_acceleration_mps2 * horizon**2
        )
        gap = now[:, :, :1, :2] - states[:, None, 1:, :2]
        nearest = np.sqrt(np.einsum("btij,btij->bti", gap, gap).min(1))
        screened = nearest > reach + radius[:, :1] + radius[:, 1:] + 1e-6
        for b, k in zip(*np.nonzero(valid[:, 1:] & ~owned.cpu().numpy())):
            i = k + 1
            width = float(min(roads[b].lane_widths))
            lo, hi = roads[b].lateral_bounds
            commands = np.empty((n, 2))
            commands[0] = base[b, k]

            def forecast_for(j, path):
                group = index[b, j]
                noise = errors[group, :, :n].copy()
                noise[..., 1:] *= signs[b, j]
                return Forecast(path, size[b, j], noise, counts[group])

            selected = {}
            if not audit and screened[b, k]:
                result = Decision(False, False, False, 0, False, 1)
            else:
                initial = integrate(
                    states[b, i], commands, ref[b, :, k], gains, bounds, OFFSETS[0], width
                )
                original = initial[0]
                gap_ego = now[b, :, 0, :2] - original[:, :2]
                close = (
                    np.einsum("ij,ij->i", gap_ego, gap_ego).min()
                    <= (radius[b, 0] + radius[b, i] + 1.0e-8) ** 2
                )

                def rollout(j):
                    if not j:
                        selected[0] = initial[1:]
                        return forecast_for(i, original)
                    value = integrate(
                        states[b, i],
                        commands,
                        ref[b, :, k],
                        gains,
                        bounds,
                        OFFSETS[j],
                        width,
                    )
                    if value is None:
                        return None
                    path, a, r = value
                    half = (
                        abs(np.sin(path[:, 2])) * size[b, i, 0]
                        + abs(np.cos(path[:, 2])) * size[b, i, 1]
                    ) / 2
                    if (path[:, 1] - half < lo).any() or (path[:, 1] + half > hi).any():
                        return None
                    selected[j] = (a, r)
                    return forecast_for(i, path)

                if not audit and not close:
                    result = Decision(False, False, False, 0, False, 1)
                else:
                    ego = [forecast_for(0, p) for p in (prior[b], now[b, :, 0])]

                    def others():
                        return [
                            forecast_for(j, now[b, :, j])
                            for j in np.flatnonzero(valid[b])
                            if j not in (0, i)
                        ]

                    result, _ = solve(
                        rule, rollout, ego, others, audit=audit, diagnose=f < 25
                    )
            if screened[b, k]:
                assert not (result.trigger or result.adjustment)
            events.append((b, k, result, selected.get(result.adjustment)))
            flag[b, k] = result.trigger
        output = context.current.new_tensor(flag)
        return (
            output,
            torch.where(output.bool(), 0.0, -1.0),
            torch.where(output.bool(), 0, -1).long(),
        )

    reference = config = roads = origin = None

    def run(controller, context, **kwargs):
        nonlocal reference, config, roads, origin
        reference, config, roads, origin = controller.m2_inputs
        events.clear()
        result = forward(controller, context, **kwargs)
        entered = result.takeover_started.cpu().numpy()
        actions = result.actions
        for b, k, event, command in events:
            adjust = bool(rule.compliant and event.adjustment and not entered[b, k])
            if not hasattr(controller, "m2_counts"):
                controller.m2_counts = np.zeros(6, dtype=int)
            controller.m2_counts += [
                1,
                adjust,
                event.trigger,
                event.preexisting,
                event.deadlock,
                event.infeasible_both,
            ]
            record(b, context.response_index, k + 1, replace(event, executed=adjust))
            if adjust:
                if actions is result.actions:
                    actions = actions.clone()
                actions[b, 0, k] = actions.new_tensor(command)
        return replace(
            result,
            actions=actions,
            delta_ax=actions[:, 0, :, 0] - context.base_actions[:, 0, :, 0],
        )

    with (
        patch.object(HighwayEnvClosedLoopWorld, "_controller_context", capture),
        patch.object(takeover, "forecast_bundle", bundle),
        patch.object(takeover, "interaction_scores", interactions),
        patch.object(takeover, "conflict_scores", scores),
        patch.object(takeover.TakeoverController, "forward", run),
    ):
        yield
