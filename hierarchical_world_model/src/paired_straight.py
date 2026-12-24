"""Straight-road counterfactual feasibility at the empirical trigger interface."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from hierarchical_world_model.src import takeover
from hierarchical_world_model.src.core.dynamics import (
    DynamicsConfig,
    KinematicTrafficDynamics,
)
from hierarchical_world_model.src.highway import HighwayEnvClosedLoopWorld
from hierarchical_world_model.src.motion import motion_forecast
from hierarchical_world_model.src.paired_trajectory import evaluate
from hierarchical_world_model.src.tracking import tracking_actions


def tracking(context, reference, config, steps):
    cfg = context.cfg
    dynamics = KinematicTrafficDynamics(
        DynamicsConfig(
            speed_max_mps=100.0,
            acceleration_min_mps2=cfg.min_acceleration_mps2,
            acceleration_max_mps2=cfg.max_acceleration_mps2,
        )
    )
    state = context.current[:, 1:].double()
    valid = context.current_valid[:, 1:]
    commands = []
    for j in range(steps):
        u = tracking_actions(
            state.float(),
            reference[:, context.response_index + j],
            config,
            min_acceleration=cfg.min_acceleration_mps2,
            max_acceleration=cfg.max_acceleration_mps2,
            max_yaw_rate=cfg.max_yaw_rate_rps,
        )
        if not j:
            torch.testing.assert_close(u[valid], context.base_actions[:, 0][valid])
        commands.append(u)
        state = dynamics.step(state, u.double(), valid, cfg.dt_s)
    return torch.stack(commands, 2).cpu().numpy().astype(float)


def integrate(state, controls, dt):
    """Same old-heading translation and speed saturation as the native unicycle."""
    a, rate = controls.T
    speed = np.linalg.norm(state[2:4])
    heading = np.arctan2(state[3], max(state[2], 1e-4))
    headings = heading + dt * np.cumsum(rate)
    v = np.empty(len(controls) + 1)
    v[0] = speed
    for j, acc in enumerate(a):
        v[j + 1] = min(100.0, max(0.0, v[j] + dt * acc))
    duration = np.full_like(a, dt)
    np.divide(np.diff(v), a, out=duration, where=a != 0)
    distance = v[1:] * dt - 0.5 * a * duration**2
    theta = np.r_[heading, headings[:-1]]
    xy = state[:2] + np.cumsum(
        distance[:, None] * np.column_stack([np.cos(theta), np.sin(theta)]), 0
    )
    return np.column_stack([xy, headings])


def baseline(context, times, initial, rule):
    if rule.baseline == "previous" and context.response_index > 0:
        history = context.history[:, :-1, :1]
        valid = context.history_valid[:, :-1, :1]
        current = history[:, -1]
        horizon = times + context.cfg.dt_s
    else:
        current = initial
        history = current[:, None]
        valid = context.current_valid[:, None, :1]
        horizon = times + context.response_index * context.cfg.dt_s
    xy, yaw = motion_forecast(
        current, None, None, horizon, history=history, history_valid=valid
    )
    return torch.cat([xy, yaw[..., None]], -1)[:, :, 0].cpu().numpy()


@contextmanager
def install(rule, record, *, audit=False):
    original = HighwayEnvClosedLoopWorld._controller_context

    def capture(world, actions):
        context = original(world, actions)
        if not context.response_index:
            world.controller.paired_origin = context.current[:, :1].clone()
        world.controller.paired_inputs = (
            world.tracking_reference,
            world.tracking_config,
            world.scene_geometries,
            world.controller.paired_origin,
        )
        return context

    admission = takeover.TakeoverController._admission

    def paired(controller, context):
        reference, config, roads, start = controller.paired_inputs

        def scores(context, owned, bank, *, forecast, **kwargs):
            position, heading, errors, _, times, _ = forecast
            nominal = baseline(context, times, start, rule)
            forecast_pose = torch.cat([position, heading[..., None]], -1).cpu().numpy()
            noise = errors.cpu().numpy()
            if not rule.empirical:
                noise = np.zeros_like(noise)
            assert noise.shape[2:4] == (2, 16)
            controls = tracking(context, reference, config, len(times))
            output = np.zeros(tuple(owned.shape), np.float32)
            cfg = context.cfg
            lower = np.array([cfg.min_acceleration_mps2, -cfg.max_yaw_rate_rps])
            upper = np.array([cfg.max_acceleration_mps2, cfg.max_yaw_rate_rps])
            pending = (context.current_valid[:, 1:] & ~owned).cpu().numpy()
            for b, k in zip(*np.nonzero(pending)):
                slot = k + 1
                size = context.vehicle_dimensions[b].cpu().numpy()
                state = context.current[b, slot].cpu().numpy()
                ego = [
                    path[None] + noise[b, 0, 1]
                    for path in (nominal[b], forecast_pose[b, :, 0])
                ]
                others = {
                    j: forecast_pose[b, None, :, j] + noise[b, j, 1]
                    for j in range(1, len(size))
                    if j != slot and context.current_valid[b, j]
                }

                def rollout(offset):
                    u = controls[b, k] + np.asarray(offset) * (upper - lower)
                    if np.any((u < lower - 1e-7) | (u > upper + 1e-7)):
                        return None
                    return integrate(state, u, cfg.dt_s)[None] + noise[b, slot, 0]

                def on_road(pose):
                    lo, hi = roads[b].lateral_bounds
                    yaw = pose[..., 2]
                    half = (
                        abs(np.sin(yaw)) * size[slot, 0]
                        + abs(np.cos(yaw)) * size[slot, 1]
                    ) / 2
                    return (
                        (pose[..., 1] - half >= lo) & (pose[..., 1] + half <= hi)
                    ).all(-1)

                result = evaluate(
                    rule,
                    size,
                    slot,
                    ego,
                    others,
                    rollout,
                    on_road,
                    None,
                    audit=audit,
                    diagnose=context.response_index < 25,
                )
                record(b, context.response_index, slot, result)
                output[b, k] = result.trigger
            flag = context.current.new_tensor(output)
            return (
                flag,
                torch.where(flag.bool(), 0.0, -1.0),
                torch.where(flag.bool(), 0, -1).long(),
            )

        with patch.object(takeover, "conflict_scores", scores):
            return admission(controller, context)

    with patch.object(
        HighwayEnvClosedLoopWorld, "_controller_context", capture
    ), patch.object(takeover.TakeoverController, "_admission", paired):
        yield
