"""Differentiate the first native replan interval on HighwayEnv bicycle dynamics."""

import torch
from torch.nn import functional as F

from ads.flow_planner.rounD.flow_lqr import fit as lqr_fit, interpolated
from ads.flow_planner.rounD.flow_lqr_objective import system, wrap


DT = .04
OPEN_LOOP_STEPS = 5


def tangent(yaw):
    return torch.stack((yaw.cos(), yaw.sin()), dim=-1)


def advance(position, yaw, speed, acceleration, steering, length, speed_cap):
    slip = torch.atan(.5 * steering.tan())
    step = DT * speed
    position = position + step[:, None] * tangent(yaw + slip)
    yaw = yaw + 2. * step * slip.sin() / length
    speed = (speed + DT * acceleration).clamp(0., speed_cap)
    return position, yaw, speed


def constrain(action, turn, speed, control, speed_cap):
    lower = torch.maximum(-speed / DT, speed.new_full(speed.shape, -control.brake_limit))
    upper = torch.minimum((speed_cap - speed).clamp_min(0.) / DT, speed.new_full(speed.shape, control.accel_limit))
    return torch.maximum(torch.minimum(action, upper), lower), turn.clamp(-control.steering_limit, control.steering_limit)


def diffusion_commands(poses, speed, steering, dimensions, offset, control, speed_cap):
    length = dimensions[:, 0]
    angle = torch.atan2(poses[..., 3], poses[..., 2])
    xy = poses[..., :2] + offset[:, None, None] * tangent(angle)
    yaw = torch.zeros_like(speed)
    center = torch.stack((offset, yaw), dim=-1)
    xy = torch.cat((center[:, None], xy), dim=1)
    planned = torch.linalg.vector_norm(xy.diff(dim=1), dim=-1) / .1
    commands = []
    for frame in range(OPEN_LOOP_STEPS):
        a = 1.5 * (planned[:, int(frame * DT / .1 + 1e-8)] - speed)
        delta = xy - center[:, None]
        heading, normal = tangent(yaw), tangent(yaw + torch.pi / 2)
        forward = (delta * heading[:, None]).sum(-1)
        lateral = (delta * normal[:, None]).sum(-1)
        valid = forward >= torch.maximum(speed * .35, speed.new_full(speed.shape, 3.))[:, None]
        idx = torch.where(valid.any(1), valid.int().argmax(1), forward.argmax(1))
        lat = lateral.gather(1, idx[:, None])[:, 0]
        dist = (delta**2).sum(-1).gather(1, idx[:, None])[:, 0].clamp_min(1.)
        beta = (lat * length / dist).clamp(-.75, .75).asin()
        steer = torch.atan(2 * beta.tan())
        a, steer = constrain(a.clamp(-8., 4.), steer, speed, control, speed_cap)
        commands.append(torch.stack((a, steer), dim=-1))
        center, yaw, speed = advance(center, yaw, speed, a, steer, length, speed_cap)
    return torch.stack(commands, dim=1)


def flow_commands(poses, speed, steering, dimensions, offset, control, speed_cap):
    xy, angles, velocity, curvature = lqr_fit(poses)
    options = system()[0]
    dt, horizon = options["discretization_time"], options["tracking_horizon"]
    length, speed, steering, offset = dimensions[:, 0].double(), speed.double(), steering.double(), offset.double()
    elapsed = horizon * dt
    q, r = options["q_longitudinal"][0], options["r_longitudinal"][0]
    weight = elapsed * q / (elapsed**2 * q + r)
    qy, qh, qs = options["q_lateral"]
    yaw = torch.zeros_like(speed)
    center = torch.stack((offset, yaw), dim=-1)
    steps = torch.arange(horizon, device=poses.device, dtype=xy.dtype)
    controls = []
    for frame in range(OPEN_LOOP_STEPS):
        t = frame * DT
        pos = interpolated(xy, t, dt)
        reference_speed = interpolated(velocity, t + elapsed, dt)
        stopped = (speed <= options["stopping_velocity"]) & (reference_speed <= options["stopping_velocity"])
        accel = (reference_speed - speed) * torch.where(stopped, options["stopping_proportional_gain"], weight)
        start = int(t / dt + 1e-8)
        frac = t / dt - start
        reference_yaw = angles[:, start] + frac * wrap(angles[:, start + 1] - angles[:, start])
        curve = (1 - frac) * curvature[:, start:start + horizon] + frac * curvature[:, start + 1:start + horizon + 1]
        rear = center - offset[:, None] * tangent(yaw)
        lateral = ((rear - pos) * tangent(reference_yaw + torch.pi / 2)).sum(-1)
        heading = wrap(yaw - reference_yaw)
        travelled = dt * (speed[:, None] + steps * dt * accel[:, None])
        delta = travelled * (steering[:, None] / length[:, None] - curve)
        gain = travelled * (steps * dt / length[:, None])
        predict_heading = heading[:, None] + F.pad(delta.cumsum(-1)[:, :-1], (1, 0))
        predict_gain = F.pad(gain.cumsum(-1)[:, :-1], (1, 0))
        y_end = lateral + (travelled * predict_heading).sum(-1)
        h_end = heading + delta.sum(-1)
        y_gain = (travelled * predict_gain).sum(-1)
        h_gain = gain.sum(-1)
        numerator = qy * y_gain * y_end + qh * h_gain * wrap(h_end) + qs * elapsed * wrap(steering)
        denom = options["r_lateral"][0] + qy * y_gain.square() + qh * h_gain.square() + qs * elapsed**2
        rate = torch.where(stopped, 0., -numerator / denom)
        accel, steering = constrain(accel, steering + DT * rate, speed, control, speed_cap)
        controls.append(torch.stack((accel, steering), dim=-1))
        center, yaw, speed = advance(center, yaw, speed, accel, steering, length, speed_cap)
    return torch.stack(controls, dim=1).to(poses.dtype)


def masked_mean(value, valid):
    return (value * valid).sum() / valid.sum().clamp_min(1)


def alignment_loss(prediction, target, valid, commands, speed, steering, dimensions, control, speed_cap, algorithm,
                   *, native_lqr=False):
    offset = dimensions[:, 0] * (1.461 / 5.176)
    integration = diffusion_commands if algorithm == "diffusion_planner" and not native_lqr else flow_commands
    executed = integration(prediction, speed, steering, dimensions, offset, control, speed_cap)
    supported = torch.isfinite(commands).all(-1)
    command = torch.nan_to_num(commands)
    actual_a, actual_steer = executed.unbind(-1)
    expected_a, expected_steer = command.unbind(-1)
    a_delta = (actual_a - expected_a) / 2.
    turn_delta = (actual_steer - expected_steer) / .25
    penalty = lambda x: F.smooth_l1_loss(x, torch.zeros_like(x), beta=.35, reduction="none")
    symmetric = masked_mean(penalty(a_delta) + .45 * penalty(turn_delta), supported)
    early_yield = masked_mean(penalty(a_delta.clamp_min(0.)), supported & (expected_a < -.20))
    clear = masked_mean(penalty((-a_delta).clamp_min(0.)), supported & (expected_a >= -.05) & (speed[:, None] > 1.))
    delta = prediction[:, :15, :2] - target[:, :15, :2]
    yaw = target[:, :15, 2]
    laterally = (delta * tangent(yaw + torch.pi / 2)).sum(-1)
    forward = (delta * tangent(yaw)).sum(-1)
    geometry = masked_mean(.55 * penalty(laterally) + .25 * penalty(forward), valid[:, :15])
    return symmetric + .5 * (early_yield + clear) + geometry
