"""Differentiate the native nuPlan tracker and HighwayEnv focal integration."""

import torch
from torch.nn import functional as F

from ads.flow_planner.rounD.flow_lqr_objective import masked_mean, profile, system, wrap
from hierarchical_world_model.rounD.world import DT

DECISIONS = 5
HORIZONS = (.5, 1., 1.5)
ROLLOUT_STEPS = 38


def fit(trajectory):
    output = trajectory.double()
    xy = F.pad(output[..., :2], (0, 0, 1, 0))
    vx, vy = output[..., 2], output[..., 3]
    supported = vx.square() + vy.square() > 1e-12
    yaw = F.pad(torch.atan2(torch.where(supported, vy, 0.), torch.where(supported, vx, 1.)), (1, 0))
    direction = torch.stack((yaw[:, :-1].cos(), yaw[:, :-1].sin()), dim=-1)
    length = (xy.diff(dim=1) * direction).sum(-1)
    options, raw_design, raw_fit, regularizer = system()
    dt = options["discretization_time"]
    fitted = length @ torch.as_tensor(raw_fit.T, device=output.device)
    velocity = profile(fitted[:, 0], fitted[:, 1:], dt)
    design = velocity[..., None] * torch.as_tensor(raw_design, device=output.device)
    transposed = design.transpose(1, 2)
    curve = torch.linalg.solve(transposed @ design + torch.diag(torch.as_tensor(regularizer, device=output.device)),
                               (transposed @ wrap(yaw.diff(dim=1))[..., None]).squeeze(-1))
    return xy, yaw, velocity, profile(curve[:, 0], curve[:, 1:], dt)


def interpolated(series, t, dt):
    lower = int(t / dt + 1e-9)
    relative = t / dt - lower
    return series[:, lower] * (1 - relative) + series[:, lower + 1] * relative


def lqr_rollout(trajectory, speed, steer, length, offset, control):
    """Track one prediction through 38 physical steps using the pinned LQR gains."""
    xy, yaw, velocity, curvature = fit(trajectory)
    options = system()[0]
    dt, n = options["discretization_time"], options["tracking_horizon"]
    indices = torch.arange(n, device=trajectory.device, dtype=torch.float64)
    elapsed = n * dt
    q, r = options["q_longitudinal"][0], options["r_longitudinal"][0]
    longitudinal_gain = elapsed * q / (elapsed**2 * q + r)
    qy, qh, qs = options["q_lateral"]
    sr = options["r_lateral"][0]
    speed, steer, length, offset = [item.double() for item in (speed, steer, length, offset)]
    heading = torch.zeros_like(speed)
    center = torch.stack((offset, heading), dim=-1)
    rear = torch.zeros_like(center)
    states, commands = [], []
    for frame in range(ROLLOUT_STEPS):
        now = frame * DT
        reference_speed = interpolated(velocity, now + elapsed, dt)
        x_ref = interpolated(xy, now, dt)
        start = int(now / dt + 1e-9)
        alpha = now / dt - start
        h_ref = yaw[:, start] + alpha * wrap(yaw[:, start + 1] - yaw[:, start])
        curve = (1 - alpha) * curvature[:, start:start + n] + alpha * curvature[:, start + 1:start + n + 1]
        normal = torch.stack((-h_ref.sin(), h_ref.cos()), dim=-1)
        y_error = ((rear - x_ref) * normal).sum(-1)
        h_error = wrap(heading - h_ref)
        stopped = (speed <= options["stopping_velocity"]) & (reference_speed <= options["stopping_velocity"])
        acceleration = (reference_speed - speed) * torch.where(stopped, options["stopping_proportional_gain"], longitudinal_gain)
        travel = dt * (speed[:, None] + indices * dt * acceleration[:, None])
        yaw_increment = travel * (steer[:, None] / length[:, None] - curve)
        gain_increment = travel * (indices * dt / length[:, None])
        heading_at_step = h_error[:, None] + F.pad(yaw_increment.cumsum(-1)[:, :-1], (1, 0))
        by_rate_at_step = F.pad(gain_increment.cumsum(-1)[:, :-1], (1, 0))
        y_terminal = y_error + (travel * heading_at_step).sum(-1)
        h_terminal = h_error + yaw_increment.sum(-1)
        y_gain = (travel * by_rate_at_step).sum(-1)
        h_gain = gain_increment.sum(-1)
        numerator = qy * y_gain * y_terminal + qh * h_gain * wrap(h_terminal) + qs * elapsed * wrap(steer)
        denominator = sr + qy * y_gain.square() + qh * h_gain.square() + qs * elapsed**2
        steer_rate = torch.where(stopped, 0., -numerator / denominator)
        steer = (steer + DT * steer_rate).clamp(-control.steering_limit, control.steering_limit)
        acceleration = torch.maximum(acceleration.clamp(-control.brake_limit, control.accel_limit), -speed / DT)

        if frame < DECISIONS:
            commands.append(torch.stack((acceleration, steer), dim=-1))
        slip = torch.atan(.5 * steer.tan())
        angle = heading + slip
        center = center + (DT * speed)[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
        heading = heading + 2 * DT * speed * slip.sin() / length
        speed = (speed + DT * acceleration).clamp(0., 40.)
        rear = center - offset[:, None] * torch.stack((heading.cos(), heading.sin()), dim=-1)
        states.append(torch.cat((rear, speed[:, None]), dim=-1))
    outcomes = torch.stack(states, dim=1)
    endpoints = torch.stack([interpolated(outcomes, t - DT, DT) for t in HORIZONS], dim=1)
    return torch.stack(commands, dim=1).to(trajectory.dtype), endpoints.to(trajectory.dtype)


def loss(prediction, control, *, speed, steer, length, offset, commands, command_valid,
         endpoints, endpoint_valid, target, target_valid, conflict, bidirectional):
    simulated, progress = lqr_rollout(prediction, speed, steer, length, offset, control)
    actual_a, actual_turn = simulated.unbind(-1)
    desired_a, desired_turn = commands.unbind(-1)
    constrained = conflict[:, None]
    allowed_accel = command_valid & ~(constrained & desired_a.gt(.05))
    needs_brake = command_valid & constrained & desired_a.lt(-.10)
    maintains_flow = desired_a.ge(-.10) & speed[:, None].ge(4.)
    needs_flow = command_valid & ~constrained & (desired_a.gt(.10) | maintains_flow)
    a_loss = masked_mean(F.smooth_l1_loss(actual_a / 2, desired_a / 2, reduction="none", beta=.35), allowed_accel)
    s_loss = masked_mean(F.smooth_l1_loss(actual_turn / .25, desired_turn / .25, reduction="none"), command_valid)
    directional = (actual_a - desired_a).clamp_min(0.) / 2.
    brake = masked_mean(F.smooth_l1_loss(directional, torch.zeros_like(directional), reduction="none", beta=.25), needs_brake)
    directional = (desired_a - actual_a).clamp_min(0.) / 2.
    pace = masked_mean(F.smooth_l1_loss(directional, torch.zeros_like(directional), reduction="none", beta=.25), needs_flow)

    idx = torch.as_tensor([4, 9, 14], device=target.device)
    expected_heading = target[:, idx, 2]
    tangent = torch.stack((expected_heading.cos(), expected_heading.sin()), dim=-1)
    normal = torch.stack((-expected_heading.sin(), expected_heading.cos()), dim=-1)
    spatial = progress[..., :2] - endpoints[..., :2]
    lateral = (spatial * normal).sum(-1)
    lateral_error = masked_mean(F.smooth_l1_loss(lateral, torch.zeros_like(lateral), reduction="none", beta=.30), endpoint_valid)
    speed_mask = endpoint_valid & ~(constrained & endpoints[..., 2].gt(speed[:, None] + .05))
    speed_error = masked_mean(F.smooth_l1_loss(progress[..., 2], endpoints[..., 2], reduction="none", beta=.50), speed_mask)

    heading = target[..., 2]
    tangent = torch.stack((heading.cos(), heading.sin()), dim=-1)
    normal = torch.stack((-heading.sin(), heading.cos()), dim=-1)
    delta = prediction[..., :2] - target[..., :2]
    lateral = (delta * normal).sum(-1)
    longitudinal = (delta * tangent).sum(-1)
    fit_lateral = masked_mean(F.smooth_l1_loss(lateral, torch.zeros_like(lateral), reduction="none", beta=.4), target_valid)
    allow_progress = ~(conflict & desired_a[:, 0].gt(.05))
    fit_longitudinal = masked_mean(F.smooth_l1_loss(longitudinal, torch.zeros_like(longitudinal), reduction="none", beta=.5),
                                  target_valid & allow_progress[:, None])
    return (a_loss + .45 * s_loss + .40 * speed_error + .55 * lateral_error + .20 * fit_lateral + .16 * fit_longitudinal
            + .9 * brake + (.9 * pace if bidirectional else 0.))
