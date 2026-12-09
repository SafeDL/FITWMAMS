"""Differentiable first command of the pinned nuPlan LQR and its repair loss."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from ads.flow_planner.rounD.gate_a_adapters import native_api
from hierarchical_world_model.rounD.world import DT


@lru_cache(maxsize=1)
def system():
    options = native_api()[10]
    size = 80
    dt = options["discretization_time"]
    design = dt**2 * np.tri(size)
    design[:, 0] = dt
    difference = np.diff(np.eye(size - 1), axis=0)
    difference = np.column_stack((np.zeros(size - 2), difference))
    speed_fit = np.linalg.pinv(design.T @ design + options["jerk_penalty"] * difference.T @ difference) @ design.T
    curvature_regularizer = np.full(size, options["curvature_rate_penalty"])
    curvature_regularizer[0] = 1e-10  # The pinned nuPlan tracker_utils default.
    return options, design, speed_fit, curvature_regularizer


def wrap(angle):
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def profile(first, derivative, dt):
    return first[:, None] + F.pad(torch.cumsum(derivative * dt, dim=-1), (1, 0))


def first_command(trajectory, current_speed, current_steering, length, settings):
    """Return clipped acceleration and steering for the native replan frame."""
    output = trajectory.double()
    vx, vy = output[..., 2], output[..., 3]
    valid = torch.square(vx) + torch.square(vy) > 1e-12
    angles = torch.atan2(torch.where(valid, vy, 0.), torch.where(valid, vx, 1.))
    xy = F.pad(output[..., :2], (0, 0, 1, 0))
    yaw = F.pad(angles, (1, 0))
    unit = torch.stack((yaw[:, :-1].cos(), yaw[:, :-1].sin()), dim=-1)
    longitudinal = (xy.diff(dim=1) * unit).sum(-1)
    options, raw_design, raw_fit, regularizer = system()
    dt = options["discretization_time"]
    speed_params = longitudinal @ torch.as_tensor(raw_fit.T, device=output.device)
    velocities = profile(speed_params[:, 0], speed_params[:, 1:], dt)

    design = velocities[..., None] * torch.as_tensor(raw_design, device=output.device)
    transposed = design.transpose(1, 2)
    matrix = transposed @ design + torch.diag(torch.as_tensor(regularizer, device=output.device))
    right = (transposed @ wrap(yaw.diff(dim=1))[..., None]).squeeze(-1)
    turning = torch.linalg.solve(matrix, right)
    curvature = profile(turning[:, 0], turning[:, 1:], dt)

    horizon = options["tracking_horizon"]
    reference_speed = velocities[:, horizon]
    speed, steering, wheelbase = (value.double() for value in (current_speed, current_steering, length))
    q = options["q_longitudinal"][0]
    r = options["r_longitudinal"][0]
    elapsed = horizon * dt
    accel = (reference_speed - speed) * (elapsed * q / (elapsed**2 * q + r))
    stopping = (reference_speed <= options["stopping_velocity"]) & (speed <= options["stopping_velocity"])
    accel = torch.where(stopping, options["stopping_proportional_gain"] * (reference_speed - speed), accel)

    lateral, heading = torch.zeros_like(speed), torch.zeros_like(speed)
    lateral_by_rate, heading_by_rate = torch.zeros_like(speed), torch.zeros_like(speed)
    for i in range(horizon):
        travel = dt * (speed + i * dt * accel)
        lateral = lateral + travel * heading
        heading = heading + travel * (steering / wheelbase - curvature[:, i])
        lateral_by_rate = lateral_by_rate + travel * heading_by_rate
        heading_by_rate = heading_by_rate + travel * (i * dt / wheelbase)
    q_lat, q_heading, q_steering = options["q_lateral"]
    error = q_lat * lateral_by_rate * lateral + q_heading * heading_by_rate * wrap(heading) + q_steering * elapsed * wrap(steering)
    gain = (options["r_lateral"][0] + q_lat * torch.square(lateral_by_rate)
            + q_heading * torch.square(heading_by_rate) + q_steering * elapsed**2)
    steer_rate = torch.where(stopping, 0., -error / gain)
    lower = torch.maximum(-speed / DT, torch.as_tensor(-settings.brake_limit, device=output.device))
    first_accel = torch.minimum(torch.maximum(accel, lower), torch.as_tensor(settings.accel_limit, device=output.device))
    first_steer = (steering + DT * steer_rate).clamp(-settings.steering_limit, settings.steering_limit)
    return first_accel.to(trajectory.dtype), first_steer.to(trajectory.dtype)


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def execution_loss(prediction, target, valid, control, speed, steering, length, command, conflict, *, decouple, braking_weight=0.):
    """Track valid measured suffix positions and executable native controls."""
    actual_acceleration, actual_steering = first_command(prediction, speed, steering, length, control)
    first, second = command.unbind(dim=-1)
    valid_command = valid[:, 0]
    allow_progress = ~(conflict & first.gt(0.)) if decouple else torch.ones_like(conflict)
    first_speed = (F.smooth_l1_loss(actual_acceleration * DT, first * DT, reduction="none", beta=.10))
    speed_error = masked_mean(first_speed, valid_command & allow_progress)
    steering_error = masked_mean(F.smooth_l1_loss(actual_steering / .25, second / .25, reduction="none"), valid_command)
    n = min(15, prediction.shape[1])
    heading = target[:, :n, 2]
    tangent = torch.stack((heading.cos(), heading.sin()), dim=-1)
    normal = torch.stack((-heading.sin(), heading.cos()), dim=-1)
    error = prediction[:, :n, :2] - target[:, :n, :2]
    lateral = (error * normal).sum(-1)
    longitudinal = (error * tangent).sum(-1)
    xy_valid = valid[:, :n]
    lateral_loss = masked_mean(F.smooth_l1_loss(lateral, torch.zeros_like(lateral), reduction="none", beta=.3), xy_valid)
    longitudinal_loss = masked_mean(F.smooth_l1_loss(longitudinal, torch.zeros_like(longitudinal), reduction="none", beta=.5),
                                   xy_valid & allow_progress[:, None])
    loss = speed_error + .45 * steering_error + .70 * lateral_loss + .35 * longitudinal_loss
    if braking_weight:
        # One 25-Hz velocity increment is small. Supervise the executed acceleration
        # directly when the witnessed safe response brakes for an observed constraint.
        needs_braking = valid_command & conflict & first.lt(0.)
        excess = (actual_acceleration - first).clamp_min(0.) / 2.
        shortfall = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none", beta=.25)
        loss = loss + braking_weight * masked_mean(shortfall, needs_braking)
    return loss
