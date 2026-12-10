"""Verify short switched-NPC control prefixes against the mapped road envelope."""

import numpy as np

from hierarchical_world_model.rounD.world import DT, controls_forecast
from process_dataset.shared.geometry import wrap

CORRIDOR_STEPS = 14
INTEGRATION_STEPS = np.arange(CORRIDOR_STEPS)


def advance(position, heading, speed, acceleration, steer, length):
    beta = np.arctan(.5 * np.tan(steer))
    angle = heading + beta
    position = position + (DT * speed)[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    heading = heading + 2 * DT * speed * np.sin(beta) / length
    speed = np.maximum(0., speed + DT * acceleration)
    return position, heading, speed


def discrete_forecast(state, length, requested):
    """Held control at each 25 Hz Euler step, including a possible stop."""
    acceleration, steer = requested
    beta = np.arctan(.5 * np.tan(steer))
    distance = DT * np.maximum(0., state[3] + DT * INTEGRATION_STEPS * acceleration)
    yaw = 2 * distance * np.sin(beta) / length
    heading = state[2] + yaw.cumsum()
    angle = heading - yaw + beta
    position = state[:2] + (distance[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))).cumsum(axis=0)
    return np.column_stack((position, heading))


def corridor_control(graph, path, state, size, requested, settings, *, clearance=None):
    """Search bounded two-part controls when held steering approaches a boundary."""
    if clearance is None:
        horizons = np.asarray([DT, .12, .24, .36, .48, .56])
        predict = controls_forecast(state, size[0], requested[None, 0], requested[None, 1], horizons)[0]
        envelope = size
    else:
        predict = discrete_forecast(state, size[0], requested)
        envelope = size + clearance
    if graph.on_road(predict, envelope).all():
        return requested
    steering_bound = settings.steering_limit
    steering = np.unique(np.r_[np.linspace(-steering_bound, steering_bound, 21), requested[1]])
    accel = np.unique(np.maximum([requested[0], min(requested[0], -1.75), min(requested[0], -4.),
                                  -settings.brake_limit], -state[3] / DT))
    first = np.stack(np.meshgrid(accel, steering, indexing="ij"), axis=-1).reshape(-1, 2)
    trials = np.repeat(first, 5, axis=0)
    follow = np.tile([-.20, -.09, 0., .09, .20], len(first))
    a, steer = trials.T
    x = np.broadcast_to(state[:2], (len(trials), 2)).copy()
    heading = np.full(len(trials), state[2])
    speed = np.full(len(trials), state[3])
    poses = []
    for step in range(CORRIDOR_STEPS):
        turn = steer if step < 5 else np.clip(steer + follow, -steering_bound, steering_bound)
        x, heading, speed = advance(x, heading, speed, a, turn, size[0])
        poses.append(np.column_stack((x, heading)))
    positions = np.stack(poses, axis=1)
    supported = graph.on_road(positions, envelope)
    if clearance is not None and not supported[:, 0].any():
        # Recover a physically legal prefix when the current state cannot reach the padded envelope in one step.
        supported = graph.on_road(positions, size)
    prefix = np.cumprod(supported, axis=1).sum(axis=1)
    future = path.to_frenet(positions[:, -1])
    original = path.to_frenet(state[:3])
    margin = graph.on_road(positions[:, -1], size + [.06, .14])
    cost = (((trials - requested) / np.array([5., .25]))**2).sum(axis=1)
    cost += .22 * np.square(future[:, 1]) + .6 * np.square(wrap(future[:, 2])) + .12 * follow**2
    cost -= .06 * (future[:, 0] - original[0])
    i = np.argmin(cost - 100 * prefix - margin)
    return trials[i]
