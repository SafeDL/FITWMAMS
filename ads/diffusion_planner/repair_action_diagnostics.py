"""Compute tracker acceleration commands from planned trajectories."""

import numpy as np

from ads.common.control import NuplanTrajectoryController


def tracker_action(event, state, plan):
    tracker = NuplanTrajectoryController(event)
    tracker.current_ego = state.copy()
    tracker.update_target(plan)
    control = tracker.control(state)
    speed = float(np.linalg.norm(state[2:4]))
    return dict(target_mps=tracker.speeds[:2].tolist(),
                requested_acceleration=1.5 * (tracker.target_speed_mps - speed),
                acceleration=float(control[0]), yaw=float(control[1]))
