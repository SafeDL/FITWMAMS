from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.flow_lqr import HORIZONS, ROLLOUT_STEPS, lqr_rollout
from hierarchical_world_model.rounD.world import Control, DT, tangent
from highway_env.vehicle.kinematics import Vehicle


@pytest.mark.parametrize("speed0,speed_plan,curvature", [(6., 7., .04), (.0, .0, .0), (8., 5., -.03)])
def test_differentiable_lqr_matches_native_tracker_and_vehicle(speed0, speed_plan, curvature):
    length, width, offset, steering = 4.7, 1.9, 1.3, .02
    control = Control()
    path = speed_plan * np.arange(1, 81) * .1
    heading = path * curvature
    xy = np.column_stack((np.sin(heading) / curvature, (1 - np.cos(heading)) / curvature)) if curvature else np.column_stack((path, heading))
    poses = np.column_stack((xy, heading))
    policy = torch.tensor(np.column_stack((xy, np.cos(heading), np.sin(heading)))[None], requires_grad=True)
    parameters = [torch.tensor([value]) for value in (speed0, steering, length, offset)]
    commands, outcomes = lqr_rollout(policy, *parameters, control)
    observation = {"state": np.array([offset, 0., speed0, 0., 0., 0.]), "offset": offset, "heading": 0.}
    tracker = NativeTracker(poses, observation, 0)
    state = SimpleNamespace(frame=0, size=np.array([[length, width]]), trace=np.zeros((ROLLOUT_STEPS + 1, 1, 6)))
    vehicle = Vehicle(None, [offset, 0.], heading=0., speed=speed0)
    vehicle.LENGTH, vehicle.MIN_SPEED = length, 0.
    actual, path = [], []
    for n in range(ROLLOUT_STEPS + 1):
        state.frame = n
        state.trace[n, 0] = [*vehicle.position, vehicle.heading, vehicle.speed, 0., steering]
        path.append(np.r_[vehicle.position - offset * tangent(vehicle.heading), vehicle.speed])
        if n == ROLLOUT_STEPS:
            break
        acceleration, steering = tracker.command(state)
        acceleration = np.clip(acceleration, max(-control.brake_limit, -vehicle.speed / DT), control.accel_limit)
        steering = np.clip(steering, -control.steering_limit, control.steering_limit)
        vehicle.act({"acceleration": float(acceleration), "steering": float(steering)})
        vehicle.step(DT)
        actual.append([acceleration, steering])
    expected = np.column_stack([np.interp(HORIZONS, np.arange(len(path)) * DT, signal) for signal in np.array(path).T])
    np.testing.assert_allclose(commands[0].detach(), actual[:5], atol=2e-5)
    np.testing.assert_allclose(outcomes[0].detach(), expected, atol=2e-5)
    (commands.square().sum() + outcomes.square().sum()).backward()
    assert bool(torch.isfinite(policy.grad).all())
