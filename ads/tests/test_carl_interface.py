from dataclasses import replace

from pathlib import Path

import numpy as np
import pytest
import torch

from ads.carl.policy import CaRLPolicy
from ads.common.control import (
    CARL_MAX_STEERING,
    ContinuousController,
    carl_action_commands,
)
from ads.common.environment import PolicyEnvironment
from ads.common.observations import carl_observation
from ads.common.nuplan.export import export_policy


def test_carl_raster_matches_official_forward_right_and_route_roadblock(
    instance, world_factory
):
    env = PolicyEnvironment("carl", [instance], world_factory)
    observation, _ = env.reset()
    bev = observation["bev_semantics"]
    assert bev[8, 128, 100] > 0
    assert bev[8, 156, 128] == 0
    np.testing.assert_array_equal(bev[0], bev[1])
    assert bev[1, 136, 100] == 255  # Adjacent lane is in the same route roadblock.
    assert bev[5, 128, 120] == 255
    assert bev[0, 130, 120] == 255 and bev[5, 130, 120] == 0
    assert not bev[[3, 4, 7]].any()

    scene = env.causal_scene()
    states = scene.states.copy()
    states[1, :2] = (20, 4)
    changed = carl_observation(replace(scene, states=states))["bev_semantics"]
    assert changed[6, 136, 140] > 0  # 20 m forward, 4 m left in official axes.
    assert changed[6, 120, 140] == 0


@pytest.mark.parametrize(
    "action,steering,speed,acceleration,expected_acceleration",
    [
        ((1, 0.25), 0.1, 20, 0, 2.4),
        ((-1, -0.25), -0.1, 20, 0, -3.2),
        ((-1, 0), 0, 0.1, -0.4, 0.2),
    ],
)
def test_carl_default_action_scaling(
    action, steering, speed, acceleration, expected_acceleration
):
    result_acceleration, rate = carl_action_commands(
        action, steering=steering, speed=speed, acceleration=acceleration
    )
    assert result_acceleration == pytest.approx(expected_acceleration)
    assert steering + 0.1 * rate == pytest.approx(action[1] * CARL_MAX_STEERING)


def test_carl_actuator_filters_limits_and_stationary_steering(instance):
    controller = ContinuousController(instance.event)
    controller.update_target((1, 0.1))
    control = controller.control(instance.event.initial_states[0])
    assert control[0] == pytest.approx(2.4 * 0.04 / 0.24)
    assert 0 < controller.steering < CARL_MAX_STEERING * 0.1
    assert controller.steering_rate == pytest.approx(controller.steering / 0.04)
    controller.update_target((1, 1))
    for _ in range(20):
        control = controller.control(instance.event.initial_states[0])
        assert abs(control[1]) <= 0.600001

    state = instance.event.initial_states[0].copy()
    state[2:] = 0
    controller = ContinuousController(instance.event)
    controller.update_target((0, 0.1))
    assert controller.control(state)[1] == 0
    assert controller.steering > 0  # Wheels can turn without forward motion.


def test_carl_observation_uses_executed_steering_and_resets(instance, world_factory):
    env = PolicyEnvironment("carl", [instance], world_factory)
    first, _ = env.reset()
    observation, *_ = env.step(np.asarray((0, 0.02), np.float32))
    assert observation["measurements"][6] == pytest.approx(env.controller.steering)
    assert observation["measurements"][7] == pytest.approx(env.controller.steering_rate)
    again, _ = env.reset()
    for key in first:
        np.testing.assert_array_equal(first[key], again[key])


def test_native_export_preserves_parameters_and_actions(
    instance, world_factory, tmp_path
):
    torch.set_num_threads(1)
    policy = CaRLPolicy.load("ads/carl/artifacts/official.pth")
    with torch.no_grad():
        policy.network.dist_mu[0].bias.add_(0.1)
    checkpoint, output = tmp_path / "source.pth", tmp_path / "native.pth"
    torch.save(policy.network.state_dict(), checkpoint)
    export_policy("carl", checkpoint, output)
    state = torch.load(output, weights_only=True)
    assert all(torch.is_tensor(v) for v in state.values())
    restored = CaRLPolicy.load(output)
    for key, value in policy.network.state_dict().items():
        torch.testing.assert_close(value.cpu(), state[key], rtol=0, atol=0)
    observation, _ = PolicyEnvironment("carl", [instance], world_factory).reset()
    np.testing.assert_array_equal(
        policy.predict(observation)[0], restored.predict(observation)[0]
    )


def test_selected_official_carl_checkpoint_matches_published_hash_and_loads(
    instance, world_factory
):
    from ads.common.instances import file_hash

    local = Path(__file__).resolve().parents[1] / "carl/artifacts/official.pth"
    assert local.is_file() and not local.is_symlink()
    assert file_hash(local) == "b3d7c9f687743dd3a9b2377b177ada37dc4ae7c9a563a853c18b3158b8d2954d"
    policy = CaRLPolicy.load(local)
    observation, _ = PolicyEnvironment("carl", [instance], world_factory).reset()
    action, _ = policy.predict(observation)
    assert np.isfinite(action).all() and action.shape == (2,)
