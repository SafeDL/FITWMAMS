"""Variable-horizon evaluation is the same physical plant and time contract."""

import numpy as np
import pytest
import torch

from hierarchical_world_model.src.evaluation.logged import (
    logged_traffic_rollout,
)
from hierarchical_world_model.src.randomness import WorldExogenousState
from hierarchical_world_model.src.shared_evaluation import highway_rollout
from hierarchical_world_model.src.takeover import TakeoverController
from hierarchical_world_model.src.evaluation.traffic import compare_trace
from hierarchical_world_model.tests.traffic_context import THETA, context


def fixture(steps):
    c = context()
    states = np.broadcast_to(c.current.numpy()[:, None], (1, 25 + steps, 7, 6)).copy()
    states[..., 0] += np.arange(-24, steps + 1)[None, :, None] * 0.8
    arrays = {
        "agent_states": states,
        "agent_valid": np.ones(states.shape[:-1], bool),
        "vehicle_dimensions": c.vehicle_dimensions.numpy(),
        "map_polylines": c.map_polylines.numpy(),
        "map_polyline_valid": c.map_polyline_valid.numpy(),
    }
    return (
        arrays,
        states[:, 25:, 1:, :2].copy(),
        WorldExogenousState.sample(1, seed=71, response_steps=steps),
    )


def test_short_adapter_is_bitwise_identical_to_frozen_tracker():
    torch.set_num_threads(1)
    arrays, plan, u = fixture(149)
    expected = highway_rollout(arrays, np.array([0]), plan, u)
    actual = logged_traffic_rollout(arrays, plan, u)
    for key in (
        "states",
        "actions",
        "base_actions",
        "crashed",
        "offroad",
        "pairs",
        "initial_states",
        "road_step_calls",
    ):
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize("steps", [1, 300])
def test_first_last_steps_and_replay(steps):
    torch.set_num_threads(1)
    arrays, plan, u = fixture(steps)
    a, b = (
        logged_traffic_rollout(arrays, plan, u),
        logged_traffic_rollout(arrays, plan, u),
    )
    assert a["states"].shape == (1, steps, 7, 6)
    assert a["actions"].shape == (1, steps, 6, 2)
    assert a["road_step_calls"].item() == steps
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_allclose(
        a["states"][0, 0, :, 0], arrays["agent_states"][0, 24, :, 0] + 0.8, atol=1e-5
    )
    np.testing.assert_allclose(
        a["states"][0, -1, :, 0],
        arrays["agent_states"][0, 24, :, 0] + 0.8 * steps,
        atol=0.002,
    )


def test_reference_expires_once_and_continues_with_full_random_horizon():
    torch.set_num_threads(1)
    arrays, plan, u = fixture(180)
    policy = TakeoverController(THETA)
    trace = logged_traffic_rollout(arrays, plan[:, :149], u, controller=policy)
    assert np.all(trace["takeover_started"].sum(1) == 1)
    assert np.all(trace["takeover_reason"][:, 149] == 3)
    assert np.all(trace["takeover_owned"][:, 149:])
    assert trace["road_step_calls"].item() == 180
    for name in (
        "target_y",
        "committed",
        "path_waiting",
        "maneuver_phase",
        "autonomous_intent_valid",
    ):
        assert trace[name].shape == (1, 180, 6)
    assert not trace["autonomous_intent_valid"][:, :149].any()
    assert trace["autonomous_intent_valid"][:, 149:].all()


def test_invalid_visibility_and_insufficient_random_arrays_fail_before_running():
    arrays, plan, u = fixture(180)
    short = WorldExogenousState.sample(1, seed=71, response_steps=149)
    with pytest.raises(ValueError, match="Random arrays"):
        logged_traffic_rollout(arrays, plan, short)
    arrays["agent_valid"][0, -1, 1] = False
    with pytest.raises(ValueError, match="continuous execution visibility"):
        logged_traffic_rollout(arrays, plan, u)


def test_replay_verification_rejects_missing_recorded_state_field():
    a = np.zeros((3, 7, 6), np.float32)
    result = compare_trace({"actions": a}, {"actions": a, "states": a})
    assert not result["bitwise_equal_on_recorded_fields"]
    assert result["mismatched_fields"] == ["states:missing"]
