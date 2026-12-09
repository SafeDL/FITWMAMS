"""Information boundaries and real-state admission for the opt-in repair."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from hierarchical_world_model.src.maneuver_initialization import (
    ObservedManeuverAutonomous,
    ObservedManeuverTakeover,
    observed_maneuver,
)
from hierarchical_world_model.src.npc_experiments.frozen_road import RoadPolicy
from hierarchical_world_model.src.shared_evaluation import load_shared_components
from hierarchical_world_model.tests.test_frozen_traffic_evaluation import road_inputs
from hierarchical_world_model.tests.traffic_context import THETA, context


def moving_context(y=1.0, vy=0.6):
    c = context()
    history = c.current[:, None].expand(-1, 25, -1, -1).clone()
    history[..., 0] -= torch.arange(24, -1, -1)[None, :, None] * 0.8
    history[:, :, 1, 1] = y - torch.arange(24, -1, -1) * 0.04 * vy
    history[:, :, 1, 3] = vy
    return replace(
        c,
        current=history[:, -1].clone(),
        history=history,
        history_valid=c.current_valid[:, None].expand(-1, 25, -1).clone(),
    )


@pytest.mark.parametrize(
    "y,vy,source,target",
    [
        (1.0, 0.6, 0.0, 3.6),
        (2.6, 0.6, 0.0, 3.6),
        (-1.0, -0.6, 0.0, -3.6),
        (-2.6, -0.6, 0.0, -3.6),
    ],
)
def test_causal_phase_before_and_after_crossing(y, vy, source, target):
    phase = observed_maneuver(moving_context(y, vy))
    assert phase.started[0, 0]
    assert phase.source_y[0, 0] == pytest.approx(source)
    assert phase.target_y[0, 0] == pytest.approx(target)
    assert 0 < phase.progress[0, 0] < 1


def test_stationary_and_insufficient_or_discontinuous_history_do_not_start():
    c = moving_context()
    stable = moving_context(0.0, 0.0)
    assert not observed_maneuver(stable).started.any()
    c.history_valid[:, -4, 1] = False
    assert not observed_maneuver(c).started[0, 0]
    assert observed_maneuver(c).valid_history_frames[0, 0] == 3


def test_invalid_history_values_and_future_reference_cannot_change_proposal():
    c = moving_context()
    c.history_valid[:, :10] = False
    expected = observed_maneuver(c)
    history = c.history.clone()
    history[:, :10] = float("nan")
    changed = replace(
        c,
        history=history,
        planned_path_xy=c.planned_path_xy.flip(1) + 1000,
        planned_current_xy=c.planned_current_xy + 200,
    )
    actual = observed_maneuver(changed)
    for field in (
        "source_y",
        "target_y",
        "started",
        "progress",
        "valid_history_frames",
    ):
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field), rtol=0, atol=0
        )


def test_autonomous_actions_and_runtime_ignore_future_reference():
    torch.set_num_threads(1)
    c = moving_context()

    def policy():
        return ObservedManeuverAutonomous(THETA, maneuver_latent=torch.zeros(6, 4))

    a, b = policy(), policy()
    expected = a(c)
    actual = b(
        replace(
            c,
            planned_path_xy=c.planned_path_xy + 1000,
            planned_current_xy=c.planned_current_xy - 1000,
        )
    )
    torch.testing.assert_close(actual.actions, expected.actions, rtol=0, atol=0)
    assert a._autonomous_lane_target_y[0, 0] == pytest.approx(3.6)
    for name, value in a.snapshot_runtime().items():
        torch.testing.assert_close(value, b.snapshot_runtime()[name], rtol=0, atol=0)


def test_invalid_observations_cannot_change_autonomous_actions():
    torch.set_num_threads(1)
    c = moving_context()
    c.history_valid[:, :10] = False
    changed = c.history.clone()
    changed[:, :10] = float("nan")
    a = ObservedManeuverAutonomous(THETA)
    b = ObservedManeuverAutonomous(THETA)
    expected = a(c)
    actual = b(replace(c, history=changed))
    torch.testing.assert_close(actual.actions, expected.actions, rtol=0, atol=0)


def test_full_handover_fills_missing_intent_from_actual_history():
    class AdmitAtStart(ObservedManeuverTakeover):
        def _admission(self, context):
            valid = context.current_valid[:, 1:] & ~self.owned
            zero = context.current.new_zeros(valid.shape)
            return valid, zero, zero - 1, torch.full_like(valid, -1, dtype=torch.long)

    c = moving_context()
    # A level own reference has no future lane change. The actual history is
    # nevertheless already moving between centers at admission.
    plan = c.planned_path_xy.clone()
    plan[..., 1] = c.current[:, None, 1:, 1]
    policy = AdmitAtStart(THETA)
    result = policy(replace(c, planned_path_xy=plan))
    assert result.takeover_started[0, 0]
    assert policy._autonomous_lane_target_y[0, 0] == pytest.approx(3.6)
    assert policy._lane_path_origin[0, 0] == c.current[0, 1, 0]
    assert policy._lane_path_coefficients[0, 0, 0] == c.current[0, 1, 1]
    assert result.actions[0, 0, 0, 0].abs() <= 0.480001
    assert torch.isfinite(result.actions).all()


def test_birth_and_reordering_keep_physical_driver_and_maneuver_state():
    torch.set_num_threads(1)
    population, fit = load_shared_components()
    draws, states, history = road_inputs(3)
    states[1, 1:4:2] = [1.0, 0.6]
    history[:, 1, 1] = 1.0 - np.arange(24, -1, -1) * 0.04 * 0.6
    history[:, 1, 3] = 0.6
    centers, widths = np.array([0.0, 3.6], np.float32), np.array([3.6, 3.6], np.float32)
    sizes = np.tile(np.array([4.8, 1.8], np.float32), (3, 1))

    def policy():
        return RoadPolicy(
            population,
            fit["mobil"],
            draws,
            centers,
            widths,
            controller_type=ObservedManeuverAutonomous,
        )

    p = policy()
    p.act(
        np.array([0]),
        states[:1],
        history[:, :1],
        np.ones((25, 1), bool),
        sizes[:1],
        np.zeros((1, 2), np.float32),
        0,
    )
    order = np.array([2, 0, 1])
    got = p.act(
        order,
        states[order],
        history[:, order],
        np.ones((25, 3), bool),
        sizes[order],
        np.zeros((3, 2), np.float32),
        1,
    )
    q = policy()
    expected = q.act(
        order,
        states[order],
        history[:, order],
        np.ones((25, 3), bool),
        sizes[order],
        np.zeros((3, 2), np.float32),
        1,
    )
    np.testing.assert_allclose(got[[0, 2]], expected[[0, 2]], rtol=0, atol=1e-6)
    assert p.controller._autonomous_lane_target_y[0, 2] == pytest.approx(3.6)
    r = policy()
    reordered = r.act(
        np.arange(3),
        states,
        history,
        np.ones((25, 3), bool),
        sizes,
        np.zeros((3, 2), np.float32),
        1,
    )
    np.testing.assert_allclose(reordered[order], expected, rtol=0, atol=1e-6)
