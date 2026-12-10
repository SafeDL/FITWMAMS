"""Plan applicability, interaction bridge, relations, and opportunity tests."""


from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from highway_env.utils import are_polygons_intersecting

from hierarchical_world_model.src.error_trajectories import ErrorTrajectoryBank
from hierarchical_world_model.src.evaluation.opportunities import (
    corridor_clearance,
    critical_lane_neighbors,
    integrate_prescribed_ego,
    scripted_controls,
    swept_body_clearance,
)
from hierarchical_world_model.src.influence_graph import (
    build_dynamic_interaction_relations,
)
from hierarchical_world_model.src.motion import motion_forecast
from hierarchical_world_model.src.plan_applicability import conflict_scores
from hierarchical_world_model.src.scene_geometry import (
    paired_rectangle_separation,
    rectangle_separation,
)
from hierarchical_world_model.src.stochastic_drivers.driver_policy import (
    anticipated_entry_features,
    physical_leader_observation,
)
from hierarchical_world_model.src.takeover import TakeoverConfig, TakeoverController
from hierarchical_world_model.tests.traffic_context import (
    THETA,
    change_context,
    context,
)

# --- test_plan_applicability ---

def scores(c, owned=None, horizon=2):
    if owned is None:
        owned = torch.zeros(1, 6, dtype=torch.bool)
    return conflict_scores(
        c, owned, ErrorTrajectoryBank.nominal(int(horizon / 0.04)), horizon_s=horizon
    )


def closing_scene():
    c = context()
    states = c.current.clone()
    states[:, 0, 0] = 14
    states[:, 0, 2] = 12
    valid = c.current_valid.clone()
    valid[:, 2:] = False
    return replace(change_context(c, states), current_valid=valid)


def test_oriented_sat_agrees_with_independent_highway_polygon_collision():
    torch.manual_seed(3)
    position = torch.randn(100, 1, 2, 2) * 3
    angle = torch.rand(100, 1, 2) * 6
    dimensions = torch.rand(100, 2, 2) * 4 + 1
    gap = rectangle_separation(position, angle, dimensions, torch.zeros_like(position))
    for k in range(100):
        polygons = []
        for j in range(2):
            a = angle[k, 0, j].item()
            rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
            polygons.append(
                (corners * dimensions[k, j].numpy() / 2) @ rotation.T
                + position[k, 0, j].numpy()
            )
        expected = are_polygons_intersecting(*polygons, np.zeros(2), np.zeros(2))[0]
        assert (gap[k, 0, 0, 1] <= 0).item() == expected


def test_equal_speed_close_follower_does_not_trigger_on_distance():
    c = closing_scene()
    states = c.current.clone()
    states[:, 0, 2] = 20
    assert scores(change_context(c, states))[0].max() == 0


def test_future_conflict_triggers_before_physical_contact_and_only_once():
    c = closing_scene()
    policy = TakeoverController(THETA)
    first = policy(c)
    assert first.takeover_started[0, 0]
    assert first.takeover_conflict_time_s[0, 0] > 0
    assert c.current[0, 0, 0] - c.current[0, 1, 0] > 4.8
    for frame in range(1, 5):
        out = policy(replace(c, response_index=frame))
        assert out.takeover_owned[0, 0]
        assert not out.takeover_started.any()


def test_existing_plan_braking_is_used_instead_of_constant_npc_speed():
    c = closing_scene()
    path = c.planned_path_xy.clone()
    time = torch.arange(1, 51) * 0.04
    path[:, :, 0, 0] = 20 * time - 2 * time.square()
    assert scores(replace(c, planned_path_xy=path))[0].max() == 0


def test_only_rear_vehicle_is_handed_over_for_longitudinal_conflict():
    c = closing_scene()
    states = c.current.clone()
    states[:, 0, 0] = -10
    states[:, 0, 2] = 30
    assert not TakeoverController(THETA)(
        change_context(c, states)
    ).takeover_started.any()


def test_lane_change_plan_is_checked_against_target_lane_rear_actor():
    c = context()
    states = c.current.clone()
    states[:, 0, 0] = -5
    states[:, 0, 1] = 3.6
    states[:, 0, 2] = 24
    valid = c.current_valid.clone()
    valid[:, 2:] = False
    path = c.planned_path_xy.clone()
    path[:, :, 0, 1] = torch.linspace(0, 3.6, 50)
    c = replace(change_context(c, states), current_valid=valid, planned_path_xy=path)
    assert scores(c)[0][0, 0] > 0


def test_within_lane_correction_does_not_admit_leader_of_a_closing_ads():
    c = closing_scene()
    states = c.current.clone()
    states[:, 0, 0] = -10
    states[:, 0, 2] = 30
    path = c.planned_path_xy.clone()
    path[:, :, 0, 1] = torch.linspace(0, 0.6, path.shape[1])
    c = replace(change_context(c, states), planned_path_xy=path)
    assert scores(c)[0].max() == 0
    assert not TakeoverController(THETA)(c).takeover_started.any()


def test_ownership_flag_does_not_flood_unaffected_followers():
    c = context()
    owned = torch.tensor([[True, False, False, False, False, False]])
    assert scores(c, owned)[0].max() == 0


def test_lane_changer_is_not_rejected_because_other_actor_changes_corridor():
    c = context()
    states = c.current.clone()
    states[:, 0, 0] = -5
    states[:, 0, 3] = 1.8
    states[:, 0, 2] = 24
    valid = c.current_valid.clone()
    valid[:, 2:] = False
    path = c.planned_path_xy.clone()
    path[:, :, 0, 1] = torch.arange(1, 51) * 0.04 * 1.8
    c = replace(change_context(c, states), current_valid=valid, planned_path_xy=path)
    assert scores(c)[0][0, 0] > 0


def test_ca_forecast_stops_without_reversing_and_cold_start_ignores_ax_label():
    current = torch.tensor([[[0.0, 0.0, 2.0, 0.0, -100.0, 0.0]]])
    times = torch.tensor([0.5, 1.0, 2.0])
    cold, _ = motion_forecast(current, None, None, times)
    torch.testing.assert_close(cold[0, :, 0, 0], 2 * times)
    previous = current.clone()
    previous[..., 2] += 0.16
    braking, _ = motion_forecast(
        current, previous, torch.ones(1, 1, dtype=torch.bool), times
    )
    torch.testing.assert_close(braking[0, :, 0, 0], torch.full((3,), 0.5))


def test_expiration_is_separate_from_interaction_and_snapshot_restores_reason():
    c = context()
    policy = TakeoverController(THETA)
    out = policy(replace(c, response_index=50))
    assert out.takeover_reason.eq(3).all()
    snapshot = policy.snapshot_runtime()
    policy.restore_runtime({})
    policy.restore_runtime(snapshot)
    assert policy.admission_reason.eq(3).all()


def test_missing_and_expired_predictions_are_not_filled_with_fake_positions():
    c = closing_scene()
    valid = torch.zeros_like(c.current_valid)
    assert scores(replace(c, current_valid=valid))[0].max() == 0
    assert scores(replace(c, response_index=50))[0].max() == 0


def test_query_horizon_is_truncated_at_plan_end():
    c = closing_scene()
    assert scores(replace(c, planned_path_xy=c.planned_path_xy[:, :2]))[0].max() == 0


def test_native_plan_gate_does_not_observe_unexecuted_ads_control(monkeypatch):
    from hierarchical_world_model.tests.test_takeover import make_tracking_world

    one = make_tracking_world(monkeypatch, TakeoverController(THETA))
    two = make_tracking_world(monkeypatch, TakeoverController(THETA))
    left = one.advance_response(torch.tensor([[-8.0, 0.1]]))
    right = two.advance_response(torch.tensor([[4.0, -0.1]]))
    for key in ("takeover_score", "takeover_started", "response_background_actions"):
        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)


def test_external_npc_stimulus_is_applied_after_the_gate(monkeypatch):
    from hierarchical_world_model.tests.test_takeover import make_tracking_world

    one = make_tracking_world(monkeypatch, TakeoverController(THETA))
    two = make_tracking_world(monkeypatch, TakeoverController(THETA))
    delta = torch.zeros(1, 1, 6, 2)
    delta[:, :, 4, 0] = -2
    left = one.advance_response(torch.zeros(1, 2), background_action_delta=delta)
    right = two.advance_response(torch.zeros(1, 2))
    for key in ("takeover_score", "takeover_started"):
        torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    assert left["agent_states"][0, 5, 2] < right["agent_states"][0, 5, 2]


def test_ownership_alone_cannot_expand_uncertainty_and_activate_a_follower():
    c = closing_scene()
    states = c.current.clone()
    states[:, 2, 0] = -6
    path = c.planned_path_xy.clone()
    path[:, :, 1, 0] = -6 + torch.arange(1, 51) * 0.8
    c = replace(change_context(c, states), planned_path_xy=path)
    policy = TakeoverController(THETA)
    policy.error_bank.samples[:6, :, :, :, 0] = -3
    assert policy(c).takeover_started[0, 0]
    # The proposed NPC action was externally cancelled. Only tracking motion
    # was actually executed; its follower must not react to the label change.
    states = states.clone()
    states[..., 0] += 0.8
    states[:, 0, 0] = 1000
    states[:, 0, 2] = 20
    valid = c.current_valid.clone()
    valid[:, 2] = True
    next_context = replace(
        change_context(c, states),
        response_index=1,
        current_valid=valid,
        previous_background_actions=torch.zeros(1, 6, 2),
        planned_current_xy=path[:, 0],
    )
    result = policy(next_context)
    assert not result.takeover_motion_changed[0, 0]
    assert not result.takeover_started[0, 1]
    unguarded, _, _ = conflict_scores(
        next_context, policy.owned, policy.error_bank, horizon_s=1.5
    )
    assert unguarded[0, 1] > 0


def test_snapshot_before_first_controller_call_restores_empty_execution_latch():
    policy = TakeoverController(THETA)
    snapshot = policy.snapshot_runtime()
    policy(closing_scene())
    policy.restore_runtime(snapshot)
    assert policy.owned is None
    assert policy.response_executed is None


def test_public_generated_rollout_can_continue_after_plan_expiration():
    from types import SimpleNamespace

    from hierarchical_world_model.src.execution import _rollout_sample
    from hierarchical_world_model.src.highway import HighwayEnvClosedLoopWorld
    from hierarchical_world_model.src.randomness import WorldExogenousState

    c = context()
    sample = SimpleNamespace(
        initial_states=c.current.numpy(),
        initial_valid=c.current_valid.numpy(),
        soft_plan=c.planned_path_xy[:, :3].numpy(),
        vehicle_dimensions=c.vehicle_dimensions.numpy(),
        exogenous_state=WorldExogenousState.sample(1, seed=7, response_steps=12),
    )

    class Sampler:
        def create_world(self, sample, **kwargs):
            world = HighwayEnvClosedLoopWorld(controller=TakeoverController(THETA))
            world.reset(
                c.current,
                c.current_valid,
                c.planned_path_xy[:, :3],
                c.map_polylines,
                c.map_polyline_valid,
                exogenous_state=sample.exogenous_state,
                vehicle_dimensions=c.vehicle_dimensions,
            )
            return world

    result = _rollout_sample(
        Sampler(),
        sample,
        lambda observation: torch.zeros(1, 2),
        reaction_controller="auto",
        steps=8,
    )
    assert result.states.shape[1] == 9
    reasons = result.takeover_diagnostics["takeover_reason"]
    assert (reasons[:, 3] == 3).all()
    assert (result.takeover_diagnostics["takeover_started"].sum(1) <= 1).all()


def test_pair_sat_matches_full_sat_with_rotated_actual_bodies():
    torch.manual_seed(12)
    p = torch.randn(200, 1, 2, 2) * 4
    a = torch.randn(200, 1, 2)
    d = torch.rand(200, 2, 2) * 5 + 1
    actual = paired_rectangle_separation(
        p[:, :, 0], a[:, :, 0], d[:, None, 0], p[:, :, 1], a[:, :, 1], d[:, None, 1]
    )
    expected = rectangle_separation(p, a, d, torch.zeros_like(p))[:, :, 0, 1]
    torch.testing.assert_close(actual, expected)


def test_uncertainty_envelope_contact_needs_empirical_support():
    c = closing_scene()
    states = c.current.clone()
    states[:, 0, 0] = 12
    states[:, 0, 2] = 20
    c = change_context(c, states)
    bank = ErrorTrajectoryBank.nominal()
    bank.samples[4, 1, :1, :, 0] = -10
    q, _, _ = conflict_scores(c, torch.zeros(1, 6, dtype=torch.bool), bank)
    assert q[0, 0] == 1 / 16
    policy = TakeoverController(THETA)
    policy.takeover_config = replace(policy.takeover_config, support_threshold=0.5)
    policy.error_bank = bank
    assert not policy(c).takeover_started.any()
    bank.samples[4, 1, :, :, 0] = -10
    assert policy(c).takeover_started[0, 0]


def test_known_tracking_offset_is_anchored_at_actual_position():
    c = closing_scene()
    states = c.current.clone()
    states[:, 1, 0] = 8
    c = change_context(c, states)
    q, _, _ = conflict_scores(
        c, torch.zeros(1, 6, dtype=torch.bool), ErrorTrajectoryBank.nominal()
    )
    assert q[0, 0] == 1


def test_side_by_side_future_entry_is_not_current_zero_gap_following():
    states = torch.tensor(
        [
            [
                [0.0, 0.0, 30.0, 0.0, 0.0, 0.0],
                [3.2, 4.0, 27.0, -2.0, 0.0, 0.0],
                [100.0, 0.0, 30.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    valid = torch.ones(1, 3, dtype=torch.bool)
    sizes = torch.tensor([4.8, 1.8]).expand(1, 3, 2)
    gap, _, _, leader = physical_leader_observation(states, valid, sizes)
    assert leader[0, 0] == 2
    assert gap[0, 0] > 90
    feature = anticipated_entry_features(states, valid, sizes)
    assert feature[0, 0, 0] == 1
    time = feature[0, 0, 1]
    torch.testing.assert_close(feature[0, 0, 2], 3.2 - 3 * time)
    assert feature[0, 0, 3] == 3


def test_actual_history_acceleration_and_cold_start_have_distinct_entry_geometry():
    states = torch.tensor(
        [[[0.0, 0.0, 30.0, 0.0, 0.0, 0.0], [3.2, 4.0, 27.0, -2.0, -8.0, 0.0]]]
    )
    valid = torch.ones(1, 2, dtype=torch.bool)
    sizes = torch.tensor([4.8, 1.8]).expand(1, 2, 2)
    prior = states.clone()
    prior[:, 1, 2] += 0.32
    cold = anticipated_entry_features(states, valid, sizes)
    history = anticipated_entry_features(states, valid, sizes, prior, valid)
    assert history[0, 0, 2] < cold[0, 0, 2]
    assert history[0, 0, 3] > cold[0, 0, 3]


def test_no_candidate_is_zero_and_invalid_actor_cannot_create_an_entry():
    c = context()
    assert (
        anticipated_entry_features(c.current, c.current_valid, c.vehicle_dimensions)
        .eq(0)
        .all()
    )
    states = c.current.clone()
    states[:, 0, 1], states[:, 0, 3] = 4.0, -2.0
    valid = c.current_valid.clone()
    valid[:, 0] = False
    assert (
        anticipated_entry_features(states, valid, c.vehicle_dimensions)[:, 1:]
        .eq(0)
        .all()
    )


def test_driver_state_advances_before_admission_and_is_independent_of_ownership():
    from hierarchical_world_model.tests.test_stochastic_drivers import correction

    class AdmitAll(TakeoverController):
        def _admission(self, c):
            _, q, t, j = super()._admission(c)
            return c.current_valid[:, 1:] & ~self.owned, q, t, j

    c = context()
    passive = TakeoverController(THETA, driver_correction=correction())
    active = AdmitAll(THETA, driver_correction=correction())
    for frame in range(7):
        actual = replace(
            c,
            response_index=frame,
            policy_standard_normal=torch.full((1, 6, 2), frame / 10),
        )
        unchanged = passive(actual)
        active(actual)
        assert not unchanged.takeover_owned.any()
        torch.testing.assert_close(unchanged.actions, actual.base_actions)
        torch.testing.assert_close(
            passive._driver_residual_state,
            active._driver_residual_state,
            atol=0,
            rtol=0,
        )


def test_empirical_quadrature_consumes_no_driver_randomness():
    c = closing_scene()
    bank = ErrorTrajectoryBank.nominal()
    before = torch.random.get_rng_state().clone()
    first = conflict_scores(c, torch.zeros(1, 6, dtype=torch.bool), bank)
    second = conflict_scores(c, torch.zeros(1, 6, dtype=torch.bool), bank)
    assert torch.equal(before, torch.random.get_rng_state())
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_generated_auto_controller_and_ads_factory_share_current_parameters():
    from hierarchical_world_model.src.composition import load_selected_components
    from hierarchical_world_model.src.shared_evaluation import load_shared_components

    selection, population = load_selected_components()
    shared_population, fit = load_shared_components()
    assert selection["mobil"] == fit["mobil"]
    for name in ("log_mean", "log_cov"):
        np.testing.assert_array_equal(population[name], shared_population[name])


# --- test_interaction_bridge ---

def with_history(c, previous):
    return replace(
        c,
        history=torch.stack((previous, c.current), 1),
        history_valid=c.current_valid[:, None].expand(-1, 2, -1),
    )


def test_rotated_disjoint_parallel_body_is_not_an_idm_leader():
    states = torch.tensor(
        [[[0.0, 0.0, 30.0, 0.9, 0.0, 0.0], [4.7, -1.9, 30.0, 0.9, 0.0, 0.0]]]
    )
    valid = torch.ones(1, 2, dtype=torch.bool)
    sizes = torch.tensor([4.8, 1.8]).expand(1, 2, 2)
    gap, _, _, leader = physical_leader_observation(states, valid, sizes)
    assert leader[0, 0] == -1 and gap[0, 0] == 1e6
    features = anticipated_entry_features(states, valid, sizes)
    assert features[0, 0, 0] == 1 and features[0, 0, 1] == 0
    assert features[0, 1, 2] < 0  # Signed rearward position is retained.


def test_observed_lateral_acceleration_anticipates_entry_without_waiting():
    c = context()
    states = c.current.clone()
    states[:, 0, 1], states[:, 0, 3] = 3.0, -0.1
    past = states.clone()
    past[:, 0, 3] = -0.02
    c = with_history(replace(c, current=states), past)
    cold = anticipated_entry_features(states, c.current_valid, c.vehicle_dimensions)
    trend = anticipated_entry_features(
        states,
        c.current_valid,
        c.vehicle_dimensions,
        history=c.history,
        history_valid=c.history_valid,
    )
    assert cold[0, 1, 0] == 0
    assert trend[0, 1, 0] == 1 and trend[0, 1, 1] > 0
    times = torch.tensor([0.4, 0.8, 1.2])
    prediction, _ = motion_forecast(
        states, None, None, times, history=c.history, history_valid=c.history_valid
    )
    torch.testing.assert_close(
        prediction[:, 2, :, 1] - prediction[:, 1, :, 1],
        prediction[:, 1, :, 1] - prediction[:, 0, :, 1],
    )


def acceleration_scene(plan_acceleration=0.0):
    c = context()
    states = c.current.clone()
    states[:, 0, 2] += 0.04
    past = states.clone()
    past[..., 0] -= past[..., 2] * 0.04
    past[:, 0, 2] -= 0.04
    times = torch.arange(1, 51) * 0.04
    plan = c.planned_path_xy.clone()
    plan[:, :, 0, 0] += 0.5 * plan_acceleration * times.square()
    return with_history(replace(c, current=states, planned_path_xy=plan), past)


def test_leader_acceleration_requires_remaining_plan_mismatch():
    cfg = TakeoverConfig(following_scale_s=0.01, interaction_threshold=1.0)
    policy = TakeoverController(THETA, takeover_config=cfg)
    result = policy(acceleration_scene())
    assert result.takeover_reason[0, 0] == 4
    assert result.takeover_influencer[0, 0] == 0
    assert result.takeover_score[0, 0] == 0  # No collision is needed.
    assert not TakeoverController(THETA, takeover_config=cfg)(
        acceleration_scene(1.0)
    ).takeover_started[0, 0]
    for _ in range(3):
        assert not policy(acceleration_scene()).takeover_started[0, 0]


@pytest.mark.parametrize("gap,speed", [(100.0, 20.04), (15.0, 30.0)])
def test_distant_or_fast_departing_front_vehicle_is_not_a_following_constraint(
    gap, speed
):
    c = acceleration_scene()
    states = c.current.clone()
    states[:, 0, 0], states[:, 0, 2] = gap + 4.8, speed
    previous = states.clone()
    previous[..., 0] -= states[..., 2] * 0.04
    previous[:, 0, 2] -= 0.04
    c = with_history(replace(c, current=states), previous)
    cfg = TakeoverConfig(following_scale_s=0.001, interaction_threshold=1.0)
    result = TakeoverController(THETA, takeover_config=cfg)(c)
    assert not result.takeover_started[0, 0]
    assert result.takeover_following_score_s[0, 0] == 0


def release_scene(plan_acceleration=0.0):
    c = context()
    states = c.current.clone()
    states[:, 0, 1], states[:, 0, 3] = 1.84, 0.2
    past = states.clone()
    past[..., 0] -= 0.8
    past[:, 0, 1] = 1.79
    times = torch.arange(1, 51) * 0.04
    plan = c.planned_path_xy.clone()
    plan[:, :, 0, 0] += 0.5 * plan_acceleration * times.square()
    return with_history(replace(c, current=states, planned_path_xy=plan), past)


def test_actual_corridor_release_has_a_former_leader_and_suppresses_planned_response():
    cfg = TakeoverConfig(release_scale_per_s=0.5, interaction_threshold=1.0)
    result = TakeoverController(THETA, takeover_config=cfg)(release_scene())
    assert result.takeover_reason[0, 0] == 5
    assert result.takeover_influencer[0, 0] == 0
    assert result.takeover_interaction_time_s[0, 0] == 0
    assert not TakeoverController(THETA, takeover_config=cfg)(
        release_scene(1.0)
    ).takeover_started[0, 0]
    c = release_scene()
    past = c.history.clone()
    past[:, 0, 0, 1] = 3.6  # This was an unrelated adjacent vehicle.
    assert not TakeoverController(THETA, takeover_config=cfg)(
        replace(c, history=past)
    ).takeover_started[0, 0]


def test_slow_mid_maneuver_uses_current_segment_not_final_lane_and_restores():
    c = context()
    states = c.current.clone()
    states[:, 1, 1], states[:, 1, 3] = 1.6, 0.1
    plan = c.planned_path_xy.clone()
    plan[:, :25, 0, 1] = torch.linspace(1.62, 3.6, 25)
    plan[:, 25:, 0, 1] = torch.linspace(3.6, 0.0, 25)
    c = replace(
        c,
        current=states,
        history=states[:, None],
        planned_current_xy=states[:, 1:, :2],
        planned_path_xy=plan,
    )
    policy = TakeoverController(THETA)
    policy(c)
    assert policy.plan_target_y[0, 0] == pytest.approx(3.6)
    policy._adopt_current_maneuver(
        c, torch.tensor([[True, False, False, False, False, False]]), torch.zeros(1, 6)
    )
    assert policy._autonomous_lane_target_y[0, 0] == pytest.approx(3.6)
    restored = TakeoverController(THETA)
    restored.restore_runtime(policy.snapshot_runtime())
    torch.testing.assert_close(restored.plan_progress, policy.plan_progress)
    torch.testing.assert_close(restored.plan_target_y, policy.plan_target_y)
    torch.testing.assert_close(restored.previous_actual, policy.previous_actual)


def test_missing_history_prefix_cannot_invent_a_lane_change():
    c = context()
    states = c.current.clone()
    states[:, 1, 1] = 3.6
    plan = c.planned_path_xy.clone()
    plan[:, :, 0, 1] = 3.6
    history = torch.stack((torch.zeros_like(states), states), 1)
    valid = torch.stack((torch.zeros_like(c.current_valid), c.current_valid), 1)
    c = replace(
        c,
        current=states,
        history=history,
        history_valid=valid,
        planned_path_xy=plan,
        planned_current_xy=states[:, 1:, :2],
    )
    policy = TakeoverController(THETA)
    policy(c)
    assert policy.plan_source_y[0, 0] == pytest.approx(3.6)
    assert not policy.plan_started[0, 0]


def test_lateral_error_samples_are_reflected_with_observed_motion():
    from hierarchical_world_model.src.error_trajectories import ErrorTrajectoryBank
    from hierarchical_world_model.src.plan_applicability import forecast_bundle

    c = context()
    states = c.current.clone()
    states[:, 0, 1], states[:, 0, 3] = 2.0, 0.4
    c = replace(c, current=states, history=states[:, None])
    mirrored = states.clone()
    mirrored[..., 1] *= -1
    mirrored[..., 3] *= -1
    plan = c.planned_path_xy.clone()
    plan[..., 1] *= -1
    origin = c.planned_current_xy.clone()
    origin[..., 1] *= -1
    other = replace(
        c,
        current=mirrored,
        history=mirrored[:, None],
        planned_path_xy=plan,
        planned_current_xy=origin,
    )
    bank = ErrorTrajectoryBank.nominal()
    bank.samples[5, ..., 1] = 0.2
    bank.samples[5, ..., 2] = 0.01
    owned = torch.zeros(1, 6, dtype=torch.bool)
    a, b = forecast_bundle(c, owned, bank), forecast_bundle(other, owned, bank)
    torch.testing.assert_close(a[0][..., 1], -b[0][..., 1])
    torch.testing.assert_close(a[2][:, 0, ..., 1:], -b[2][:, 0, ..., 1:])


def test_natural_thresholds_keep_conflict_and_noncollision_budgets_separate(
    tmp_path, monkeypatch
):
    import numpy as np
    import yaml

    from hierarchical_world_model.highD import calibrate_bridge as calibration

    monkeypatch.setattr(calibration, "ROOT", tmp_path)
    monkeypatch.setattr(calibration, "OUTPUT", tmp_path)
    directory = tmp_path / "hierarchical_world_model"
    directory.mkdir()
    (directory / "config.yaml").write_text(yaml.safe_dump({"takeover": {}}))
    train = {
        "rows": np.arange(20),
        "valid": np.ones((20, 1), bool),
        "interaction": np.ones((20, 1, 2), np.float32),
    }
    val = {
        "rows": np.arange(1000),
        "conflict": np.zeros((1000, 1), np.float32),
        "interaction": np.zeros((1000, 1, 2), np.float32),
    }
    val["conflict"][:4] = 1
    val["interaction"][:, 0, 0] = np.arange(1000)
    result = calibration.select(train, val)
    assert result["conflict_scenes"] == 4
    assert result["noncollision_scenes"] == 10
    assert result["combined_scenes"] == 14
    assert result["noncollision_scene_rate"] == 0.01


# --- test_interaction_relations ---

def _map(centers: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    maps = torch.zeros(1, len(centers), 4, 6)
    maps[..., 0] = torch.linspace(-50.0, 50.0, 4)
    maps[0, :, :, 1] = torch.tensor(centers)[:, None]
    maps[..., 2] = 1.0
    maps[..., 4] = 3.6
    return maps, torch.ones(1, len(centers), 4, dtype=torch.bool)


def test_dynamic_relations_update_after_lane_change_not_slot_role() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[:, :4] = True
    states[0, 0, :3] = torch.tensor((20.0, 0.0, 20.0))
    states[0, 1, :3] = torch.tensor((0.0, 0.0, 22.0))
    states[0, 2, :3] = torch.tensor((15.0, 3.6, 18.0))
    states[0, 3, :3] = torch.tensor((-5.0, 3.6, 23.0))
    maps, map_valid = _map((0.0, 3.6))
    before = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    assert before.leader_index[0, 1].item() == 0
    moved = states.clone()
    moved[0, 1, 1] = 3.6
    after = build_dynamic_interaction_relations(moved, valid, maps, map_valid)
    assert after.leader_index[0, 1].item() == 2


def test_dynamic_relations_are_lateral_mirror_symmetric() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[:, :4] = True
    states[0, 0, :4] = torch.tensor((15.0, 0.0, 20.0, 0.7))
    states[0, 1, :4] = torch.tensor((0.0, 3.6, 22.0, -0.4))
    states[0, 2, :4] = torch.tensor((10.0, 3.6, 18.0, 0.0))
    states[0, 3, :4] = torch.tensor((-8.0, 0.0, 21.0, 0.0))
    maps, map_valid = _map((-3.6, 0.0, 3.6))
    original = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    mirrored_states = states.clone()
    mirrored_states[..., 1] *= -1
    mirrored_states[..., 3] *= -1
    mirrored_maps = maps.clone()
    mirrored_maps[..., 1] *= -1
    mirrored = build_dynamic_interaction_relations(
        mirrored_states, valid, mirrored_maps, map_valid
    )
    torch.testing.assert_close(original.leader_index, mirrored.leader_index)
    torch.testing.assert_close(original.leader_gap_m, mirrored.leader_gap_m)
    torch.testing.assert_close(
        original.adjacent_front_index[..., 0], mirrored.adjacent_front_index[..., 1]
    )
    torch.testing.assert_close(
        original.adjacent_front_index[..., 1], mirrored.adjacent_front_index[..., 0]
    )


def test_dynamic_relations_use_mapped_lane_width() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[0, :2] = True
    states[0, 0, :3] = torch.tensor((0.0, 0.0, 20.0))
    states[0, 1, :3] = torch.tensor((10.0, 2.0, 18.0))
    maps = torch.zeros(1, 1, 4, 6)
    maps[..., 0] = torch.linspace(-50.0, 50.0, 4)
    maps[..., 2] = 1.0
    map_valid = torch.ones(1, 1, 4, dtype=torch.bool)
    maps[..., 4] = 4.4
    wide = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    maps[..., 4] = 2.0
    narrow = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    assert wide.leader_index[0, 0].item() == 1
    assert narrow.leader_index[0, 0].item() == -1


def test_dynamic_relations_respect_divided_highway_adjacency() -> None:
    centers = (-8.43, -4.325, -0.22, 9.675, 13.735, 17.8)
    widths = (4.32, 3.89, 4.32, 4.23, 3.89, 4.24)
    maps = torch.zeros(1, len(centers), 4, 6)
    maps[..., 0] = torch.linspace(-50.0, 50.0, 4)
    maps[0, :, :, 1] = torch.tensor(centers)[:, None]
    maps[0, :, :, 4] = torch.tensor(widths)[:, None]
    map_valid = torch.ones(1, len(centers), 4, dtype=torch.bool)

    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[0, :2] = True
    states[0, 0, :3] = torch.tensor((0.0, -0.22, 25.0))
    states[0, 1, :3] = torch.tensor((10.0, 9.675, 25.0))
    relations = build_dynamic_interaction_relations(states, valid, maps, map_valid)

    assert relations.adjacent_lane_index[0, 0].tolist() == [1, -1]
    assert relations.adjacent_lane_index[0, 1].tolist() == [-1, 4]


# --- test_traffic_opportunity ---

def test_prescribed_ego_geometry_can_add_a_different_nearest_neighbor():
    source = np.zeros((2, 4, 6), np.float32)
    source[:, :, 0] = [0, -20, 10, 40]
    source[:, :, 1] = [0, 0, 3.6, 3.6]
    valid = np.ones((2, 4), bool)
    ids = np.array([100, 101, 102, 103])
    old = critical_lane_neighbors(source, valid, ids, [0, 3.6], (0, 1))
    prescribed = source.copy()
    prescribed[:, 0, :2] = [20, 3.6]
    new = critical_lane_neighbors(prescribed, valid, ids, [0, 3.6], (0, 1))
    assert 103 not in old
    assert 103 in new


def test_nominal_integration_is_acceleration_aware_and_physically_limited():
    s = np.array([0.0, 0.0, 20.0, 0.0, 0.0, 0.0], np.float32)
    u = np.tile([100.0, 0.0], (25, 1)).astype(np.float32)
    result = integrate_prescribed_ego(s, u, np.array([4.8, 1.8]))
    np.testing.assert_allclose(result[-1, :4], [22.0, 0.0, 24.0, 0.0], atol=1e-5)


def test_script_prefix_is_identical_and_release_is_a_real_lateral_motion():
    log = np.zeros((150, 6), np.float32)
    log[:, 0] = np.arange(150) * 0.8
    log[:, 2] = 20
    natural = scripted_controls(log, "null")
    changed = scripted_controls(log, "corridor_release", source_y=0.0, target_y=3.6)
    np.testing.assert_array_equal(changed[:25], natural[:25])
    actual = integrate_prescribed_ego(log[0], changed, np.array([4.8, 1.8]))
    assert 3.4 < actual[-1, 1] < 3.8
    follower = log.copy()
    follower[:, 0] -= 30
    clear, _ = corridor_clearance(
        follower, actual, np.array([4.8, 1.8]), np.array([4.8, 1.8])
    )
    assert clear[25] < 0 and clear[-1] > 0


def test_swept_check_catches_between_endpoint_collision():
    ego = np.array([[0, 0, 20, 0, 0, 0], [0, 0, 20, 0, 0, 0]], float)
    other = np.array([[[-10, 0, 20, 0, 0, 0]], [[10, 0, 20, 0, 0, 0]]], float)
    gap, _ = swept_body_clearance(
        ego, other, np.ones((2, 1), bool), np.array([4.0, 2.0]), np.array([[4.0, 2.0]])
    )
    assert gap < 0


def test_equal_velocity_gap_and_validity_do_not_get_zero_padding_actors():
    ego = np.array([[0, 0, 20, 0, 0, 0], [0.8, 0, 20, 0, 0, 0]], float)
    other = np.array(
        [
            [[20, 0, 20, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            [[20.8, 0, 20, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        ],
        float,
    )
    valid = np.array([[True, False], [True, False]])
    gap, _ = swept_body_clearance(
        ego, other, valid, np.array([4.0, 2.0]), np.array([[4.0, 2.0], [4.0, 2.0]])
    )
    assert abs(gap - 16.0) < 1e-10
