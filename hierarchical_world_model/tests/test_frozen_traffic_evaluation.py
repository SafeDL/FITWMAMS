"""Physical identities, birth initialization and censored response measurement."""

import numpy as np
import pytest
import torch

from hierarchical_world_model.src.config import WorldModelConfig
from hierarchical_world_model.src.influence_graph import (
    build_dynamic_interaction_relations,
)
from hierarchical_world_model.src.npc_experiments.frozen_road import (
    RoadPolicy,
    road_draws,
)
from hierarchical_world_model.src.reaction_controller import ReactionControllerContext
from hierarchical_world_model.src.shared_evaluation import load_shared_components
from hierarchical_world_model.src.stochastic_drivers.idm_population import sample_theta
from hierarchical_world_model.src.stochastic_drivers.online import (
    calibrated_mobil_parameters,
)
from hierarchical_world_model.src.takeover import AlwaysAutonomous
from hierarchical_world_model.src.evaluation.traffic import (
    contact_frame,
    intervention_record,
    measure,
)
from hierarchical_world_model.tests.test_logged_traffic_evaluation import fixture


def road_inputs(count):
    cohort = {
        "valid": np.ones((40, count), bool),
        "vehicle_ids": np.arange(20, 20 + count),
        "recording_id": np.array(4),
        "direction": np.array(1),
    }
    draws = road_draws(cohort, 0)
    draws["policy"][..., 0] = 0
    states = np.zeros((count, 6), np.float32)
    states[:, 0] = np.arange(count) * 200
    states[:, 1] = np.arange(count) % 2 * 3.6
    states[:, 2] = 20
    history = np.broadcast_to(states, (25, count, 6)).copy()
    history[..., 0] -= np.arange(24, -1, -1)[:, None] * 0.8
    return draws, states, history


def test_road_uses_joint_policy_for_more_than_six_vehicles():
    torch.set_num_threads(1)
    population, fit = load_shared_components()
    draws, states, history = road_inputs(9)
    policy = RoadPolicy(
        population,
        fit["mobil"],
        draws,
        np.array([0, 3.6], np.float32),
        np.array([3.6, 3.6], np.float32),
    )
    action = policy.act(
        np.arange(9),
        states,
        history,
        np.ones((25, 9), bool),
        np.tile(np.array([4.8, 1.8], np.float32), (9, 1)),
        np.zeros((9, 2), np.float32),
        0,
    )
    assert action.shape == (9, 2)
    assert np.isfinite(action).all()
    assert np.max(abs(action[:, 0])) <= 0.480001


def test_new_vehicle_residual_matches_fresh_initialization():
    torch.set_num_threads(1)
    population, fit = load_shared_components()
    draws, states, history = road_inputs(2)
    centers = np.array([0, 3.6], np.float32)
    widths = np.array([3.6, 3.6], np.float32)
    policy = RoadPolicy(population, fit["mobil"], draws, centers, widths)
    sizes = np.tile(np.array([4.8, 1.8], np.float32), (2, 1))
    old = policy.act(
        np.array([0]),
        states[:1],
        history[:, :1],
        np.ones((25, 1), bool),
        sizes[:1],
        np.zeros((1, 2), np.float32),
        0,
    )
    previous = np.concatenate((old, np.zeros((1, 2), np.float32)))
    action = policy.act(
        np.array([0, 1]), states, history, np.ones((25, 2), bool), sizes, previous, 1
    )
    fresh = RoadPolicy(population, fit["mobil"], draws, centers, widths)
    expected = fresh.act(
        np.array([0, 1]), states, history, np.ones((25, 2), bool), sizes, previous, 1
    )
    np.testing.assert_allclose(action[1], expected[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(
        policy.controller._driver_residual_state[:, 1],
        fresh.controller._driver_residual_state[:, 1],
        rtol=0,
        atol=1e-7,
    )


def test_road_actions_match_direct_frozen_policy_with_the_same_inputs():
    torch.set_num_threads(1)
    population, fit = load_shared_components()
    draws, states, history = road_inputs(9)
    states[:, 0] /= 5
    history[..., 0] -= np.arange(9)[None] * 160
    centers = np.array([0, 3.6], np.float32)
    widths = np.array([3.6, 3.6], np.float32)
    policy = RoadPolicy(population, fit["mobil"], draws, centers, widths)
    theta = sample_theta(population, draws["driver"])
    direct = AlwaysAutonomous(
        torch.tensor(theta[None], dtype=torch.float32),
        maneuver_latent=torch.from_numpy(draws["maneuver"][None]),
        **calibrated_mobil_parameters(fit["mobil"]),
    )
    current = torch.from_numpy(np.concatenate((np.zeros((1, 6), np.float32), states)))[
        None
    ]
    past = torch.from_numpy(
        np.concatenate((np.zeros((25, 1, 6), np.float32), history), axis=1)
    )[None]
    valid = torch.tensor([[False] + [True] * 9])
    sizes = np.tile(np.array([4.8, 1.8], np.float32), (9, 1))
    dimensions = torch.from_numpy(np.concatenate((np.ones((1, 2), np.float32), sizes)))[
        None
    ]
    previous = np.zeros((9, 2), np.float32)
    for tick in range(3):
        actual = policy.act(
            np.arange(9), states, history, np.ones((25, 9), bool), sizes, previous, tick
        )
        context = ReactionControllerContext(
            history=past,
            history_valid=valid[:, None].expand(-1, 25, -1),
            current=current,
            current_valid=valid,
            base_actions=torch.zeros(1, 1, 9, 2),
            cfg=WorldModelConfig(),
            vehicle_dimensions=dimensions,
            map_polylines=policy.maps,
            map_polyline_valid=policy.map_valid,
            interaction_relations=build_dynamic_interaction_relations(
                current,
                valid,
                policy.maps,
                policy.map_valid,
                vehicle_lengths_m=dimensions[..., 0],
            ),
            previous_background_actions=torch.from_numpy(previous)[None],
            policy_standard_normal=torch.from_numpy(draws["policy"][tick])[None],
            policy_initial_standard_normal=torch.from_numpy(draws["initial"])[None],
            response_index=tick,
        )
        expected = direct(context).actions[0, 0].numpy()
        np.testing.assert_array_equal(actual, expected)
        previous = actual


def response_fixture():
    trace = {
        "states": np.zeros((149, 7, 6), np.float32),
        "actions": np.zeros((149, 6, 2), np.float32),
        "crashed": np.zeros((149, 7), bool),
        "pairs": np.zeros((149, 7, 7), bool),
    }
    trace["states"][:, 0, 0] = 30
    trace["states"][..., 2] = 20
    natural = {k: v.copy() for k, v in trace.items()}
    spec = {
        "actor": 0,
        "onset_frame": 25,
        "kind": "acceleration",
        "cohort": "existing",
        "case": 1,
        "row": 0,
        "recording": 4,
        "sequence_id": "nat_04_000001_000001",
    }
    arrays = {
        "vehicle_dimensions": np.tile(np.array([4.8, 1.8], np.float32), (1, 7, 1))
    }
    return trace, natural, spec, arrays


def test_acceleration_response_requires_three_precontact_frames():
    trace, natural, spec, arrays = response_fixture()
    trace["actions"][26:29, 0, 0] = 0.3
    record, _ = intervention_record(spec, "takeover", 1, trace, natural, arrays)
    assert record["expected_response"]
    assert record["response_type"] == "accelerate"
    assert record["response_delay_s"] == 0.04
    natural["pairs"][28, 0, 1] = True
    record, _ = intervention_record(spec, "takeover", 1, trace, natural, arrays)
    assert contact_frame(natural) == 28
    assert not record["expected_response"]


def test_braking_during_release_is_recorded_as_opposite_direction():
    trace, natural, spec, arrays = response_fixture()
    spec["kind"] = "corridor_release"
    trace["actions"][25:30, 0, 0] = -0.3
    record, _ = intervention_record(spec, "takeover", 1, trace, natural, arrays)
    assert not record["expected_response"]
    assert record["opposite_longitudinal_response"]
    assert record["response_type"] == "brake"


def test_steering_alone_does_not_count_as_positive_acceleration_response():
    trace, natural, spec, arrays = response_fixture()
    spec["kind"] = "corridor_release"
    trace["actions"][25:30, 0, 1] = 0.02
    record, _ = intervention_record(spec, "takeover", 1, trace, natural, arrays)
    assert not record["expected_response"]
    assert record["response_type"] == "steer"


@pytest.mark.parametrize(
    "acceleration,yaw,classification",
    [
        (1.0, 0.0, "reduced_acceleration"),
        (-1.0, 0.0, "braking"),
        (1.5, 0.1, "steering_only"),
    ],
)
def test_braking_and_cut_in_report_executed_sign_without_false_release(
    acceleration, yaw, classification
):
    arrays, _, _ = fixture(149)
    actions = np.zeros((149, 6, 2), np.float32)
    actions[..., 0] = 1.5
    natural = {
        "states": arrays["agent_states"][0, 25:].copy(),
        "initial_states": arrays["agent_states"][0, 24].copy(),
        "actions": actions.copy(),
        "base_actions": actions.copy(),
        "crashed": np.zeros((149, 7), bool),
        "pairs": np.zeros((149, 7, 7), bool),
    }
    changed = {k: v.copy() for k, v in natural.items()}
    changed["actions"][25:, 0] = acceleration, yaw
    spec = {
        "actor": 1,
        "kind": "cut_in",
        "case": 0,
        "row": 0,
        "recording": 1,
        "sequence_id": "unit_source",
        "event_id": "unit_source_cut_in",
        "nominal_opportunity_time_s": None,
    }
    result = measure(spec, "frozen_autonomous", 71, changed, natural, arrays, 0)
    assert result["expected_response"]
    assert result["response_actual_action"] == classification
    assert result["actual_corridor_release_time_s"] is None


def test_reference_invariant_excludes_collision_step_but_keeps_collision_result():
    arrays, _, _ = fixture(149)
    actions = np.zeros((149, 6, 2), np.float32)
    natural = {
        "states": arrays["agent_states"][0, 25:].copy(),
        "initial_states": arrays["agent_states"][0, 24].copy(),
        "actions": actions.copy(),
        "base_actions": actions.copy(),
        "crashed": np.zeros((149, 7), bool),
        "pairs": np.zeros((149, 7, 7), bool),
        "takeover_owned": np.zeros((149, 6), bool),
        "takeover_started": np.zeros((149, 6), bool),
    }
    changed = {k: v.copy() for k, v in natural.items()}
    changed["crashed"][50:, 5] = True
    changed["actions"][50, 4, 0] = -8
    spec = {
        "actor": 1,
        "kind": "cut_in",
        "case": 0,
        "row": 0,
        "recording": 1,
        "sequence_id": "unit_source",
        "event_id": "unit_contact",
    }
    result = measure(spec, "history_full", 71, changed, natural, arrays, 0)
    assert result["collision"]
    assert result["paired_precontact_end_frame"] == 50
    assert (
        result["unowned_actor_frames"] == result["exact_unowned_actor_frames"] == 50 * 6
    )
    assert result["postcontact_unowned_action_mismatch_frames"] == 1
