"""highD logged, frozen, generated, contextual, and shared traffic evaluation tests."""


from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchical_world_model.highD.evaluate_contextual_traffic_response import (
    LAYOUTS,
    constructed_source,
    contact_geometry,
    first_contact,
    sustained,
)
from hierarchical_world_model.src.composition import (
    HierarchicalWorldSampler,
    SampledWorldBatch,
)
from hierarchical_world_model.src.config import WorldModelConfig
from hierarchical_world_model.src.evaluation.logged import (
    logged_traffic_rollout,
)
from hierarchical_world_model.src.evaluation.response.data import episode_first
from hierarchical_world_model.src.evaluation.response.execution import (
    controls,
    draw_arrays,
)
from hierarchical_world_model.src.evaluation.response.metrics import (
    crps,
    road_geometry_scores,
    score,
)
from hierarchical_world_model.src.evaluation.traffic import (
    compare_trace,
    contact_frame,
    intervention_record,
    measure,
)
from hierarchical_world_model.src.execution import _rollout_sample, rollout_world
from hierarchical_world_model.src.influence_graph import (
    build_dynamic_interaction_relations,
)
from hierarchical_world_model.src.npc_experiments.frozen_road import (
    RoadPolicy,
    road_draws,
)
from hierarchical_world_model.src.randomness import (
    WORLD_RANDOM_BLOCKS,
    WorldExogenousState,
)
from hierarchical_world_model.src.reaction_controller import ReactionControllerContext
from hierarchical_world_model.src.shared_evaluation import (
    highway_rollout,
    load_shared_components,
    recording_interval,
    scene_randomness,
)
from hierarchical_world_model.src.stochastic_drivers.idm_population import (
    MODEL_PATH,
    sample_theta,
)
from hierarchical_world_model.src.stochastic_drivers.online import (
    calibrated_mobil_parameters,
)
from hierarchical_world_model.src.takeover import (
    AlwaysAutonomous,
    TakeoverConfig,
    TakeoverController,
)
from hierarchical_world_model.src.tracking import TrackingConfig
from hierarchical_world_model.tests.traffic_context import THETA, context

# --- test_logged_traffic_evaluation ---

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


# --- test_frozen_traffic_evaluation ---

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


# --- test_generated_npc_interface ---

def test_online_world_commits_and_redecides_every_25hz_tick() -> None:
    cfg = WorldModelConfig()
    assert cfg.execute_frames == 1
    assert cfg.dt_s == 0.04
    assert cfg.execute_frames * cfg.dt_s == 0.04


def _exogenous(batch: int = 2) -> SimpleNamespace:
    return WorldExogenousState.sample(batch, seed=19, response_steps=3)


def test_episode_parameters_replay_independently_of_batch_position() -> None:
    exogenous = _exogenous()
    population = dict(np.load(MODEL_PATH))
    together = sample_theta(population, exogenous.driver_latent)
    alone = sample_theta(population, exogenous.driver_latent[1:])
    np.testing.assert_array_equal(together[1:], alone)
    assert np.isfinite(together).all()


def test_create_world_uses_only_the_maintained_response_chain(monkeypatch):
    from hierarchical_world_model.src import composition

    sample = SampledWorldBatch(
        scenario=None,
        initial_states=np.zeros((1, 7, 6), np.float32),
        initial_valid=np.ones((1, 7), bool),
        soft_plan=np.zeros((1, 3, 6, 2), np.float32),
        scenario_seed=0,
        motion_seed=0,
        response_seed=0,
        exogenous_state=_exogenous(batch=1),
        vehicle_dimensions=np.broadcast_to([4.8, 1.8], (1, 7, 2)).copy(),
    )

    class FakeWorld:
        def __init__(self, *, controller, **kwargs):
            self.controller = controller

        def reset(self, *args, **kwargs):
            self.reset_args = args
            self.reset_kwargs = kwargs

    monkeypatch.setattr(composition, "HighwayEnvClosedLoopWorld", FakeWorld)
    sampler = HierarchicalWorldSampler.__new__(HierarchicalWorldSampler)
    sampler.device = torch.device("cpu")
    sampler.generated_road = {"lane_centers_m": [-4.0, 0.0, 4.0], "lane_width_m": 4.0}
    sampler.cfg = WorldModelConfig()
    sampler.selection = {
        "mobil": {"politeness": 0.0, "bias": -3.0, "slope": 0.1},
    }
    sampler.driver_population = {
        "log_mean": np.log([33, 2, 1.3, 1.2, 2]),
        "log_cov": np.eye(5) * 0.01,
    }
    sampler.takeover_config = TakeoverConfig()
    sampler.tracking_config = TrackingConfig()
    world = sampler.create_world(sample)
    assert isinstance(world.controller, TakeoverController)
    for retired in ("lane_choice_model", "response_model", "residual_path_bank"):
        assert not hasattr(world.controller, retired)
    assert world.controller.autonomous_lane_changes_enabled
    assert not world.controller.lane_changes_on_response_only
    assert not world.controller.mobil_parameter_variation
    assert world.controller.mobil_onset_calibration == (-3.0, 0.1)
    assert not any(key.startswith("nominal_") for key in world.reset_kwargs)
    assert world.reset_kwargs["vehicle_dimensions"].shape == (1, 7, 2)
    assert world.reset_args[4].any(-1).sum() == 3
    np.testing.assert_array_equal(world.reset_args[3][0, :3, 0, 1], [-4, 0, 4])
    with pytest.raises(ValueError, match="controller must be"):
        sampler.create_world(sample, controller="auto_lane_choice")
    assert sampler.create_world(sample, controller=None).controller is None


def test_public_rollout_passes_auto_controller_by_default(monkeypatch) -> None:
    from hierarchical_world_model.src import execution

    sample = SimpleNamespace()
    exogenous = object()

    class FakeSampler:
        def compose_exogenous(self, received):
            assert received is exogenous
            return sample

    captured = []

    def fake_rollout(sampler, received, policy, **kwargs):
        assert received is sample
        captured.append(kwargs["reaction_controller"])
        return object()

    monkeypatch.setattr(execution, "_rollout_sample", fake_rollout)
    rollout_world(FakeSampler(), exogenous)
    rollout_world(FakeSampler(), exogenous, reaction_controller=None)
    assert captured == ["auto", None]


def test_composed_sample_execution_uses_its_explicit_response_horizon(
    monkeypatch,
) -> None:
    from hierarchical_world_model.src import execution

    state = torch.zeros((1, 7, 6))

    class FakeWorld:
        device = torch.device("cpu")

        def observe(self):
            return {"agent_states": state}

        def advance_response(self, action):
            return {
                "agent_state_frames": state[:, None],
                "ego_actions": action,
                "background_actions": torch.zeros((1, 1, 6, 2)),
                "collision_pairs": torch.zeros((1, 7, 7), dtype=torch.bool),
                "crashed": torch.zeros((1, 7), dtype=torch.bool),
                "offroad": torch.zeros((1, 7), dtype=torch.bool),
            }

    class FakeSampler:
        def create_world(self, sample, **kwargs):
            assert kwargs["controller"] is None
            return FakeWorld()

    sample = SimpleNamespace(
        exogenous_state=SimpleNamespace(response_steps=2),
        soft_plan=np.zeros((1, 5, 6, 2), np.float32),
        initial_states=np.zeros((1, 7, 6), np.float32),
        initial_valid=np.ones((1, 7), bool),
        vehicle_dimensions=np.broadcast_to(
            np.asarray((4.8, 1.8), np.float32), (1, 7, 2)
        ),
    )
    monkeypatch.setattr(
        execution,
        "trajectory_event_risk",
        lambda states, valid, **kwargs: np.zeros(len(states), np.float32),
    )
    result = _rollout_sample(
        FakeSampler(),
        sample,
        execution.hold_current_ego_action,
        reaction_controller=None,
    )
    assert result.states.shape == (1, 3, 7, 6)
    assert result.background_actions.shape == (1, 2, 6, 2)
    assert result.collision_pairs.shape == (1, 2, 7, 7)
    assert result.offroad.shape == (1, 2, 7)


# --- test_response_evidence ---

def test_crps_matches_all_ordered_pairs():
    samples = np.array([[-1., 2.], [0., 4.], [3., 5.]])
    truth = np.array([.5, 3.])
    direct = abs(samples-truth).mean(0) - .5*abs(samples[:, None]-samples[None]).mean((0, 1))
    np.testing.assert_allclose(crps(samples, truth), direct)
    np.testing.assert_allclose(crps(samples[:1], truth), abs(samples[0]-truth))


def test_ensemble_mean_mse_is_not_mean_sample_mse():
    values = score(np.array([[-1., 1.], [1., -1.]]), np.zeros(2))
    assert values["mse"] == 0
    assert values["crps"] == .5


def test_projected_control_rotated_state():
    heading, speed, acceleration, rate = .2, 25., -2., .01
    vx, vy = speed*np.cos(heading), speed*np.sin(heading)
    ax = acceleration*np.cos(heading)-speed*rate*np.sin(heading)
    ay = acceleration*np.sin(heading)+speed*rate*np.cos(heading)
    np.testing.assert_allclose(controls(np.array([0, 0, vx, vy, ax, ay])), [acceleration, rate], atol=1e-7)


def test_empty_and_distinct_source_episodes():
    assert len(episode_first(np.zeros(100, bool))) == 0
    mask = np.zeros(200, bool)
    mask[10:30] = True
    mask[150:160] = True
    np.testing.assert_array_equal(episode_first(mask), [10, 150])


def test_random_realizations_identity_and_protocol_reuse():
    left, right = draw_arrays("physical_a", 2, 5), draw_arrays("physical_a", 2, 5)
    other = draw_arrays("physical_b", 2, 5)
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
        assert not np.array_equal(left[key], other[key])
    assert left["policy"].shape == (32, 5, 2, 2)


def test_internal_unequal_lane_boundary_is_not_road_departure():
    maps = np.zeros((3, 2, 6), np.float32)
    maps[..., 0] = [-1000, 1000]
    maps[..., 1] = np.array([15.06, 18.795, 22.485])[:, None]
    maps[..., 4] = np.array([3.82, 3.65, 3.73])[:, None]
    source = {"map_polylines": maps, "map_polyline_valid": np.ones((3,2), bool),
              "dimensions": np.array([[1,1],[4.8,1.9]])}
    departure, clearance = road_geometry_scores(source, np.array([[0,16.961,26.62,-.589,0,0]]))
    assert not departure.any() and clearance.min() > 0


def test_rotated_body_can_cross_road_edge_with_center_inside():
    maps = np.zeros((1, 2, 6), np.float32)
    maps[..., 0] = [-1000, 1000]
    maps[..., 4] = 4
    source = {"map_polylines": maps, "map_polyline_valid": np.ones((1,2), bool),
              "dimensions": np.array([[1,1],[4.8,1.9]])}
    departure, clearance = road_geometry_scores(source, np.array([[0,1.5,20,2,0,0]]))
    assert departure.all() and clearance.max() < 0


# --- test_contextual_traffic_evaluation ---

def test_source_topologies_and_information_prefix():
    for layout in LAYOUTS:
        for gap in (12, 24, 36):
            s = constructed_source(layout, gap)
            active = s["agent_valid"][24]
            assert active.sum() == (3 if layout.endswith("both") else 2)
            assert np.array_equal(s["agent_valid"], np.broadcast_to(active, (174, 7)))
            assert np.all(s["reference_positions"][:, ~active[1:]] == 0)
            assert np.all(s["agent_states"][:25, 1, 1] == 0)
            assert np.all(s["controls"][:25] == 0)
            if layout.startswith("lane_change"):
                assert abs(s["reference_positions"][-1, 0, 1] - 3.6) < 1e-6
            if layout == "lane_change_rear":
                assert s["agent_states"][24, 0, 0] < 0


def test_response_requires_three_precontact_actions():
    mask = np.zeros(40, bool)
    mask[25:27] = True
    assert sustained(mask) is None
    mask[27] = True
    assert sustained(mask) == 25
    # Censor a contact-producing third action: it must not count as response.
    assert sustained(mask[:27]) is None
    trace = {"crashed": np.zeros((40, 7), bool), "pairs": np.zeros((40, 7, 7), bool)}
    assert first_contact(trace) == 40
    trace["crashed"][27, [0, 1]] = True
    assert first_contact(trace) == 27


def test_backend_contact_without_overlap_has_explicit_basis():
    trace = {"crashed": np.zeros((2, 7), bool), "pairs": np.zeros((2, 7, 7), bool),
             "states": np.zeros((2, 7, 6))}
    trace["states"][:, :, 2] = 20
    trace["states"][0, 1, 0] = -5
    trace["crashed"][0, [0, 1]] = True
    r = contact_geometry(trace, np.array([True, True, False, False, False, False, False]))
    assert r["first_contact_class"] == "ego_rear"
    assert r["contact_pair_basis"] == "two_backend_crash_flags"


# --- test_shared_evaluation ---

def test_recording_bootstrap_keeps_constant_scene_error():
    rows = [{"recording_id": index // 2, "error": 0.25} for index in range(4)]
    np.testing.assert_allclose(recording_interval(rows, "error"), [0.25, 0.25])


def test_world_randomness_is_stable_across_batches_and_order():
    together = scene_randomness(["nat_04_51_100", "nat_49_16_200"], frames=3)
    separate = scene_randomness(["nat_49_16_200"], frames=3)
    for name in WORLD_RANDOM_BLOCKS:
        np.testing.assert_array_equal(
            getattr(together, name)[1:], getattr(separate, name)
        )
    assert not np.array_equal(together.driver_latent[0], together.driver_latent[1])


def test_persistent_driver_draws_do_not_depend_on_response_horizon():
    short = scene_randomness(["nat_04_51_100", "nat_49_16_200"], frames=1)
    full = scene_randomness(["nat_04_51_100", "nat_49_16_200"], frames=149)
    for name in ("driver_latent", "maneuver_latent", "diffusion_noise"):
        np.testing.assert_array_equal(getattr(short, name), getattr(full, name))
