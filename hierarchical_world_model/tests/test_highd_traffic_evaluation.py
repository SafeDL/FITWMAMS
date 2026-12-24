"""highD logged, frozen, generated, contextual, and shared traffic evaluation tests."""


from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchical_world_model.src.composition import (
    HierarchicalWorldSampler,
    SampledWorldBatch,
)
from hierarchical_world_model.src.config import WorldModelConfig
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
from hierarchical_world_model.tests.traffic_context import context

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


# --- test_contextual_traffic_evaluation ---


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
