"""Selective handover, maneuver initialization, randomness, and diagnostics tests."""


from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from hierarchical_world_model.highD.support_resolution import certified_grid_gate
from hierarchical_world_model.src.config import WorldModelConfig
from hierarchical_world_model.src.evaluation.diagnostics import (
    ApplicabilityDiagnostics,
)
from hierarchical_world_model.src.highway import HighwayEnvClosedLoopWorld
from hierarchical_world_model.src.maneuver_initialization import (
    ObservedManeuverAutonomous,
    ObservedManeuverTakeover,
    observed_maneuver,
)
from hierarchical_world_model.src.npc_experiments.frozen_road import RoadPolicy
from hierarchical_world_model.src.randomness import (
    WORLD_RANDOM_BLOCKS,
    WORLD_RANDOM_STREAMS,
    WorldExogenousState,
)
from hierarchical_world_model.src.shared_evaluation import (
    highway_rollout,
    load_shared_components,
    scene_randomness,
)
from hierarchical_world_model.src.stochastic_drivers.idm_population import (
    MODEL_PATH,
    sample_theta,
)
from hierarchical_world_model.src.stochastic_drivers.online import (
    mobil_parameters_from_maneuver_latent,
)
from hierarchical_world_model.src.takeover import TakeoverConfig, TakeoverController
from hierarchical_world_model.src.tracking import TrackingConfig
from hierarchical_world_model.tests.test_highd_traffic_evaluation import road_inputs
from hierarchical_world_model.tests.traffic_context import (
    THETA,
    change_context,
    context,
)

# --- test_takeover ---

def make_tracking_world(controller=None, *, ego_distance=30.0):
    original = context()
    original.current[:, 0, 0] = ego_distance
    world = HighwayEnvClosedLoopWorld(
        controller=controller, tracking_config=TrackingConfig()
    )
    world.reset(
        original.current,
        original.current_valid,
        original.planned_path_xy,
        original.map_polylines,
        original.map_polyline_valid,
        vehicle_dimensions=original.vehicle_dimensions,
        exogenous_state=WorldExogenousState.sample(1, seed=37, response_steps=50),
    )
    return world


def test_tracking_runs_without_hiqr_or_state_overwrite():
    world = make_tracking_world()
    initial = world.states.clone()
    for _ in range(20):
        result = world.advance_response(torch.zeros(1, 2))
    torch.testing.assert_close(
        result["agent_states"][..., 0], initial[..., 0] + 16, atol=1e-3, rtol=0
    )
    assert result["base_background_actions"].abs().max() < 0.01


def test_takeover_occurs_once_and_never_releases():
    original = context()
    policy = TakeoverController(THETA, takeover_config=TakeoverConfig())
    states = original.current.clone()
    states[:, 0, 0], states[:, 0, 2] = 14, 12
    original = change_context(original, states)
    first = policy(original)
    assert first.takeover_started[0, 0]
    total = first.takeover_started.long()
    for frame in range(1, 8):
        states = original.current.clone()
        states[:, 0, 0] += 1000
        result = policy(replace(change_context(original, states), response_index=frame))
        total += result.takeover_started
        assert result.takeover_owned[0, 0]
    assert total.max() == 1


def test_owned_actions_ignore_old_timetable_and_old_lateral_goal():
    original = context()
    policy = TakeoverController(THETA, takeover_config=TakeoverConfig())
    policy(replace(original, response_index=50))
    snapshot = policy.snapshot_runtime()
    expected = policy(replace(original, response_index=1))
    policy.restore_runtime(snapshot)
    changed = replace(
        original,
        response_index=1,
        base_actions=torch.full_like(original.base_actions, 3),
        planned_path_xy=original.planned_path_xy + 20,
    )
    actual = policy(changed)
    mask = snapshot["owned"][:, None, :, None].expand_as(actual.actions)
    torch.testing.assert_close(
        actual.actions[mask], expected.actions[mask], atol=0, rtol=0
    )


def test_mid_maneuver_is_adopted_without_a_second_switch():
    original = context()
    states = original.current.clone()
    states[:, 1, 1] = 0.8
    states[:, 1, 3] = 0.5
    plan = original.planned_path_xy.clone()
    plan[:, :, 0, 1] = torch.linspace(0.82, 3.6, plan.shape[1])
    actual = replace(
        change_context(original, states),
        planned_current_xy=states[:, 1:, :2],
        planned_path_xy=plan,
    )
    policy = TakeoverController(THETA, takeover_config=TakeoverConfig())
    policy(actual)
    first = policy(replace(actual, response_index=50))
    assert first.takeover_started[0, 0]
    assert policy._autonomous_lane_target_y[0, 0] == pytest.approx(3.6)
    assert policy._autonomous_lane_ever[0, 0]
    second = policy(replace(actual, response_index=1))
    assert not second.takeover_started[0, 0]
    assert policy._autonomous_lane_target_y[0, 0] == pytest.approx(3.6)


def test_world_snapshot_restores_ownership_and_random_policy():
    policy = TakeoverController(THETA)
    world = make_tracking_world(policy)
    world.advance_response(torch.tensor([[-2.0, 0.0]]))
    snapshot = world.snapshot()
    first = world.advance_response(torch.tensor([[0.0, 0.0]]))
    world.restore(snapshot)
    second = world.advance_response(torch.tensor([[0.0, 0.0]]))
    torch.testing.assert_close(
        first["agent_states"], second["agent_states"], atol=0, rtol=0
    )
    torch.testing.assert_close(first["takeover_started"], second["takeover_started"])


def test_not_yet_executed_ads_action_is_not_visible():
    one = make_tracking_world(TakeoverController(THETA))
    two = make_tracking_world(TakeoverController(THETA))
    left = one.advance_response(torch.tensor([[-5.0, 0.1]]))
    right = two.advance_response(torch.tensor([[2.0, -0.1]]))
    torch.testing.assert_close(
        left["response_background_actions"],
        right["response_background_actions"],
        atol=0,
        rtol=0,
    )


def test_npc_reacts_after_ads_braking_without_another_handover():
    braking = make_tracking_world(
        TakeoverController(THETA), ego_distance=12
    )
    cruising = make_tracking_world(
        TakeoverController(THETA), ego_distance=12
    )
    counts = torch.zeros((1, 6), dtype=torch.long)
    for _ in range(25):
        left = braking.advance_response(torch.tensor([[-4.0, 0.0]]))
        right = cruising.advance_response(torch.zeros(1, 2))
        counts += left["takeover_started"]
    assert left["agent_states"][0, 1, 2] < right["agent_states"][0, 1, 2] - 0.1
    assert counts[0, 0] == 1


def test_admission_is_not_revisited_after_every_present_actor_is_owned(monkeypatch):
    import hierarchical_world_model.src.takeover as module

    original = context()
    valid = original.current_valid.clone()
    valid[:, 3:] = False
    original = replace(original, current_valid=valid)
    policy = TakeoverController(THETA, takeover_config=TakeoverConfig())
    policy(replace(original, response_index=50))
    policy(replace(original, response_index=1))
    monkeypatch.setattr(
        module,
        "conflict_scores",
        lambda *args: (_ for _ in ()).throw(AssertionError("admission was repeated")),
    )
    assert not policy(replace(original, response_index=1)).takeover_started.any()


def test_reference_end_hands_over_once_and_continues_without_hiqr():
    original = context()
    policy = TakeoverController(
        THETA, takeover_config=TakeoverConfig(support_threshold=1)
    )
    world = HighwayEnvClosedLoopWorld(
        cfg=WorldModelConfig(),
        tracking_config=TrackingConfig(),
        controller=policy,
    )
    world.reset(
        original.current,
        original.current_valid,
        original.planned_path_xy[:, :3],
        original.map_polylines,
        original.map_polyline_valid,
        exogenous_state=WorldExogenousState.sample(1, seed=83, response_steps=12),
        vehicle_dimensions=original.vehicle_dimensions,
    )
    counts = torch.zeros((1, 6), dtype=torch.long)
    for _ in range(10):
        result = world.advance_response(torch.zeros(1, 2))
        counts += result["takeover_started"]
    assert counts.eq(1).all()
    assert result["takeover_owned"].all()


def test_default_ads_factory_uses_shared_population_without_hiqr():
    from types import SimpleNamespace

    import ads.common.world as runtime
    from hierarchical_world_model.src.stochastic_drivers.idm_population import (
        sample_theta,
    )

    factory = runtime.FrozenWorldFactory()
    randomness = WorldExogenousState.sample(1, seed=19)
    world = factory(SimpleNamespace(exogenous_state=randomness))
    assert not hasattr(world, "model")
    assert world.controller.driver_correction is not None
    torch.testing.assert_close(
        world.controller.theta,
        torch.as_tensor(sample_theta(factory.population, randomness.driver_latent)),
    )


def test_nearby_front_vehicle_keeps_its_plan_despite_incompatible_driver_draw():
    original = context()
    states = original.current.clone()
    states[:, 0, 0] = -20
    # The ego is behind, so the front vehicle has no reason to react to it.
    actual = change_context(original, states)
    theta = THETA.clone()
    theta[:, 0] = 8
    controller = TakeoverController(theta, takeover_config=TakeoverConfig())
    result = controller(actual)
    assert not result.takeover_owned[0, 0]
    torch.testing.assert_close(result.actions[:, :, 0], actual.base_actions[:, :, 0])


# --- test_takeover_experiments ---

def native_scenes():
    c = context()
    initial = c.current.numpy().repeat(2, 0)
    initial[0, 0, 0], initial[0, 0, 2] = 14, 12
    time = (np.arange(174) - 24) * 0.04
    states = np.broadcast_to(initial[:, None], (2, 174, 7, 6)).copy()
    states[..., :2] += initial[:, None, :, 2:4] * time[None, :, None, None]
    valid = np.ones((2, 174, 7), bool)
    valid[:, :, 2:] = False
    arrays = {
        "agent_states": states,
        "agent_valid": valid,
        "vehicle_dimensions": np.broadcast_to([4.8, 1.8], (2, 7, 2)).copy(),
        "map_polylines": c.map_polylines.numpy().repeat(2, 0),
        "map_polyline_valid": c.map_polyline_valid.numpy().repeat(2, 0),
        "sequence_id": np.array(["nat_01_1", "nat_01_2"]),
    }
    return arrays, np.arange(2), states[:, 25:174, 1:, :2].copy()


def test_native_batching_preserves_active_and_inactive_episodes():
    arrays, rows, plans = native_scenes()
    draws = scene_randomness(arrays["sequence_id"], seed=19)
    base = highway_rollout(arrays, rows, plans, draws)
    full = highway_rollout(
        arrays,
        rows,
        plans,
        draws,
        controller=TakeoverController(THETA[None].expand(2, -1, -1)),
    )
    subset = highway_rollout(
        arrays,
        rows[:1],
        plans[:1],
        draws.select(slice(0, 1)),
        controller=TakeoverController(THETA[None]),
    )
    np.testing.assert_array_equal(full["states"][:1], subset["states"])
    np.testing.assert_array_equal(full["states"][1:], base["states"][1:])
    assert full["takeover_started"][0].any()
    assert not full["takeover_started"][1].any()


# --- test_maneuver_initialization ---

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


# --- test_behavior_randomness ---

def test_world_random_streams_replay_and_reject_invalid_lengths() -> None:
    first = WorldExogenousState.sample(2, seed=19, response_steps=8)
    replay = WorldExogenousState.sample(2, seed=19, response_steps=8)
    for name, value in first.as_dict().items():
        np.testing.assert_array_equal(value, replay.as_dict()[name])

    with pytest.raises(ValueError, match="must be positive"):
        WorldExogenousState.sample(1, seed=19, response_steps=0)


def test_world_random_stream_ids_are_explicit_and_unique() -> None:
    assert set(WORLD_RANDOM_STREAMS) == set(WORLD_RANDOM_BLOCKS)
    assert len(set(WORLD_RANDOM_STREAMS.values())) == len(WORLD_RANDOM_BLOCKS)


def test_randomness_concatenation_preserves_blocks() -> None:
    worlds = [
        WorldExogenousState.sample(1, seed=seed, response_steps=8) for seed in (3, 7)
    ]
    combined = WorldExogenousState.concatenate(worlds)
    combined.validate()
    for name in worlds[0].as_dict():
        np.testing.assert_array_equal(
            getattr(combined, name),
            np.concatenate([getattr(world, name) for world in worlds]),
        )


def test_world_exogenous_archive_roundtrip_preserves_blocks(tmp_path) -> None:
    world = WorldExogenousState.sample(2, seed=15, response_steps=12)
    path = tmp_path / "world_randomness.npz"
    world.save(path)
    restored = WorldExogenousState.load(path)
    for name, value in world.as_dict().items():
        np.testing.assert_array_equal(getattr(restored, name), value)


def test_actor_local_driver_mutation_changes_only_selected_driver() -> None:
    world = WorldExogenousState.sample(2, seed=4, response_steps=8)
    mask = np.zeros((2, 6), bool)
    mask[0, 3] = True
    proposal = world.mutate("driver_latent", beta=0.25, seed=9, actor_mask=mask)
    changed = np.any(proposal.driver_latent != world.driver_latent, axis=-1)
    assert np.array_equal(changed, mask)
    assert np.array_equal(proposal.maneuver_latent, world.maneuver_latent)
    assert np.array_equal(
        proposal.policy_response_innovations, world.policy_response_innovations
    )


def test_future_response_mutation_preserves_prefix_and_other_actors() -> None:
    world = WorldExogenousState.sample(1, seed=5, response_steps=12)
    mask = np.asarray((False, True, False, False, False, False))
    proposal = world.mutate(
        "policy_response_innovations",
        beta=0.4,
        seed=10,
        actor_mask=mask,
        time_range=(7, 12),
    )
    assert np.array_equal(
        proposal.policy_response_innovations[:, :7],
        world.policy_response_innovations[:, :7],
    )
    changed = proposal.policy_response_innovations != world.policy_response_innovations
    assert not changed[:, :, 0].any()  # ego innovation is never selected by an NPC mask
    assert changed[:, 7:, 1].any()
    assert not changed[:, 7:, 2].any()


def test_driver_latent_maps_continuously_to_fixed_episode_parameters() -> None:
    world = WorldExogenousState.sample(1, seed=6, response_steps=2)
    first = sample_theta(dict(np.load(MODEL_PATH)), world.driver_latent)
    values = world.as_dict()
    values["driver_latent"][0, 0, 0] += 1.0e-3
    second_world = world.replace_arrays(values)
    second = sample_theta(dict(np.load(MODEL_PATH)), second_world.driver_latent)
    assert np.array_equal(first[0, 1:], second[0, 1:])
    assert np.linalg.norm(first[0, 0] - second[0, 0]) < 0.02
    assert not np.array_equal(first[0, 0], second[0, 0])


def test_actor_local_maneuver_mutation_changes_only_selected_traits() -> None:
    world = WorldExogenousState.sample(1, seed=12, response_steps=2)
    mask = np.zeros((1, 6), bool)
    mask[0, 2] = True
    proposal = world.mutate("maneuver_latent", beta=0.2, seed=13, actor_mask=mask)
    before = mobil_parameters_from_maneuver_latent(world.maneuver_latent)
    after = mobil_parameters_from_maneuver_latent(proposal.maneuver_latent)
    for name in before:
        changed = (before[name] != after[name]).numpy()
        assert np.array_equal(changed, mask)


# --- test_traffic_evaluation_diagnostics ---

def test_applicability_instrumentation_preserves_actions_and_runtime():
    class Measured(ApplicabilityDiagnostics, TakeoverController):
        pass

    torch.set_num_threads(1)
    a, b = TakeoverController(THETA), Measured(THETA)
    c = context()
    for tick in range(4):
        expected = a(replace(c, response_index=tick))
        actual = b(replace(c, response_index=tick))
        torch.testing.assert_close(actual.actions, expected.actions, rtol=0, atol=0)
        for key, value in a.snapshot_runtime().items():
            torch.testing.assert_close(value, b.snapshot_runtime()[key], rtol=0, atol=0)
    assert len(b.evaluation_history["pending"]) == 4


def test_geometric_certificate_counts_threshold_equality_as_conflict():
    # 64, 63 and zero equal-mass hits among 1024 representative pairs.
    left = torch.zeros((32, 1, 3))
    left[:, 0, 0] = torch.arange(32) * 20
    right = left.unsqueeze(0).repeat(3, 1, 1, 1)
    right[0, :, 0, 0] = 100
    left[6, 0, 0] = 100
    right[1, :, 0, 0] = 100
    right[1, 0, 0, 0] = 0
    right[2, :, 0, 0] = 1000
    counts = torch.ones(32, dtype=torch.long)
    result, tested = certified_grid_gate(left, right, torch.tensor([4.8, 1.8]), counts, counts)
    assert result.tolist() == [True, False, False]
    assert tested[2] == 0
    assert tested[0] < 1024
