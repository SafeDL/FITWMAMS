"""Shared ADS world, scenario, and nuPlan bridge tests."""


from __future__ import annotations

import csv
import gc
import io
import json
import sqlite3
import zipfile
import zlib
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from conftest import SmallSampler
from gymnasium.utils.env_checker import check_env

from ads import NATIVE_PLANNERS
from ads.common.control import NuplanTrajectoryController
from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import WorldEvaluator
from ads.common.expert import coarse_candidates, refine_candidates
from ads.common.instances import (
    GeneratedInstance,
    GeneratedSource,
    InstanceStore,
    UsageLedger,
    array_hash,
)
from ads.common.nuplan import prepare_data, verify_data
from ads.common.nuplan.assets import official_path
from ads.common.nuplan.features import build_features, sample_history
from ads.common.nuplan.losses import OBJECTIVES
from ads.common.nuplan.teacher import demonstration
from ads.common.physical_identity import near_physical_hash, physical_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import REPO_ROOT, load_policy, load_world
from ads.common.world import WorldEvent
from ads.failure_search.rss import (
    DEFAULTS,
    audit,
    mu_lateral_velocity,
    pair_state,
    safe_lateral_distance,
    safe_longitudinal_distance,
)
from ads.tests.conftest import SmallWorld
from hierarchical_world_model.src.composition import HierarchicalWorldSampler
from hierarchical_world_model.src.qualification import (
    execution_qualification,
    scenario_qualification,
)
from hierarchical_world_model.src.randomness import WorldExogenousState

# --- test_common_world ---

def test_maneuver_adoption_trace_observes_after_handover_without_changing_motion(
    instance,
):
    class HandoverWorld(SmallWorld):
        def __init__(self):
            self.controller = SimpleNamespace(
                _maneuver_phase=torch.zeros((1, 6), dtype=torch.int64),
                _maneuver_cooldown_frames=torch.zeros((1, 6), dtype=torch.int64),
                plan_started=torch.zeros((1, 6), dtype=torch.bool),
            )

        def advance_response(self, action):
            result = super().advance_response(action)
            self.controller.plan_started[0, 0] = True
            self.controller._maneuver_phase[0, 0] = 2
            result["takeover_started"] = self.controller.plan_started.clone()
            result["takeover_owned"] = self.controller.plan_started.clone()
            return result

    worlds = []
    for traced in (False, True):
        env = PolicyEnvironment("carl", [instance], lambda event: HandoverWorld())
        env.record_trace = traced
        env.reset()
        env.step(np.zeros(2, np.float32))
        worlds.append(env)
    np.testing.assert_array_equal(worlds[0]._states(), worlds[1]._states())
    assert torch.equal(
        worlds[0].world.controller.plan_started, worlds[1].world.controller.plan_started
    )
    first = worlds[1].physics_diagnostics[0]
    assert first["input_maneuver_phase"][0] == 0
    assert first["input_maneuver_adopted"][0]


class Idle:
    def predict(self, observation, deterministic=True):
        path = np.zeros((80, 3), np.float32)
        path[:, 0] = np.arange(1, 81) * float(observation["scene"].states[0, 2]) * 0.1
        return path, None


def test_shared_execution_replays_all_149_physics_steps(instance, world_factory, evt):
    evaluate = WorldEvaluator(Idle(), "diffusion_planner", world_factory, evt)
    first, second = evaluate(instance), evaluate(instance)
    np.testing.assert_array_equal(first.states, second.states)
    assert len(first.states) == 150
    assert first.record["physics_steps"] == 149
    assert first.record["safety_failure"] is False


def test_initial_collision_is_retained_as_invalid_environment(
    instance, world_factory, evt
):
    states = instance.event.initial_states.copy()
    states[1, 0] = 1
    event = replace(instance.event, initial_states=states)
    defective = replace(instance, event=event)
    defective = replace(
        defective, event=replace(event, event_id=defective.instance_hash)
    )
    result = WorldEvaluator(Idle(), "diffusion_planner", world_factory, evt)(defective)
    assert not result.failure and result.record["initial_safety_failure"]
    assert not result.record["environment_valid"]
    assert result.record["initial_ego_collision"]
    assert not result.record["collision"]
    assert result.level_score < 0
    assert result.record["physics_steps"] == 0
    env = PolicyEnvironment("diffusion_planner", [defective], world_factory)
    env.reset()
    _, _, terminated, _, info = env.step(1)
    assert terminated and not info["safety_failure"]
    assert not info["environment_valid"]


def test_initial_npc_overlap_cannot_be_an_ads_failure_or_safe_expert(
    instance, world_factory, evt
):
    from ads.common.expert import execute_candidate

    states = instance.event.initial_states.copy()
    states[1, :4] = (25, 4, 20, 0)
    states[2, :4] = (26, 4, 20, 0)
    valid = instance.event.valid.copy()
    valid[:3] = True
    event = replace(instance.event, initial_states=states, valid=valid)
    bad = replace(instance, event=event)
    bad = replace(bad, event=replace(event, event_id=bad.instance_hash))

    class NoInference:
        def predict(self, *args, **kwargs):
            pytest.fail("invalid initial environment must stop before inference")

    result = WorldEvaluator(NoInference(), "diffusion_planner", world_factory, evt)(bad)
    assert result.record["initial_npc_collision"]
    assert result.record["physics_steps"] == 0
    assert not result.failure and not result.record["collision"]
    assert result.score < 0 and result.level_score < 0
    teacher = execute_candidate(bad, world_factory, coarse_candidates(event)[0])
    assert not teacher.success and not len(teacher.controls)
    final = replace(bad, purpose="final_test")
    with pytest.raises(ValueError, match="final-test"):
        execute_candidate(final, world_factory, coarse_candidates(event)[0])
    evaluated = execute_candidate(
        final, world_factory, coarse_candidates(event)[0], purpose="final_test"
    )
    assert not evaluated.success and not len(evaluated.controls)


def test_causal_encoders_and_native_action_spaces(instance, world_factory):
    from ads import POLICY_SUFFIX

    for algorithm in POLICY_SUFFIX:
        env = PolicyEnvironment(algorithm, [instance], world_factory)
        observation, _ = env.reset()
        assert env.observation_space.contains(observation)
        if algorithm == "carl":
            check_env(env, skip_render_check=True)
        else:
            action, _ = Idle().predict(observation)
            assert env.action_space.contains(action)
            env.step(action)
            assert len(env.physics_controls) == 5
        assert not any(
            k in observation for k in ("soft_reference", "exogenous_state", "evt_score")
        )
    env = PolicyEnvironment("diffusion_planner", [instance], world_factory)
    observation, _ = env.reset()
    action, _ = Idle().predict(observation)
    env.step(action)
    assert len(env.physics_controls) == 5


def test_expert_parameter_budget_and_real_future_labels(instance, world_factory):
    coarse = coarse_candidates(instance.event)
    refined = refine_candidates(coarse[:8])
    assert len(coarse) <= 64 and len(refined) <= 64
    assert all(0 <= c.speed <= 45 and c.duration > 0 for c in coarse + refined)
    env = PolicyEnvironment("diffusion_planner", [instance], world_factory)
    observation, _ = env.reset()
    done = False
    while not done:
        action, _ = Idle().predict(observation)
        observation, _, term, trunc, _ = env.step(action)
        done = term or trunc
    samples = demonstration(
        instance, np.asarray(env.physics_states), "diffusion_planner"
    )
    assert len(samples) == 30
    assert samples[0]["target"].shape[1:] == (80, 3)
    assert samples[0]["future_valid"][0].sum() == 59
    assert not samples[0]["future_valid"][0, 59:].any()


def test_stalling_is_not_safety_failure(instance, world_factory, evt):
    states = instance.event.initial_states.copy()
    states[0, 2:] = 0
    event = replace(instance.event, initial_states=states)
    stopped = replace(instance, event=event)
    stopped = replace(stopped, event=replace(event, event_id=stopped.instance_hash))
    result = WorldEvaluator(Idle(), "diffusion_planner", world_factory, evt)(stopped)
    assert result.record["stalled"] and not result.failure


def test_ego_npc_collision_is_not_reported_as_npc_npc_collision(instance, evt):
    import torch
    from conftest import SmallWorld

    class EgoCollisionWorld(SmallWorld):
        def advance_response(self, action):
            result = super().advance_response(action)
            result["collision"][:] = True
            result["crashed"][:, :2] = True
            result["collision_pairs"] = torch.zeros((1, 7, 7), dtype=torch.bool)
            result["collision_pairs"][:, 0, 1] = True
            result["collision_pairs"][:, 1, 0] = True
            return result

    result = WorldEvaluator(
        Idle(), "diffusion_planner", lambda e: EgoCollisionWorld(), evt
    )(instance)
    assert result.failure and not result.record["npc_collision"]


@pytest.mark.parametrize(
    "phase,cooldown,entered,adopted,y,width,expected",
    [
        (0, 0, False, False, 0.0, 4.0, True),
        (3, 1, False, False, 0.0, 4.0, True),
        (3, 2, False, False, 0.0, 4.0, False),
        (2, 0, False, False, 0.0, 4.0, False),
        (0, 0, True, True, 0.0, 4.0, False),
        (0, 0, True, False, 0.0, 4.0, True),
        (0, 0, True, None, 0.0, 4.0, False),
        (None, None, False, None, 0.0, 4.0, False),
        (0, 0, False, False, 0.75, 3.5, False),
        (0, 0, False, False, 0.65, 3.5, True),
    ],
)
def test_maneuver_dependencies_follow_observed_policy_stage(
    instance, phase, cooldown, entered, adopted, y, width, expected
):
    from ads.common.evaluation import annotate_dependencies
    from hierarchical_world_model.src.scene_geometry import SceneGeometry

    result = SimpleNamespace(record={})
    event = instance.event
    geometry = SceneGeometry.straight_template(
        lane_centers_y=np.array((-4.0, 0.0, 4.0)), lane_widths=width
    )
    result.instance = SimpleNamespace(
        event=SimpleNamespace(
            exogenous_state=event.exogenous_state, valid=event.valid, geometry=geometry
        )
    )
    result.states = np.repeat(event.initial_states[None], 2, axis=0)
    result.states[:, 1, 1] = y
    result.controls = np.zeros((1, 2), np.float32)
    result.record.update(critical_slot=1, critical_frame=1, physics_steps=1)
    diagnostic = {
        "takeover_owned": np.array((True, False, False, False, False, False)),
        "takeover_started": np.array((entered, False, False, False, False, False)),
    }
    if phase is not None:
        diagnostic["input_maneuver_phase"] = np.array((phase, 0, 0, 0, 0, 0))
        diagnostic["input_maneuver_cooldown"] = np.array((cooldown, 0, 0, 0, 0, 0))
    if adopted is not None:
        diagnostic["input_maneuver_adopted"] = np.array(
            (adopted, False, False, False, False, False)
        )
    result.diagnostics = [diagnostic]
    controller = SimpleNamespace(
        driver_correction=None,
        mobil_onset_calibration={},
        mobil_parameter_variation=False,
        lane_style=object(),
    )
    annotate_dependencies(result, controller)
    response = np.zeros_like(event.exogenous_state.policy_response_innovations, bool)
    response.reshape(-1)[
        result.record["input_dependencies"]["policy_response_innovations"]
    ] = True
    assert bool(response[0, 0, 0, 0]) == expected
    assert int(response.sum()) == int(expected)
    assert result.record["maneuver_unobserved_frames"] == ([0] if phase is None else [])
    assert result.record["maneuver_unobserved_admissions"] == (
        [[0, 0]] if entered and adopted is None else []
    )
    if adopted:
        assert result.record["maneuver_adoptions"] == [[0, 0]]
        style = np.zeros_like(event.exogenous_state.maneuver_latent, bool)
        style.reshape(-1)[result.record["input_dependencies"]["maneuver_latent"]] = True
        np.testing.assert_array_equal(style[0, 0], (False, False, True, True))


# --- test_highway_environment.py ---

class FakeWorld:
    def __init__(self) -> None:
        self.reference_index = 0

    def reset(self, states, valid, reference, maps, map_valid, **kwargs):
        del valid, reference, maps, map_valid, kwargs
        self.states = torch.as_tensor(states, dtype=torch.float32).clone()
        self.reference_index = 0
        return self.observe()

    def observe(self):
        return {"agent_states": self.states, "reference_index": self.reference_index}

    def advance_response(self, ego_action):
        action = torch.as_tensor(ego_action, dtype=torch.float32)
        dt = 0.04
        self.states[:, 0, 0] += self.states[:, 0, 2] * dt
        self.states[:, 0, 1] += self.states[:, 0, 3] * dt
        self.states[:, 0, 2] += action[:, 0] * dt
        self.states[:, 0, 3] += action[:, 1] * dt
        self.states[:, 0, 4] = action[:, 0]
        self.reference_index += 1
        return {
            "collision": torch.zeros(1, dtype=torch.bool),
            "offroad": torch.zeros(1, 7, dtype=torch.bool),
        }


class NPCollisionWorld(FakeWorld):
    def advance_response(self, ego_action):
        result = super().advance_response(ego_action)
        result["collision"] = torch.ones(1, dtype=torch.bool)
        result["crashed"] = torch.tensor(
            ((False, True, True, False, False, False, False),),
            dtype=torch.bool,
        )
        return result


def _event(frames: int = 7) -> WorldEvent:
    states = np.zeros((7, 6), np.float32)
    valid = np.zeros(7, bool)
    valid[:2] = True
    states[0, :3] = (0.0, 0.0, 20.0)
    states[1, :3] = (20.0, 0.0, 18.0)
    maps = np.zeros((2, 4, 6), np.float32)
    maps[..., 0] = np.linspace(-100.0, 100.0, 4)
    maps[0, :, 1] = 0.0
    maps[1, :, 1] = 4.0
    maps[..., 2] = 1.0
    maps[..., 4] = 4.0
    return WorldEvent(
        "e0",
        "e0",
        states,
        valid,
        np.zeros((frames, 6, 2), np.float32),
        maps,
        np.ones((2, 4), bool),
        WorldExogenousState.sample(1, seed=3, response_steps=frames),
        vehicle_dimensions=np.tile(np.asarray((4.8, 1.8), np.float32), (7, 1)),
    )


def _environment(frames=7, world=FakeWorld):
    event = _event(frames)
    instance = GeneratedInstance(event, "synthetic", None, "search", {})
    instance = replace(instance, event=replace(event, event_id=instance.instance_hash))
    return PolicyEnvironment(
        "carl", [instance], lambda event: world(), random_events=False
    )


def test_ads_env_runs_five_substeps_then_exact_remainder() -> None:
    env = _environment()
    observation, info = env.reset()
    assert observation["measurements"].shape == (10,)
    assert info["event_id"] == env.instances[0].instance_hash
    _, _, terminated, truncated, info = env.step(np.array([1, 0], np.float32))
    assert not terminated and not truncated
    assert info["executed_physics_steps"] == 5
    _, _, terminated, truncated, info = env.step(np.zeros(2, np.float32))
    assert not terminated and truncated
    assert info["executed_physics_steps"] == 2
    assert info["structurally_valid_action"]


def test_ads_env_satisfies_gymnasium_contract() -> None:
    check_env(_environment(10), skip_render_check=True)


def test_npc_only_collision_is_diagnostic_not_ads_failure() -> None:
    env = _environment(5, NPCollisionWorld)
    env.reset()
    _, _, terminated, truncated, info = env.step(np.array([1, 0], np.float32))
    assert not terminated and truncated
    assert not info["collision"]
    assert info["any_vehicle_collision"]
    assert info["npc_collision"]


# --- test_holdouts_and_randomness.py ---

def test_real_history_survives_hash_and_serialization(instance, tmp_path):
    history = np.tile(instance.event.initial_states, (25, 1, 1))
    history[:, :, :2] -= (
        np.arange(24, -1, -1)[:, None, None] * 0.04 * history[:, :, 2:4]
    )
    valid = np.tile(instance.event.valid, (25, 1))
    event = replace(
        instance.event,
        initial_history=history,
        initial_history_valid=valid,
        source_event_id="natural_source",
    )
    empirical = replace(
        instance,
        event=event,
        source_kind="empirical_natural",
        source_metadata={"recording_id": 1},
    )
    empirical = replace(
        empirical, event=replace(event, event_id=empirical.instance_hash)
    )
    path = tmp_path / "empirical.npz"
    empirical.save(path)
    restored = GeneratedInstance.load(path)
    np.testing.assert_array_equal(restored.event.initial_history, history)
    np.testing.assert_array_equal(restored.event.initial_history_valid, valid)
    past, mask = sample_history(
        history[-1:], 0, initial_history=history, initial_history_valid=valid
    )
    assert mask[:, 0].sum() == 10  # .96 seconds actual past, never fabricated 2 s.
    np.testing.assert_allclose(past[-1], history[-1])
    restored.event.initial_history_valid[0, 0] = False
    with pytest.raises(ValueError, match="hash mismatch"):
        restored.validate()


def test_policy_streams_do_not_depend_on_scenario_during_search():
    one = PolicyRandomContext("diffusion_planner", instance_hash="a")
    two = PolicyRandomContext("diffusion_planner", instance_hash="b")
    assert one.identity == two.identity
    with one.step(7, use="flow_noise"):
        expected = (torch.randn(4), np.random.randn(4))
    with two.step(7, use="flow_noise"):
        actual = (torch.randn(4), np.random.randn(4))
    torch.testing.assert_close(expected[0], actual[0], rtol=0, atol=0)
    np.testing.assert_array_equal(expected[1], actual[1])
    assert one.seed_for(7, "flow_noise") != one.seed_for(7, "other_use")
    assert one.seed_for(7) != one.seed_for(8)
    final = PolicyRandomContext(
        "diffusion_planner", mode="final_test", instance_hash="a"
    )
    other = replace(final, instance_hash="b")
    train = replace(one, mode="training")
    assert len({one.identity, final.identity, other.identity, train.identity}) == 4


def test_final_lineage_is_rejected_even_if_child_changes_its_purpose(
    instance, tmp_path
):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    final = replace(instance, purpose="final_test")
    ledger.register(final, "final_test")
    child = replace(instance, purpose="repair", parent_id=instance.instance_hash)
    with pytest.raises(ValueError, match="leakage"):
        ledger.register(child, "repair")


def test_natural_flow_statistics_exclude_test_without_fitting():
    import json
    from pathlib import Path

    from normalizing_flow.highD.train import _mask_log_prob, natural_fit_population

    # Small synthetic copies of the existing schema, with extreme held-out values.
    schema = json.loads(
        Path(
            "natural_dataset/highD/prepared/scenario_conditions/dataset_schema.json"
        ).read_text()
    )
    with np.load(
        "natural_dataset/highD/prepared/scenario_conditions/dataset.npz"
    ) as source:
        arrays = {
            key: source[key][:6].copy()
            for key in (
                "features",
                "feature_valid",
                "trajectory_constraint",
                "trajectory_constraint_valid",
                "mask_pattern",
                "vehicle_dimensions",
                "slot_mask",
            )
        }
    arrays.update(
        split_index=np.array([0, 0, 1, 1, 2, 2]),
        segment_id=np.array([f"synthetic_{i}" for i in range(6)]),
    )
    original_schema = __import__("copy").deepcopy(schema)
    _, first, rows = natural_fit_population(arrays, schema)
    changed = {key: value.copy() for key, value in arrays.items()}
    changed["features"][4:] = 100000
    changed["trajectory_constraint"][4:] = 100000
    changed["mask_pattern"][4:] = 63
    changed["vehicle_dimensions"][4:] = 99
    _, second, _ = natural_fit_population(changed, schema)
    assert first["normalization"] == second["normalization"]
    assert (
        first["long_horizon_constraint"]["normalization"]
        == second["long_horizon_constraint"]["normalization"]
    )
    torch.testing.assert_close(
        _mask_log_prob(arrays, rows), _mask_log_prob(changed, rows), rtol=0, atol=0
    )
    assert schema == original_schema
    assert first["fit_event_ids"] == [
        "synthetic_0",
        "synthetic_1",
        "synthetic_2",
        "synthetic_3",
    ]


def test_modified_descendant_root_does_not_bypass_final_parent(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(replace(instance, purpose="final_test"), "final_test")
    # A new content identity and root still point at a known final-test parent.
    event = replace(instance.event, initial_states=instance.event.initial_states + 0.01)
    child = replace(
        instance,
        event=event,
        root_sample_id="changed_root",
        parent_id=instance.instance_hash,
    )
    child = replace(child, event=replace(event, event_id=child.instance_hash))
    with pytest.raises(ValueError, match="leakage"):
        ledger.register(child, "repair")


def test_generated_pools_exclude_previously_evaluated_draws(tmp_path, monkeypatch, source):
    from ads.diffusion_planner import capability_materials

    monkeypatch.setattr(capability_materials, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(capability_materials, "load_world",
                        lambda *args, **kwargs: (source.sampler, None, None, source.assets))
    register = tmp_path / "results/ads/highD/training_inputs/used_holdouts.csv"
    register.parent.mkdir(parents=True)
    fields = ("instance_id", "root", "exogenous_sha256")
    register.write_text(",".join(fields) + "\n")
    settings = {"master_seed": 42, "run_kind": "test", "runtime": {"generation_batch_size": 1}}

    def generate(directory):
        return capability_materials.generate_pool(settings, directory, name="tail", kind="tail_generated",
                                                  purpose="final_test", count=1)

    paths, _ = generate(tmp_path / "existing")
    case = GeneratedInstance.load(paths[0])
    with register.open("a", newline="") as stream:
        csv.writer(stream).writerow(("different_instance", "different_root",
                                     array_hash(case.event.exogenous_state.as_dict(), {})))
    for directory in ("new", "existing"):
        with pytest.raises(ValueError, match="Previously evaluated holdout"):
            generate(tmp_path / directory)
    assert not list((tmp_path / "new").rglob("*.npz"))


# --- test_instances.py ---

def test_complete_roundtrip_and_tamper_detection(instance, tmp_path):
    path = tmp_path / "instance.npz"
    instance.save(path)
    restored = GeneratedInstance.load(path)
    assert restored.instance_hash == instance.instance_hash
    assert restored.event.event_id == instance.event.event_id
    for name, value in instance.arrays().items():
        np.testing.assert_array_equal(value, restored.arrays()[name])
    restored.event.soft_reference[0, 0, 0] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        restored.validate()
    with pytest.raises(FileExistsError):
        instance.save(path)


def test_generation_is_independent_of_materialisation_batch_size():
    a = GeneratedSource(SmallSampler(), {}, master_seed=5, purpose="search")
    b = GeneratedSource(SmallSampler(), {}, master_seed=5, purpose="search")
    batch = a.sample(3)
    individual = [b.sample(1)[0] for _ in range(3)]
    assert [s.instance_hash for s in batch] == [s.instance_hash for s in individual]
    assert len({s.root_sample_id for s in batch}) == 3


def test_test_usage_rejected_by_identity_and_root(instance, tmp_path, world_factory):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(instance, "search")
    with pytest.raises(ValueError, match="leakage"):
        ledger.register(replace(instance, purpose="final_test"), "final_test")
    independent = GeneratedSource(
        SmallSampler(), {}, master_seed=5, purpose="final_test"
    ).sample(1)[0]
    ledger.register(independent, "final_test")
    with pytest.raises(ValueError, match="final-test"):
        ledger.register(independent, "repair")
    with pytest.raises(ValueError, match="final-test"):
        PolicyEnvironment("carl", [independent], world_factory, purpose="repair")


def test_store_deduplicates_complete_content(instance, tmp_path):
    store = InstanceStore(
        tmp_path / "store",
        purpose="repair",
        ledger=UsageLedger(tmp_path / "usage.sqlite"),
    )
    store.add(instance)
    store.add(instance)
    assert len(store) == 1
    assert store[0].instance_hash == instance.instance_hash


def test_new_generation_refills_rejected_draws_and_preserves_draw_order():
    class OutsideRoadSampler(SmallSampler):
        def compose_exogenous(self, omega):
            sampled = super().compose_exogenous(omega)
            bad = omega.c0_base_latent[:, 0] > 0
            sampled.initial_states[bad, 1, 1] = 8
            return sampled

    source = GeneratedSource(OutsideRoadSampler(), {}, master_seed=5, purpose="search")
    batch = source.sample(12)
    assert len(batch) == 12
    assert len(source.rejections) > 0
    assert source.index == 12 + len(source.rejections)
    assert all(value.event.initial_states[1, 1] == 0 for value in batch)
    independent = GeneratedSource(
        OutsideRoadSampler(), {}, master_seed=5, purpose="search"
    )
    sequential = [independent.sample(1)[0] for _ in range(12)]
    assert [value.instance_hash for value in batch] == [
        value.instance_hash for value in sequential
    ]


# --- test_physical_identity.py: Naming/padding and signed zeros do not create additional physical failures. ---

def trace(instance):
    s = np.tile(instance.event.initial_states, (20, 1, 1))
    s[:, :, :2] += np.arange(20)[:, None, None] * 0.04 * s[:, :, 2:4]
    return s, np.zeros((19, 2), np.float32)


def test_actor_slot_permutation_and_padding_do_not_multiply_failures(instance):
    s, u = trace(instance)
    permutation = np.array([0, 2, 1, 3, 4, 5, 6])
    renamed = replace(
        instance,
        event=replace(
            instance.event,
            valid=instance.event.valid[permutation],
            vehicle_dimensions=instance.event.vehicle_dimensions[permutation],
        ),
    )
    assert physical_hash(instance, s, u) == physical_hash(renamed, s[:, permutation], u)
    s[:, ~instance.event.valid] = 999
    assert physical_hash(instance, s, u) == physical_hash(renamed, s[:, permutation], u)


def test_signed_zero_is_the_same_physical_action(instance):
    s, u = trace(instance)
    assert physical_hash(instance, s, u) == physical_hash(instance, s, -u)


def test_actual_vehicle_shape_and_motion_remain_part_of_identity(instance):
    s, u = trace(instance)
    changed = s.copy()
    changed[5, 1, 0] += 0.1
    assert physical_hash(instance, s, u) != physical_hash(instance, changed, u)
    dims = instance.event.vehicle_dimensions.copy()
    dims[1, 0] += 0.2
    other = replace(instance, event=replace(instance.event, vehicle_dimensions=dims))
    assert physical_hash(instance, s, u) != physical_hash(other, s, u)


def test_near_sensitivity_is_translation_invariant_and_preserves_motion(instance):
    s, u = trace(instance)
    moved = s.copy()
    moved[:, :, :2] += np.array([128, -16])
    assert near_physical_hash(instance, s, u) == near_physical_hash(instance, moved, u)
    moved[:, 1, 0] += 3
    assert near_physical_hash(instance, s, u) != near_physical_hash(instance, moved, u)


# --- test_qualification.py ---

def test_reference_must_stay_on_road_after_legal_initialization(instance):
    plan = instance.event.soft_reference.copy()
    plan[80:, 0, 1] = 8
    event = replace(instance.event, soft_reference=plan)
    report = scenario_qualification(event)
    assert not report["qualified"]
    assert "reference_offroad" in report["reasons"]


def test_future_conflict_is_not_removed_by_scenario_admission(instance):
    event = replace(instance.event, initial_states=instance.event.initial_states.copy())
    event.initial_states[0, 2] = 30
    assert scenario_qualification(event)["qualified"]


def test_nominal_background_contact_is_rejected_before_any_ads_execution(instance):
    state = instance.event.initial_states.copy()
    state[2, 0], state[2, 2] = -20, 35
    valid = instance.event.valid.copy()
    valid[2] = True
    time = np.arange(1, 150)[:, None, None] * 0.04
    plan = state[None, 1:, :2] + time * state[None, 1:, 2:4]
    event = replace(
        instance.event,
        initial_states=state,
        valid=valid,
        soft_reference=plan.astype(np.float32),
    )
    report = scenario_qualification(event)
    assert report["reasons"] == ["nominal_tracking_npc_overlap"]
    assert report["nominal_tracking_min_pair_separation_m"] <= 0


def test_reference_acceleration_cannot_exceed_execution_support(instance):
    plan = instance.event.soft_reference.copy()
    time = np.arange(1, 150) * 0.04
    plan[:, 0, 0] += 10 * time**2
    report = scenario_qualification(replace(instance.event, soft_reference=plan))
    assert "reference_acceleration" in report["reasons"]


def test_legal_reference_is_rejected_when_ordinary_tracking_crosses_road(instance):
    state = instance.event.initial_states.copy()
    state[1, 1], state[1, 3] = 5.08, 0.1
    plan = instance.event.soft_reference.copy()
    plan[:, 0, 1] = 5.08
    event = replace(instance.event, initial_states=state, soft_reference=plan)
    report = scenario_qualification(event)
    assert report["reasons"] == ["nominal_tracking_offroad"]
    assert report["nominal_tracking_min_clearance_m"] < 0


def test_world_rejects_a_generated_sample_that_failed_reference_qualification():
    from types import SimpleNamespace

    import pytest

    from hierarchical_world_model.src.composition import HierarchicalWorldSampler
    from hierarchical_world_model.src.scene_geometry import InvalidScene

    sampler = HierarchicalWorldSampler.__new__(HierarchicalWorldSampler)
    sample = SimpleNamespace(qualification=[{"qualified": False}])
    with pytest.raises(InvalidScene, match="cannot enter execution"):
        sampler.create_world(sample)


def test_frozen_execution_resolves_the_same_calibration_through_storage_links(
    tmp_path, monkeypatch
):
    from hierarchical_world_model.src import shared_evaluation

    link = tmp_path / "driver_data"
    link.symlink_to(
        shared_evaluation.DRIVER_DATA_DIR.resolve(), target_is_directory=True
    )
    monkeypatch.setattr(shared_evaluation, "DRIVER_DATA_DIR", link)
    population, fit = shared_evaluation.load_shared_components()
    assert population["log_mean"].shape == (5,)
    assert fit["data_protocol"] == "highd_raw_drivers"


def test_unqualified_mutation_does_not_get_replaced_by_a_new_prior():
    from conftest import SmallSampler

    class ConditionalSampler(SmallSampler):
        def compose_exogenous(self, omega):
            sample = super().compose_exogenous(omega)
            sample.soft_plan[omega.k_base_latent[:, 0] > 0, 70:, 0, 1] = 8
            return sample

    source = GeneratedSource(ConditionalSampler(), {}, master_seed=5, purpose="search")
    parent = source.sample(1)[0]
    omega = parent.event.exogenous_state
    values = omega.as_dict()
    values["k_base_latent"][0, 0] = 1
    before = source.index
    assert (
        source.mutation(parent, omega.replace_arrays(values), "k_base_latent") is None
    )
    assert source.index == before
    assert source.rejections[-1]["parent_id"] == parent.instance_hash


def test_ego_success_does_not_qualify_background_offroad_correction(instance):
    states = np.repeat(instance.event.initial_states[None], 150, axis=0)
    states[:, :, 0] += np.arange(150)[:, None] * 0.8
    states[100:, 1, 1] = 8
    report = execution_qualification(instance.event, states)
    assert not report["qualified"]
    assert "npc_offroad" in report["reasons"]


def test_retention_uses_saved_background_flags_even_when_state_geometry_passes(
    instance, tmp_path
):
    from ads.diffusion_planner.capability_materials import qualified

    path = tmp_path / "input.npz"
    instance.save(path)
    states = np.repeat(instance.event.initial_states[None], 150, axis=0)
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    offroad = np.zeros((149, 7), bool)
    offroad[100, 1] = True
    trace = tmp_path / "trajectory.npz"
    np.savez_compressed(trace, states=states, diagnostic_offroad=offroad)
    entry = {
        "instance_path": str(path),
        "trajectory": str(trace),
        "record": {"safety_failure": False, "stalled": False, "npc_collision": False},
    }
    assert not qualified(entry)
    assert entry["traffic_qualification"]["reasons"] == ["recorded_offroad"]


def test_safe_geometry_cannot_qualify_retention_with_missing_backend_flags(
    instance, tmp_path
):
    from ads.diffusion_planner.capability_materials import qualified

    path = tmp_path / "input.npz"
    instance.save(path)
    states = np.repeat(instance.event.initial_states[None], 150, axis=0)
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    trace = tmp_path / "trajectory.npz"
    np.savez_compressed(trace, states=states, controls=np.zeros((149, 2)))
    entry = {
        "instance_path": str(path),
        "trajectory": str(trace),
        "record": {"safety_failure": False, "stalled": False, "npc_collision": False},
    }
    assert not qualified(entry)
    assert entry["traffic_qualification"]["reasons"] == [
        "missing_execution_diagnostics"
    ]


def test_final_evaluation_preserves_failed_execution_and_background_diagnostics(
    instance, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from ads.common import batch_evaluation

    path = tmp_path / "input.npz"
    instance.save(path)
    (tmp_path / "final").mkdir()
    states = np.repeat(instance.event.initial_states[None], 2, axis=0)
    diagnostic = {
        "crashed": np.array([True, False, False, False, False, False, False]),
        "offroad": np.zeros(7, bool),
    }
    monkeypatch.setattr(batch_evaluation, "_policy_hash", "test_policy", raising=False)
    monkeypatch.setattr(
        batch_evaluation,
        "_evaluator",
        lambda value: SimpleNamespace(
            record={"instance_hash": value.instance_hash, "collision": True},
            states=states,
            controls=np.zeros((1, 2)),
            diagnostics=[diagnostic],
        ),
        raising=False,
    )
    entry = batch_evaluation.execute((path, tmp_path / "final", True))
    with np.load(entry["trajectory"], allow_pickle=False) as data:
        assert len(data["states"]) == 2
        assert data["diagnostic_crashed"][0, 0]
    assert not entry["traffic_qualification"]["qualified"]


# --- test_rss_audit.py: Fixed RSS values, role identity, temporal onset and finite-history limits. ---

def states(frames=70):
    s = np.zeros((frames, 7, 6), np.float64)
    s[:, :2, 2] = 20
    valid = np.zeros(7, bool)
    valid[:2] = True
    return s, valid, np.tile([4.8, 1.8], (7, 1))


def test_nine_documented_defaults_are_fixed():
    assert list(asdict(DEFAULTS).values()) == [
        1.0,
        2.0,
        3.5,
        4.0,
        8.0,
        3.0,
        0.8,
        0.2,
        0.1,
    ]


def test_stated_braking_closed_form_and_identity_asymmetry():
    assert safe_longitudinal_distance(20, 20, 0) == 65.78125
    assert safe_longitudinal_distance(20, 20, 1) == 113.125
    assert safe_longitudinal_distance(0, 100, 0) == 0
    assert safe_lateral_distance(0, 0, 0, 1) == pytest.approx(0.725)
    assert safe_lateral_distance(0, 0, 1, 2) == pytest.approx(1.1)
    assert safe_lateral_distance(1, -1, 0, 1) == 0.1


def test_longitudinal_distance_agrees_with_integrated_speed_profiles():
    # Independent numerical integration checks units, response identity and
    # braking signs rather than reusing the closed-form implementation.
    rng = np.random.default_rng(20260926)
    for actor in (0, 1):
        rho = 1 if actor == 0 else 2
        for rear, front in rng.uniform(0, 45, (12, 2)):
            step = 0.0005
            stop = rho + (rear + 3.5 * rho) / 4
            t = np.arange(0, max(stop, front / 8) + step, step)
            rear_v = np.where(
                t < rho, rear + 3.5 * t, np.maximum(0, rear + 3.5 * rho - 4 * (t - rho))
            )
            front_v = np.maximum(0, front - 8 * t)
            expected = max(0, float(np.trapz(rear_v - front_v, t)))
            assert safe_longitudinal_distance(rear, front, actor) == pytest.approx(
                expected, abs=0.001
            )


def test_safe_distance_equality_is_unsafe_like_intel_reference():
    s, _, dims = states(1)
    dims[:, 0] = 4.0
    s[0, 1, 0] = 65.78125 + 4.0
    r = pair_state(s[0], dims, 0, 1)
    assert r["longitudinal_gap_m"] == 65.78125
    assert not r["longitudinal_safe"]
    assert r["dangerous"]


@pytest.mark.parametrize("follower", [0, 1])
def test_response_deadline_uses_actor_identity_not_argument_or_front_order(follower):
    s, valid, dims = states()
    leader = 1 - follower
    s[0, leader, 0] = 1000
    s[1:, leader, 0] = 25
    result = audit(s, valid, dims)
    episode = result["pairs"][0]["episodes"][0]
    assert not episode["left_censored"]
    assert episode["longitudinal_required"]
    assert not episode["lateral_required"]
    deadline = 1.04 if follower == 0 else 2.04
    assert episode["response_deadlines_s"][str(follower)] == deadline
    checks = [x for x in result["response_checks"] if x["actor"] == follower]
    assert all(not x["violation"] for x in checks if not x["after_response"])
    assert all(x["violation"] for x in checks if x["after_response"])
    assert min(
        x["interval_start_s"] for x in checks if x["violation"]
    ) == pytest.approx(deadline)
    json.dumps(result, allow_nan=False)


def test_cold_danger_has_actions_but_no_fabricated_history_or_blame():
    s, valid, dims = states()
    s[:, 1, 0] = 25
    result = audit(s, valid, dims)
    assert result["summary"]["left_censored_episodes"] == 1
    assert result["summary"]["graded_response_intervals"] == 0
    assert result["pairs"][0]["episodes"][0]["response_deadlines_s"] is None
    assert result["pairs"][0]["samples"][0]["observed_accelerations_mps2"]
    assert not result["collision_responsibility_assigned"]


def test_laterally_entered_danger_requires_lateral_not_longitudinal_response():
    s, valid, dims = states()
    s[:, 1, 0] = 10  # longitudinally unsafe throughout
    s[0, 1, 1] = 10
    s[1:, 1, 1] = 2
    result = audit(s, valid, dims)
    episode = result["pairs"][0]["episodes"][0]
    assert episode["lateral_required"] and not episode["longitudinal_required"]
    assert {c["axis"] for c in result["response_checks"]} == {"lateral"}
    assert result["summary"]["censored_mu_response_intervals"] >= 1
    assert result["summary"]["response_violations"] == 0


def test_stop_does_not_require_negative_acceleration_after_velocity_is_zero():
    s, valid, dims = states()
    s[0, 1, 0], s[1:, 1, 0] = 1000, 25
    s[27:, 0, 2] = 0
    result = audit(s, valid, dims)
    checks = [
        c for c in result["response_checks"] if c["actor"] == 0 and c["after_response"]
    ]
    assert checks and not any(c["violation"] for c in checks)


def test_mu_velocity_distinguishes_return_exit_and_finite_future_censoring():
    values, status = mu_lateral_velocity([0, 0.02, -0.01, -0.02])
    assert values[0] == 0 and status[0] == "observed_return"
    values, status = mu_lateral_velocity(np.arange(10) * 0.04)
    assert values[0] == pytest.approx(1.0)
    assert status[0] == "observed_margin_exit"
    assert values[-1] is None
    values, status = mu_lateral_velocity([0, 0.001, 0.002])
    assert values[0] is None and status[0] == "finite_future_censored"


def test_opposite_direction_is_unknown_not_reported_compliant():
    s, valid, dims = states()
    s[:, 1, 2] = -10
    result = audit(s, valid, dims)
    assert not result["response_checks"]
    assert all(not x["applicable"] for x in result["pairs"][0]["samples"])


# --- test_world_loading.py: Check real distribution loading, including the fitted natural Flow asset. ---

def test_generated_road_admission_runs_before_diffusion(monkeypatch):
    from hierarchical_world_model.src import composition

    states = np.zeros((7, 6), np.float32)
    states[0, 2] = 20
    states[1, :4] = (30, 6, 20, 0)
    sampler = object.__new__(HierarchicalWorldSampler)
    sampler.flow_schema = sampler.diffusion_contract = {}
    sampler.generated_road = {"lane_centers_m": [-4, 0, 4], "lane_width_m": 4}
    monkeypatch.setattr(
        composition,
        "prepare_flow_condition",
        lambda *args, **kwargs: {"c0_states": states},
    )
    scenario = SimpleNamespace(
        c0=np.zeros((1, 26)),
        slot_mask=np.array([[1, 0, 0, 0, 0, 0]], bool),
        vehicle_dimensions=np.tile([4.8, 1.8], (1, 7, 1)),
    )
    with pytest.raises(ValueError, match="generated initial environment is invalid"):
        sampler._compose(scenario, scenario_seed=1, motion_seed=1)


@pytest.mark.parametrize("distribution", ["tail_generated", "natural_generated"])
def test_registered_generator_loads_its_declared_population(distribution):
    settings = yaml.safe_load(
        (REPO_ROOT / "ads/configs/highd.yaml").read_text()
    )
    if (
        distribution == "natural_generated"
        and not (REPO_ROOT / settings["evaluation"]["natural_flow_checkpoint"]).exists()
    ):
        pytest.skip("natural Flow is fitted by the formal experiment stage")
    settings["runtime"]["device"] = "cpu"
    sampler, _, _, assets = load_world(settings, distribution=distribution)
    assert sampler.flow.training is False
    assert len(assets["flow_checkpoint"]) == 64


def test_natural_checkpoint_cannot_silently_replace_tail_flow():
    checkpoint = REPO_ROOT / "results/normalizing_flow/highD/natural/checkpoints/scenario_flow.pt"
    if not checkpoint.exists():
        pytest.skip("natural Flow has not been fitted")
    with pytest.raises(ValueError, match="evt_tail Flow checkpoint"):
        HierarchicalWorldSampler(
            flow_checkpoint=checkpoint,
            diffusion_checkpoint=Path("unused"),
            diffusion_contract=Path("unused"),
            repo_root=REPO_ROOT,
        )


# --- test_common_nuplan ---


@pytest.fixture(params=NATIVE_PLANNERS)
def planner(request):
    torch.set_num_threads(1)
    device = "cpu"
    policy = load_policy(request.param, official_path(request.param), device=device)
    yield policy
    del policy
    gc.collect()
    torch.cuda.empty_cache()


def test_history_is_causal_and_interpolates_25_to_10_hz():
    states = np.zeros((101, 7, 6))
    states[:, :, 0] = np.arange(101)[:, None] * 0.4
    history, valid = sample_history(states, 5)
    np.testing.assert_array_equal(np.flatnonzero(valid[:, 0]), [18, 19, 20])
    np.testing.assert_allclose(history[valid[:, 0], 0, 0], [0, 1, 2])
    changed = states.copy()
    changed[6:] = 999
    np.testing.assert_array_equal(sample_history(changed, 5)[0], history)


def test_official_weights_inference_export_and_reload(
    planner, instance, world_factory, tmp_path
):
    env = PolicyEnvironment(planner.algorithm, [instance], world_factory)
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    context = PolicyRandomContext(planner.algorithm)
    planner.reset(context)
    first, _ = planner.predict(observation)
    assert first.shape == (80, 3) and np.isfinite(first).all()
    export = tmp_path / "native.pth"
    with pytest.raises(ValueError, match="official artifacts"):
        planner.export_native(
            official_path(planner.algorithm).with_name("repaired.pth")
        )
    planner.export_native(export)
    restored = type(planner).load(export, device=planner.device)
    assert len(planner.network.state_dict()) == 276
    for key, value in planner.network.state_dict().items():
        torch.testing.assert_close(
            value, restored.network.state_dict()[key], rtol=0, atol=0
        )
    restored.reset(context)
    second, _ = restored.predict(observation)
    np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)
    env.step(first)
    assert len(env.physics_controls) == 5
    del restored


def test_masks_apply_to_native_training_inputs_and_objectives(planner, instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    samples = demonstration(instance, states, planner.algorithm)[:1]
    assert samples[0]["future_valid"][0].sum() == 59
    assert not samples[0]["future_valid"][:, 59:].any()
    changed = deepcopy(samples)
    changed[0]["target"][:, 59:] = 100000
    planner.network.train()
    with torch.no_grad():
        torch.manual_seed(23)
        first = OBJECTIVES[planner.algorithm](planner, samples)
        torch.manual_seed(23)
        second = OBJECTIVES[planner.algorithm](planner, changed)
    assert torch.isfinite(first)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_full_valid_objective_matches_published_training(
    planner, instance, world_factory
):
    from ads.common.nuplan.losses import targets

    env = PolicyEnvironment(planner.algorithm, [instance], world_factory)
    observation, _ = env.reset()
    count = len(observation.get("slots", [0, 1]))
    count = max(count, 2)
    target = np.zeros((count, 80, 3), np.float32)
    target[0, :, 0] = np.arange(1, 81) * 0.8
    target[1:, :, 0] = 35 + np.arange(1, 81) * 0.7
    sample = {
        "features": observation["features"],
        "observation": observation,
        "target": target,
        "future_valid": np.ones((count, 80), bool),
    }
    planner.network.train()
    for module in planner.network.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    with torch.no_grad():
        torch.manual_seed(20260926)
        actual = OBJECTIVES[planner.algorithm](planner, [sample])
        torch.manual_seed(20260926)
        from ads.diffusion_planner.upstream.loss import (
            diffusion_loss_func,
        )

        value, valid = targets([sample], planner.device, 11)
        future = torch.cat(
            (value[..., :2], value[..., 2:3].cos(), value[..., 2:3].sin()), -1
        )
        future = torch.where(valid[..., None], future, 0)
        losses, _ = diffusion_loss_func(
            planner.network,
            planner.inputs([sample["features"]]),
            planner.network.sde.marginal_prob,
            (future[:, 0], future[:, 1:], ~valid[:, 1:]),
            planner.args.state_normalizer,
            {},
            planner.args.diffusion_model_type,
        )
        expected = losses["ego_planning_loss"] + losses["neighbor_prediction_loss"]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_native_supervision_has_finite_nonzero_gradients(planner, instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    sample = demonstration(instance, states, planner.algorithm)[0]
    planner.network.train()
    for module in planner.network.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    torch.manual_seed(20260926)
    # Validate differentiation without any optimizer step or checkpoint update.
    loss = OBJECTIVES[planner.algorithm](planner, [sample])
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    gradients = [p.grad for p in planner.network.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(value).all() for value in gradients)
    assert any(torch.count_nonzero(value) > 0 for value in gradients)
    planner.network.zero_grad(set_to_none=True)


@pytest.mark.parametrize("algorithm", NATIVE_PLANNERS)
def test_causal_features_ignore_soft_future(algorithm, instance, world_factory):
    env = PolicyEnvironment(algorithm, [instance], world_factory)
    observation, _ = env.reset()
    event = replace(
        instance.event, soft_reference=np.full_like(instance.event.soft_reference, 999)
    )
    env.event = event
    other, _ = build_features(
        env.causal_scene(),
        observation["history"],
        observation["history_valid"],
        algorithm=algorithm,
    )
    for key in other:
        np.testing.assert_array_equal(observation["features"][key], other[key])
    assert not observation["history_valid"][:-1].any()


def test_trajectory_tracking_immediate_speed(instance):
    controller = NuplanTrajectoryController(instance.event)
    poses = np.zeros((80, 3))
    poses[:, 0] = np.arange(1, 81) * 2.0
    controller.update_target(poses)
    np.testing.assert_allclose(
        controller.path[1], instance.event.initial_states[0, :2] + [2, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        controller.control(instance.event.initial_states[0]), [0, 0], atol=1e-5
    )
    poses[20:, 0] += 500
    controller.update_target(poses)
    np.testing.assert_allclose(
        controller.control(instance.event.initial_states[0]), [0, 0], atol=1e-5
    )


@pytest.mark.parametrize("algorithm", NATIVE_PLANNERS)
def test_missing_checkpoint_is_never_replaced_with_random_weights(algorithm, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policy(algorithm, tmp_path / "missing", device="cpu")


def test_trajectory_tracking_uses_the_world_speed_range(instance):
    states = instance.event.initial_states.copy()
    states[0, 2] = 48.8
    event = replace(instance.event, initial_states=states)
    controller = NuplanTrajectoryController(event)
    poses = np.zeros((80, 3))
    poses[:, 0] = np.arange(1, 81) * 4.88
    controller.update_target(poses)
    np.testing.assert_allclose(controller.control(states[0]), [0, 0], atol=1e-5)


@pytest.mark.parametrize("algorithm", NATIVE_PLANNERS)
def test_export_entrypoint_preserves_official_configuration(algorithm, tmp_path):
    from ads.common.nuplan.export import export_policy

    with pytest.raises(ValueError, match="official artifact directory"):
        export_policy(
            algorithm,
            tmp_path / "repair.pth",
            official_path(algorithm).with_name("repaired.pth"),
        )


@pytest.mark.parametrize("algorithm", NATIVE_PLANNERS)
def test_straight_road_continues_past_the_cached_polyline_endpoint(
    algorithm, instance, world_factory
):
    event = replace(instance.event, initial_states=instance.event.initial_states.copy())
    event.initial_states[:, 0] += 300
    moved = replace(instance, event=event)
    moved = replace(moved, event=replace(event, event_id=moved.instance_hash))
    observation, _ = PolicyEnvironment(algorithm, [moved], world_factory).reset()
    assert observation["features"]["lanes"][..., 0].max() > 50


# --- test_nuplan_prepare_data.py: HTTP range and atomic extraction checks without downloading nuPlan logs. ---

@pytest.mark.parametrize("budget_gib", [4, 8])
def test_source_pool_respects_budget_and_separates_sessions(
    tmp_path, monkeypatch, budget_gib
):
    monkeypatch.setattr(prepare_data, "WORKSPACE", tmp_path)
    manifest = tmp_path / "data/nuplan-v1.1/manifests/plan.json"
    monkeypatch.setattr(prepare_data, "MANIFEST", manifest)
    parts = ("boston", "pittsburgh", "singapore", "vegas_1")
    monkeypatch.setattr(prepare_data, "ARCHIVES", parts)
    rows = {}
    for part in parts:
        city = "las_vegas" if part == "vegas_1" else part
        rows[part] = [
            {
                "archive": part,
                "city": city,
                "session": f"{city}_{index}_vehicle",
                "log": f"{city}_{index}_vehicle_000_100",
                "bytes": (160 if index == 1 else 32) * 1024**2,
                "compressed_bytes": 8 * 1024**2,
            }
            for index in range(20)
        ]
    splitter = tmp_path / (
        "third_party/nuplan-devkit/nuplan/planning/script/config/common/splitter/nuplan.yaml"
    )
    monkeypatch.setattr(prepare_data, "SPLITTER", splitter)
    splitter.parent.mkdir(parents=True)
    splitter.write_text(
        yaml.safe_dump(
            {
                "log_splits": {
                    "train": [r["log"] for values in rows.values() for r in values],
                    "val": ["boston_0_vehicle_100_200"],
                    "test": [],
                }
            }
        )
    )

    def read_archive(part):
        return {"part": part, "city": rows[part][0]["city"]}, rows[part]

    monkeypatch.setattr(prepare_data, "read_archive", read_archive)
    plan = prepare_data.make_plan(budget_gib)
    selected = plan["logs"]
    assert plan["raw_bytes"] <= plan["raw_budget_bytes"]
    assert plan["raw_budget_bytes"] + plan["cache_and_temporary_reserve_bytes"] == (
        budget_gib * 1024**3
    )
    assert len({r["session"] for r in selected}) == len(selected)
    assert all(r["session"] != "boston_0_vehicle" for r in selected)
    for city in ("boston", "pittsburgh", "singapore", "las_vegas"):
        assert {r["purpose"] for r in selected if r["city"] == city} == {
            "replay",
            "development",
        }
    if budget_gib == 8:
        assert any(r["bytes"] > 96 * 1024**2 for r in selected)


def remote_zip(monkeypatch, *, corrupt=False, ignore_range=False):
    payload = b"selected driving log" * 400
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("log.db", payload)
        archive.writestr("unselected.db", b"x" * (2 * 1024**2))
    data = memory.getvalue()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.getinfo("log.db")
    if corrupt:
        location = data.index(payload)
        data = data[:location] + bytes([data[location] ^ 1]) + data[location + 1 :]
    calls = []

    class Response(io.BytesIO):
        def __init__(self, body, status, headers):
            super().__init__(body)
            self.status, self.headers = status, headers

    def urlopen(request, timeout):
        assert timeout > 0
        if request.get_method() == "HEAD":
            return Response(b"", 200, {"Content-Length": str(len(data)), "ETag": "zip"})
        value = request.get_header("Range")
        assert value is not None
        start, end = map(int, value.removeprefix("bytes=").split("-"))
        calls.append((start, end))
        return Response(
            data[start : end + 1],
            200 if ignore_range else 206,
            {"Content-Range": f"bytes {start}-{end}/{len(data)}"},
        )

    monkeypatch.setattr(prepare_data.urllib.request, "urlopen", urlopen)
    return payload, data, info, calls


def test_selected_member_uses_ranges_and_never_fetches_whole_archive(monkeypatch):
    payload, data, _, calls = remote_zip(monkeypatch)
    with (
        prepare_data.RangeFile("https://example.org/train.zip") as source,
        zipfile.ZipFile(source) as archive,
    ):
        assert archive.read("log.db") == payload
    assert sum(end - start + 1 for start, end in calls) < len(data) // 4


def test_server_ignoring_ranges_is_rejected(monkeypatch):
    remote_zip(monkeypatch, ignore_range=True)
    with (
        prepare_data.RangeFile("https://example.org/train.zip") as source,
        pytest.raises(ValueError, match="requested byte range"),
    ):
        zipfile.ZipFile(source)


@pytest.mark.parametrize("corrupt", [False, True])
def test_download_publishes_only_complete_verified_logs(tmp_path, monkeypatch, corrupt):
    payload, data, info, _ = remote_zip(monkeypatch, corrupt=corrupt)
    monkeypatch.setattr(prepare_data, "WORKSPACE", tmp_path)
    manifest = tmp_path / "subset.json"
    monkeypatch.setattr(prepare_data, "MANIFEST", manifest)
    (tmp_path / "data/nuplan-v1.1/splits").mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "archives": [
                    {
                        "url": "https://example.org/train.zip",
                        "bytes": len(data),
                        "etag": "zip",
                        "city": "boston",
                        "part": "boston",
                    }
                ],
                "logs": [
                    {
                        "city": "boston",
                        "purpose": "replay",
                        "archive": "boston",
                        "log": "log",
                        "member": "log.db",
                        "bytes": info.file_size,
                        "compressed_bytes": info.compress_size,
                        "crc32": info.CRC,
                    }
                ],
            }
        )
    )
    target = tmp_path / "data/nuplan-v1.1/splits/train_replay/log.db"
    if corrupt:
        with pytest.raises(zipfile.BadZipFile, match="CRC"):
            prepare_data.download()
        assert not target.exists()
    else:
        prepare_data.download()
        assert target.read_bytes() == payload
        stamp = target.stat().st_mtime_ns
        prepare_data.download()
        assert target.stat().st_mtime_ns == stamp


# --- test_nuplan_verify_data.py: Read-only database checks catch corrupt files and wrong map identifiers. ---

def make_database(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_data, "WORKSPACE", tmp_path)
    row = {"log": "example", "city": "las_vegas", "purpose": "replay"}
    path = verify_data.database_path(row)
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE log(location TEXT, map_version TEXT);
            INSERT INTO log VALUES('las_vegas','us-nv-las-vegas-strip');
            CREATE TABLE lidar_pc(token BLOB, timestamp INTEGER);
            CREATE TABLE ego_pose(token BLOB);
            INSERT INTO ego_pose VALUES(X'01');
            CREATE TABLE scenario_tag(type TEXT);
            INSERT INTO scenario_tag VALUES('following_lane_without_lead');
            CREATE TABLE scene(token BLOB);
            CREATE TABLE lidar_box(token BLOB);
            CREATE TABLE traffic_light_status(token BLOB);
            """)
        connection.executemany(
            "INSERT INTO lidar_pc VALUES(?,?)",
            [(bytes([index]), index * 5_000_000) for index in range(5)],
        )
    row.update(bytes=path.stat().st_size, crc32=zlib.crc32(path.read_bytes()))
    return row, path


def test_sqlite_readback_uses_map_version_not_generic_location(tmp_path, monkeypatch):
    row, path = make_database(tmp_path, monkeypatch)
    stamp = path.stat().st_mtime_ns
    record = verify_data.verify_database(row)
    assert record["map_name"] == "us-nv-las-vegas-strip"
    assert record["frames"] == 5
    assert record["duration_s"] == 20
    assert record["probe"] is not None
    assert len(record["sha256"]) == 64
    assert path.stat().st_mtime_ns == stamp


def test_same_size_corruption_is_rejected_before_sqlite_read(tmp_path, monkeypatch):
    row, path = make_database(tmp_path, monkeypatch)
    contents = path.read_bytes()
    path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="CRC"):
        verify_data.verify_database(row)


def test_verified_crc_does_not_replace_required_table_check(tmp_path, monkeypatch):
    row, path = make_database(tmp_path, monkeypatch)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE ego_pose")
    row.update(bytes=path.stat().st_size, crc32=zlib.crc32(path.read_bytes()))
    with pytest.raises(ValueError, match="Missing nuPlan tables"):
        verify_data.verify_database(row)
