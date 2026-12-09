from dataclasses import replace

import numpy as np

from ads.common.instances import GeneratedSource
from hierarchical_world_model.src.qualification import (
    execution_qualification,
    scenario_qualification,
)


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


def test_unqualified_mutation_does_not_get_replaced_by_a_new_prior(instance):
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
