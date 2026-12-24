"""Reproduce the frozen highD tail Flow and its geometry check."""

from __future__ import annotations

import json

import numpy as np

from diffusion.highD.data import prepare_flow_condition
from normalizing_flow.highD.data import (
    dataset_dir_from_config,
    evt_tail_indices,
    load_scenario_dataset,
    output_dir_from_config,
)
from normalizing_flow.highD.metrics import physical_validity_flags
from normalizing_flow.highD.sampling import load_checkpoint_and_dataset
from normalizing_flow.highD.scenario import project_physical_c0
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import read_artifact_json, resolve_artifact_path

DIFFUSION_CONTRACT = ROOT / "results/diffusion/highD/dataset_contract.json"
GEOMETRY_RETEST = ROOT / "results/ads/highD/validation/road_geometry"


def verify_samples(model, report):
    path = resolve_artifact_path(report["generated_samples"], base=ROOT)
    audit = read_artifact_json(GEOMETRY_RETEST / "geometry.json")["flow"]
    assert sha256(path) == audit["sample_sha256"]
    count, seed = report["target_events"], report["sample_seed"]
    assert count == audit["scenes"]
    current = model.sample_scenarios(count, seed)
    repeat = model.sample_scenarios(count, seed)
    with np.load(path, allow_pickle=False) as saved, np.load(
        GEOMETRY_RETEST / "flow_conditions.npz", allow_pickle=False
    ) as retest:
        np.testing.assert_array_equal(saved["c0"], retest["original_c0"])
        projected = project_physical_c0(saved["c0"], saved["slot_mask"], saved["vehicle_dimensions"])
        np.testing.assert_array_equal(projected, retest["corrected_c0"])
        for name in ("slot_mask", "vehicle_dimensions", "trajectory_constraint_valid"):
            np.testing.assert_array_equal(getattr(current, name), saved[name])
        for name in saved.files:
            np.testing.assert_array_equal(getattr(current, name), getattr(repeat, name))
    invalid, _, _ = physical_validity_flags(current.c0, current.slot_mask, current.vehicle_dimensions)
    assert not invalid.any()


def verify(config, *, config_dir) -> None:
    dataset_dir = dataset_dir_from_config(config, config_dir)
    output = output_dir_from_config(config, config_dir)
    arrays, schema = load_scenario_dataset(dataset_dir)
    rows = evt_tail_indices(arrays)
    report = read_artifact_json(output / "reports/evaluation_summary.json")
    checkpoint = output / "checkpoints/scenario_flow.pt"
    search = read_artifact_json(ROOT / "results/ads/highD/failure_search/search_protocol.json")
    assert sha256(checkpoint) == search["world"]["flow_checkpoint"]
    model, _, _, payload = load_checkpoint_and_dataset(
        checkpoint,
        dataset_dir,
        repo_root=ROOT,
        device=report["sampling_device"],
    )
    assert len(arrays["segment_id"]) == 96_055
    assert len(rows) == 2_964
    assert arrays["features"].shape == (96_055, 26)
    assert arrays["trajectory_constraint"].shape == (96_055, 6, 6)
    assert schema["probability_factorization"] == "p(M) p(C0|M) p(K|C0,M)"
    assert payload["metrics"]["fit_scope"] == "all_evt_tail_events"
    assert payload["metrics"]["num_fit_events"] == 2_964
    assert model.dimension_bank.shape == (2_964, 7, 2)
    assert report["final_fit_events"] == report["target_events"] == 2_964
    assert report["cross_validation"]["protocol"].startswith("recording_group_5_fold")

    verify_samples(model, report)

    first = model.sample_scenarios(8, 1042)
    terms = model.log_prob(first)
    np.testing.assert_allclose(
        terms["joint_log_prob"],
        terms["mask_log_prob"] + terms["c0_log_prob"] + terms["k_log_prob"],
    )
    prepared = prepare_flow_condition(
        first,
        0,
        flow_schema=schema,
        diffusion_contract=read_artifact_json(DIFFUSION_CONTRACT),
    )
    assert prepared["condition"].shape == (68,)
    assert np.isfinite(prepared["condition"]).all()
    print(
        json.dumps(
            {
                "status": "PASS",
                "tail_events_used_for_final_fit": 2_964,
                "cross_validation_folds": 5,
                "diffusion_condition_dimensions": {"C0": 26, "M": 6, "K": 36},
                "empirical_vehicle_dimensions": 14,
                "published_sample_file_verified": True,
                "published_geometry_retest_reproduced": True,
                "current_seeded_samples_reproduced": True,
                "sampling_device": report["sampling_device"],
            },
            indent=2,
        )
    )
