"""Audit existing highD populations, partitions and fitted statistics without training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from diffusion.highD.data import (
    fit_constraint_statistics,
    load_data_bundle,
    matches_dataset_contract,
    split_rows,
)
from hierarchical_world_model.src.stochastic_drivers.raw_data import recording_splits
from normalizing_flow.highD.data import evt_tail_indices, load_scenario_dataset
from normalizing_flow.highD.train import _fold_coordinates, _mask_log_prob
from process_dataset.shared.recording_split import sha256

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "natural_dataset/highD/prepared"
OUTPUT = DATA / "data_usage_audit.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def audit():
    arrays, schema = load_scenario_dataset(DATA / "scenario_conditions")
    identifiers = arrays["segment_id"].astype(str)
    tail = np.asarray(arrays["is_evt_tail"], bool)
    splits = np.asarray(arrays["split_index"])
    recordings = recording_splits()
    checks = []
    sources = []

    def check(name, passed, **details):
        checks.append({"name": name, "passed": bool(passed), **details})

    def close(left, right):
        return np.allclose(left, right, rtol=2e-6, atol=2e-6)

    evt_path = ROOT / "results/evt/highD/evt_model.json"
    evt = read_json(evt_path)
    segments = pd.read_csv(ROOT / "results/evt/highD/natural_segments.csv").set_index(
        "segment_id"
    )
    check(
        "shared_events_match_the_complete_natural_event_table",
        segments.index.is_unique
        and set(segments.index) == set(identifiers)
        and np.array_equal(
            segments.loc[identifiers, "event_risk"].to_numpy(np.float32),
            arrays["event_risk"],
        ),
    )
    check(
        "evt_calibration_uses_all_natural_events",
        np.array_equal(
            np.asarray(evt["calibration_values"], np.float32),
            np.sort(arrays["event_risk"]),
        ),
    )
    check(
        "tail_labels_use_the_frozen_threshold",
        np.array_equal(tail, arrays["event_risk"] > evt["u"]),
    )
    manifest = pd.read_csv(ROOT / "results/evt/highD/manifests/evt_tail_all.csv")
    check(
        "tail_manifest_keeps_every_tail_event_once",
        manifest.event_id.is_unique
        and set(manifest.event_id) == set(identifiers[tail]),
    )
    bank = pd.read_csv(ROOT / "results/evt/highD/event_bank/events.csv").set_index("event_id")
    check(
        "event_bank_keeps_the_same_population_labels_and_splits",
        bank.index.is_unique
        and set(bank.index) == set(identifiers)
        and np.array_equal(bank.loc[identifiers, "evt_tail"], tail)
        and np.array_equal(
            bank.loc[identifiers, "split"],
            np.asarray(("train", "val", "test"))[splits],
        ),
    )

    flow_populations = {}
    for name, rows, checkpoint, population, scope in (
        (
            "tail",
            evt_tail_indices(arrays),
            ROOT / "results/normalizing_flow/highD/checkpoints/scenario_flow.pt",
            "evt_tail",
            "all_evt_tail_events",
        ),
        (
            "natural",
            np.flatnonzero(np.isin(splits, (0, 1))),
            ROOT / "results/normalizing_flow/highD/natural/checkpoints/scenario_flow.pt",
            "natural",
            "natural_train_val",
        ),
    ):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state, saved, metrics = (
            payload["state_dict"],
            payload["schema"],
            payload["metrics"],
        )
        check(
            f"{name}_flow_fit_scope",
            metrics["population"] == population
            and metrics["fit_scope"] == scope
            and metrics["num_fit_events"] == len(rows),
        )
        check(
            f"{name}_flow_mask_and_dimension_support",
            np.array_equal(
                state["dimension_bank"].numpy(), arrays["vehicle_dimensions"][rows]
            )
            and np.array_equal(
                state["dimension_pattern"].numpy(), arrays["mask_pattern"][rows]
            )
            and close(
                state["mask_log_prob"].numpy(), _mask_log_prob(arrays, rows).numpy()
            ),
        )
        _, expected = _fold_coordinates(arrays, schema, rows)
        c0_ok = all(
            close(saved["normalization"][key], expected["normalization"][key])
            for key in ("mean", "std", "valid_train_count")
        )
        knot_ok = all(
            close(
                saved["long_horizon_constraint"]["normalization"][key],
                expected["long_horizon_constraint"]["normalization"][key],
            )
            for key in ("mean", "std", "valid_train_count")
        )
        check(
            f"{name}_flow_normalization_matches_its_fit_population", c0_ok and knot_ok
        )
        if name == "natural":
            check(
                "natural_flow_fit_identities_exclude_test_and_keep_tail",
                saved["fit_event_ids"] == identifiers[rows].tolist(),
            )
        flow_populations[name] = {
            "events": len(rows),
            "tail_events": int(tail[rows].sum()),
            "non_tail_events": int((~tail[rows]).sum()),
            "recordings": np.unique(arrays["recording_id"][rows]).astype(int).tolist(),
        }
        sources.append(checkpoint)

    config_path = ROOT / "diffusion/highD/config.yaml"
    config = yaml.safe_load(config_path.read_text())
    bundle = load_data_bundle(config, config_path.parent)
    check(
        "sequence_cache_retains_shared_risk_labels",
        np.array_equal(
            bundle.arrays["is_evt_tail"], tail[bundle.flow_row_for_sequence]
        ),
    )
    train = split_rows(bundle.arrays, "train")
    contract_path = ROOT / "results/diffusion/highD/dataset_contract.json"
    contract = read_json(contract_path)
    statistics = fit_constraint_statistics(bundle, train)
    for name, key in (
        ("c0", "c0_normalization"),
        ("constraint", "trajectory_constraint"),
        ("position_residual", "position_residual"),
    ):
        check(
            f"diffusion_{name}_statistics_use_all_train_events",
            all(
                close(contract[key][field], statistics[name][field])
                for field in ("mean", "std")
            ),
        )
    training_path = ROOT / "results/diffusion/highD/training.json"
    training = read_json(training_path)["summary"]
    sampling = training["sampling"]
    check(
        "diffusion_training_keeps_both_risk_strata",
        training["train_sequences"] == len(train)
        and sampling["unique_natural_sequences"] == len(train)
        and sampling["epoch_training_samples"] == len(train)
        and sampling["evt_tail_unique_sequences"]
        == int(bundle.arrays["is_evt_tail"][train].sum()),
    )
    diffusion_checkpoint = (
        ROOT / "results/diffusion/highD/checkpoints/best_background_diffusion.pt"
    )
    checkpoint_contract = torch.load(
        diffusion_checkpoint, map_location="cpu", weights_only=False
    )["dataset_contract"]
    check(
        "published_diffusion_uses_the_audited_contract",
        matches_dataset_contract(checkpoint_contract, contract, ROOT)
        and not contract["ego_future_in_condition"],
    )
    sources.extend((contract_path, training_path, diffusion_checkpoint))

    assets = ROOT / "results/hierarchical_world_model/highD/model_assets"
    for name, path in (
        ("raw_driver_data", DATA / "driver_behavior/manifest.json"),
        ("response_data", DATA / "driver_behavior/interaction_response/manifest.json"),
        ("published_mobil", assets / "mobil.json"),
    ):
        stored = read_json(path)
        check(
            f"{name}_uses_shared_recording_splits",
            stored["split_recordings"] == recordings,
        )
        sources.append(path)
    mobil = read_json(assets / "mobil.json")
    check(
        "npc_fit_selection_and_evaluation_roles",
        (mobil["fit_split"], mobil["selection_split"], mobil["evaluation_split"])
        == ("train", "val", "test")
        and not mobil["test_used_for_fit_or_selection"],
    )
    lane_path = assets / "lane_trajectory.json"
    lane = read_json(lane_path)
    coverage = read_json(DATA / "driver_behavior/coverage.json")
    check(
        "lane_model_uses_complete_train_behavior_events",
        sorted(lane["train_recordings"]) == recordings["train"]
        and lane["train_events"] == coverage["splits"]["train"]["complete_lane_events"]
        and not lane["test_used_for_parameter_selection"],
    )
    bridge = ROOT / "results/hierarchical_world_model/highD/bridge"
    error_path = bridge / "calibration.json"
    errors = read_json(error_path)
    check(
        "interaction_error_bank_uses_train",
        errors["fit_split"] == "train"
        and errors["split_recordings"] == recordings["train"]
        and not errors["test_used"],
    )
    correction_path = bridge / "npc_calibration.json"
    correction = read_json(correction_path)
    check(
        "npc_correction_uses_train_fit_and_val_selection",
        correction["fit_split"] == "train"
        and correction["selection_split"] == "val"
        and not correction["test_used"],
    )
    sources.extend(
        (
            lane_path,
            error_path,
            correction_path,
            evt_path,
            DATA / "scenario_conditions/dataset.npz",
            DATA / "scenario_conditions/dataset_schema.json",
        )
    )

    return {
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "scope": "Existing primary highD event, Flow, Diffusion, NPC and interaction-error assets; no fitting, generation or world execution.",
        "population": {
            "natural": len(tail),
            "tail": int(tail.sum()),
            "non_tail": int((~tail).sum()),
        },
        "split_populations": {
            name: {
                "events": int((splits == index).sum()),
                "tail": int(((splits == index) & tail).sum()),
                "non_tail": int(((splits == index) & ~tail).sum()),
            }
            for index, name in enumerate(("train", "val", "test"))
        },
        "split_recordings": recordings,
        "flow_fit_populations": flow_populations,
        "checks": checks,
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in sources
        },
        "audit_source_sha256": sha256(__file__),
        "interpretation": "Risk strata partition the natural event population; training populations may be reused across components. Full-tail fitting intentionally includes source Test events, while natural Flow excludes them. This audit checks existing statistics, identities and recorded calibration roles; it does not retrain or infer training history from neural weights.",
    }


if __name__ == "__main__":
    report = audit()
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "checks": len(report["checks"]),
                "failed": [
                    item["name"] for item in report["checks"] if not item["passed"]
                ],
                "report": str(OUTPUT),
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if report["status"] == "passed" else 1)
