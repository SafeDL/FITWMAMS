"""Read back every new source-event execution and its independent EVT evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ads.common.instances import GeneratedInstance, file_hash
from process_dataset.highD.run_risk_construction import load_sources
from process_dataset.src.risk_construction import METHODS, RESULTS, write_json
from tools.artifact_paths import resolve_artifact_path


def audit():
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

    evt = json.loads((RESULTS / "evt_validation.json").read_text())
    protocol = json.loads((RESULTS / "source_protocol.json").read_text())
    freeze_path = RESULTS / "source_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    source = json.loads((RESULTS / "source_test_summary.json").read_text())
    selected_path = RESULTS / "selected_source_events.csv"
    selected = pd.read_csv(selected_path)
    outcomes = pd.read_csv(RESULTS / "source_event_outcomes.csv")
    bundle, candidates = load_sources()
    by_id = candidates.set_index("event_id")
    boot = pd.read_csv(RESULTS / "recording_bootstrap.csv")
    check(
        "production_EVT_unchanged",
        evt["production_evt_sha256"] == file_hash(ROOT / "results/evt/highD/evt_model.json"),
    )
    check(
        "ADS_weights_unchanged",
        protocol["policy_sha256"] == file_hash(Path(protocol["policy"])),
    )
    check(
        "independent_EVT_recordings",
        not set(evt["fit_recordings"]) & set(evt["heldout_recordings"]),
    )
    check(
        "200_complete_recording_bootstraps",
        len(boot) == 200
        and boot.replicate.nunique() == 200
        and all(
            len(json.loads(draw)) == len(evt["fit_recordings"])
            for draw in boot.sampled_recording_indices
        ),
    )
    check(
        "all_methods_equal_event_budget",
        selected.groupby("method").size().to_dict()
        == {method: freeze["events_per_method"] for method in METHODS},
    )
    check("source_events_heldout", set(selected.event_id) <= set(candidates.event_id))
    check(
        "one_source_per_interaction_group_per_method",
        not selected.duplicated(["method", "interaction_group"]).any(),
    )
    check(
        "selection_frozen_before_execution",
        freeze["selected_events_sha256"] == file_hash(selected_path)
        and freeze["protocol_sha256"] == file_hash(RESULTS / "source_protocol.json"),
    )
    check(
        "source_generation_ran_frozen_code",
        protocol["source_sha256"]
        == file_hash(RESULTS / "source/run_risk_construction.py")
        and protocol["analysis_source_sha256"]
        == file_hash(RESULTS / "source/risk_construction.py"),
    )
    entries, records, source_inputs = {}, {}, {}
    source_conditions_ok = histories_ok = trajectories_ok = initial_support_ok = True
    outcomes_ok = policy_ids_ok = cached_inputs_ok = starts_at_source = True
    for path_string in freeze["instance_paths"]:
        path = Path(path_string)
        instance = GeneratedInstance.load(path)
        identifier = instance.event.source_event_id
        row = by_id.loc[identifier]
        index, flow_row = int(row.sequence_row), int(row.flow_row)
        event = instance.event
        source_conditions_ok &= (
            np.array_equal(
                event.initial_states, bundle.arrays["agent_states"][index, 24]
            )
            and np.array_equal(event.valid, bundle.arrays["agent_valid"][index, 24])
            and np.array_equal(
                event.vehicle_dimensions, bundle.arrays["vehicle_dimensions"][index]
            )
            and np.array_equal(
                event.map_polylines, bundle.arrays["map_polylines"][index]
            )
            and np.array_equal(
                event.map_polyline_valid, bundle.arrays["map_polyline_valid"][index]
            )
        )
        histories_ok &= np.array_equal(
            event.initial_history, bundle.arrays["agent_states"][index, :25]
        ) and np.array_equal(
            event.initial_history_valid, bundle.arrays["agent_valid"][index, :25]
        )
        positions = event.soft_reference[np.array([49, 99, 148])]
        reconstructed = (
            (positions - event.initial_states[None, 1:, :2])
            .transpose(1, 0, 2)
            .reshape(6, 6)
        )
        expected = bundle.flow_arrays["trajectory_constraint"][flow_row]
        source_conditions_ok &= np.allclose(
            reconstructed[event.valid[1:]], expected[event.valid[1:]], atol=5e-5
        )
        initial_support_ok &= instance.source_metadata["qualification"]["qualified"]
        target = RESULTS / "execution/evaluations" / (instance.instance_hash + ".json")
        entry = json.loads(target.read_text())
        record = entry["record"]
        entries[instance.instance_hash] = target
        records[instance.instance_hash] = record
        source_inputs.setdefault(identifier, []).append(instance.instance_hash)
        policy_ids_ok &= entry["policy_sha256"] == protocol["policy_sha256"]
        cached_inputs_ok &= (
            record["instance_hash"] == instance.instance_hash
            and record["environment_valid"]
            and not record["initial_safety_failure"]
        )
        trace = resolve_artifact_path(entry["trajectory"])
        trajectories_ok &= entry["trajectory_sha256"] == file_hash(trace)
        with np.load(trace, allow_pickle=False) as data:
            starts_at_source &= np.allclose(
                data["states"][0, event.valid, :2],
                event.initial_states[event.valid, :2],
                atol=1e-5,
            )
            steps = record["physics_steps"]
            trajectories_ok &= (
                len(data["states"]) == steps + 1 and len(data["controls"]) == steps
            )
            trajectories_ok &= (
                np.isfinite(data["states"]).all()
                and np.isfinite(data["controls"]).all()
            )
            collision = bool(data["diagnostic_crashed"][:, 0].any())
            offroad = bool(data["diagnostic_offroad"][:, 0].any())
            outcomes_ok &= (
                record["collision"] == collision and record["offroad"] == offroad
            )
            outcomes_ok &= record["safety_failure"] == (collision or offroad)
    check("unmodified_source_C0_K_dimensions_and_road", source_conditions_ok)
    check("actual_past_only_no_ego_future", histories_ok)
    check("all_inputs_passed_common_physical_support", initial_support_ok)
    check("all_inputs_use_the_same_official_ADS", policy_ids_ok)
    check("no_invalid_initialization_counted_as_ADS_failure", cached_inputs_ok)
    check("all_saved_traces_complete_finite_and_hash_verified", trajectories_ok)
    check("ego_outcomes_equal_backend_trace_flags", outcomes_ok)
    check("executions_start_at_measured_source_positions", starts_at_source)
    check(
        "four_unique_rollouts_for_every_source",
        all(len(set(values)) == 4 for values in source_inputs.values()),
    )
    check(
        "shared_sources_reuse_executions",
        len(entries)
        == freeze["unique_rollout_inputs"]
        == source["unique_ads_executions"],
    )
    observed_ids = {
        path.stem
        for path in (RESULTS / "execution/evaluations").glob("*.json")
        if path.name != "summary.json"
    }
    check("no_unreported_or_missing_ADS_executions", observed_ids == set(entries))
    check(
        "freeze_precedes_every_ADS_result",
        freeze_path.stat().st_mtime_ns
        < min(path.stat().st_mtime_ns for path in entries.values()),
    )
    grouped_outcomes_ok = True
    for row in outcomes.itertuples(index=False):
        draws = [records[key] for key in source_inputs[row.event_id]]
        grouped_outcomes_ok &= row.rollouts == len(draws) == 4
        grouped_outcomes_ok &= row.failure_discovered == any(
            record["safety_failure"] for record in draws
        )
        grouped_outcomes_ok &= row.failure_rollouts == sum(
            record["safety_failure"] for record in draws
        )
    check(
        "event_level_any_failure_recomputed_from_all_four_rollouts", grouped_outcomes_ok
    )
    raw = pd.read_csv(ROOT / "results/evt/highD/natural_segments.csv")
    test = raw.loc[raw.recording_id.isin(evt["heldout_recordings"])]
    check(
        "heldout_calibration_counts_recomputed",
        all(
            int((test.event_risk > row["threshold"]).sum())
            == row["heldout_exceedances"]
            for row in evt["calibration"]
        ),
    )
    figures = [
        ROOT / "figures/evt/highD/risk_validation/evt_reliability.png",
        ROOT / "figures/evt/highD/risk_validation/joint_prior_reliability.png",
    ]
    check(
        "all_requested_figures_are_root_PNGs", all(path.is_file() for path in figures)
    )
    check(
        "no_PDF_generated",
        not list(RESULTS.rglob("*.pdf"))
        and not list((ROOT / "figures").glob("risk_construction*.pdf")),
    )
    figure_contract = json.loads((RESULTS / "reliability_figure_contract.json").read_text())
    alignments = [item["quality"]["alignment"] for item in figure_contract["figures"]]
    check(
        "rendered_panel_alignment_passed",
        all(row["auditable"] and row["verdict"] == "PASS" for row in alignments),
    )
    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "status": "passed" if not failed else "failed",
        "checks": checks,
        "failed": failed,
        "source_events_per_method": freeze["events_per_method"],
        "rollouts_per_event": 4,
        "unique_source_events": len(source_inputs),
        "unique_ADS_executions": len(entries),
        "figure_sha256": {
            str(path.relative_to(ROOT)): file_hash(path) for path in figures
        },
        "audit_source_sha256": file_hash(Path(__file__)),
        "new_world_executions": 0,
    }
    write_json(RESULTS / "audit.json", report)
    print(
        json.dumps(
            {"status": report["status"], "checks": len(checks), "failed": failed}
        )
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    audit()
