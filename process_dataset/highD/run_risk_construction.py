"""Complete the independent EVT and matched source-event experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ads.common.batch_evaluation import evaluate_paths
from ads.common.instances import GeneratedInstance, file_hash, json_hash
from ads.common.randomness import named_stream
from ads.common.setup import load_world
from ads.common.world import WorldEvent
from diffusion.highD.data import (
    ANCHOR_INDEX,
    decode_residual_trajectory,
    load_data_bundle,
    prepare_external_condition,
)
from hierarchical_world_model.src.qualification import reference_qualification
from hierarchical_world_model.src.randomness import WorldExogenousState
from hierarchical_world_model.src.scene_geometry import (
    SceneGeometry,
    initial_state_geometry,
)
from process_dataset.shared.risk_construction import (
    INTERVAL_REPLICATES,
    METHODS,
    RESULTS,
    SEED,
    cluster_rate_interval,
    minimum_following_ttc,
    ranked_representatives,
    run_evt_validation,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]

TARGET_EVENTS = 200
ROLLOUTS_PER_EVENT = 4
WORKERS = 8
EXECUTION = RESULTS / "execution"
FROZEN_SOURCE = RESULTS / "source"
RISK_SOURCE = ROOT / "process_dataset/shared/risk_construction.py"
POLICY = ROOT / "ads/diffusion_planner/artifacts/model.pth"


def settings():
    value = yaml.safe_load((ROOT / "ads/configs/safety_enhanced.yaml").read_text())
    value["runtime"]["workers"] = WORKERS
    return value


def record_source(path):
    FROZEN_SOURCE.mkdir(parents=True, exist_ok=True)
    destination = FROZEN_SOURCE / path.name
    if destination.exists():
        if destination.read_bytes() != path.read_bytes():
            raise ValueError(f"Frozen risk source differs from {path.name}")
    else:
        shutil.copyfile(path, destination)


def _single_thread():
    torch.set_num_threads(1)


def _qualify(job):
    initial, valid, dimensions, geometry, soft, tracking, dynamics = job
    return reference_qualification(
        initial,
        valid,
        dimensions,
        geometry,
        soft,
        tracking_config=tracking,
        dynamics_config=dynamics,
    )


def load_sources():
    config_path = ROOT / "diffusion/highD/config.yaml"
    config = yaml.safe_load(config_path.read_text())
    bundle = load_data_bundle(config, config_path.parent)
    events = pd.read_csv(ROOT / "results/evt/highD/event_bank/events.csv")
    peaks = pd.read_csv(
        ROOT / "results/evt/highD/natural_segments.csv",
        usecols=["segment_id", "peak_instant_risk"],
    )
    events = events.loc[events.split == "test"].merge(
        peaks, left_on="event_id", right_on="segment_id", validate="one_to_one"
    )
    lookup = {
        str(value): index for index, value in enumerate(bundle.arrays["sequence_id"])
    }
    events["sequence_row"] = events.event_id.map(lookup)
    events["flow_row"] = bundle.flow_row_for_sequence[events.sequence_row.to_numpy()]
    ttcs, initial_flags = [], []
    for start in range(0, len(events), 256):
        selected = events.sequence_row.iloc[start : start + 256].to_numpy()
        ttcs.extend(
            minimum_following_ttc(
                bundle.arrays["agent_states"][selected, ANCHOR_INDEX:],
                bundle.arrays["agent_valid"][selected, ANCHOR_INDEX:],
                bundle.arrays["vehicle_dimensions"][selected],
            ).tolist()
        )
    for row in events.itertuples():
        index = row.sequence_row
        geometry = SceneGeometry.from_map_polylines(
            bundle.arrays["map_polylines"][index],
            bundle.arrays["map_polyline_valid"][index],
        )
        initial_flags.append(
            initial_state_geometry(
                bundle.arrays["agent_states"][index, ANCHOR_INDEX],
                bundle.arrays["agent_valid"][index, ANCHOR_INDEX],
                bundle.arrays["vehicle_dimensions"][index],
                geometry,
            ).tolist()
        )
    events["minimum_ttc_s"] = ttcs
    events["initial_geometry_flags"] = [json.dumps(row) for row in initial_flags]
    events["initial_legal"] = ~np.asarray(initial_flags).any(axis=1)
    return bundle, events


@torch.inference_mode()
def materialise_source(row, bundle, sampler, assets, pool):
    """Keep the measured C0, K, dimensions, road and past; sample only world noise."""
    target = EXECUTION / "generation" / f"{row.event_id}.json"
    if target.exists():
        result = json.loads(target.read_text())
        if result["assets"] != assets:
            raise ValueError("Cached source-event generation uses different assets")
        return result
    result = {
        "event_id": row.event_id,
        "recording_id": int(row.recording_id),
        "interaction_group": row.interaction_group,
        "assets": assets,
        "initial_legal": bool(row.initial_legal),
        "draws": [],
        "accepted": False,
    }
    if not row.initial_legal:
        result["reasons"] = ["source_initial_geometry"]
        write_json(target, result)
        return result
    index, flow_row = int(row.sequence_row), int(row.flow_row)
    arrays = bundle.arrays
    initial = arrays["agent_states"][index, ANCHOR_INDEX].copy()
    valid = arrays["agent_valid"][index, ANCHOR_INDEX].copy()
    dimensions = arrays["vehicle_dimensions"][index].copy()
    prepared = prepare_external_condition(
        bundle.flow_arrays["features"][flow_row],
        bundle.flow_arrays["slot_mask"][flow_row],
        bundle.flow_arrays["trajectory_constraint"][flow_row],
        flow_schema=bundle.flow_schema,
        diffusion_contract=sampler.diffusion_contract,
    )
    if not np.allclose(initial[valid, :4], prepared["c0_states"][valid, :4], atol=2e-5):
        raise ValueError("Source C0 and canonical initial states disagree")
    omega = WorldExogenousState.sample(
        ROLLOUTS_PER_EVENT, seed=named_stream("source_event_test", SEED, row.event_id)
    )
    condition = torch.as_tensor(
        np.repeat(prepared["condition"][None], ROLLOUTS_PER_EVENT, axis=0),
        device=sampler.device,
    )
    mask = torch.as_tensor(
        np.repeat(prepared["target_mask"][None], ROLLOUTS_PER_EVENT, axis=0),
        device=sampler.device,
    )
    normalized = sampler.diffusion.sample_ddim(
        condition,
        mask,
        inference_steps=sampler.ddim_steps,
        initial_noise=torch.as_tensor(omega.diffusion_noise, device=sampler.device),
    )
    soft = decode_residual_trajectory(
        normalized.cpu().numpy(),
        np.repeat(prepared["trajectory_reference"][None], ROLLOUTS_PER_EVENT, axis=0),
        np.repeat(valid[None, 1:], ROLLOUTS_PER_EVENT, axis=0),
        sampler.diffusion_contract,
    ).astype(np.float32)
    geometry = SceneGeometry.from_map_polylines(
        arrays["map_polylines"][index], arrays["map_polyline_valid"][index]
    )
    qualifications = list(
        pool.map(
            _qualify,
            [
                (
                    initial,
                    valid,
                    dimensions,
                    geometry,
                    reference,
                    sampler.tracking_config,
                    sampler.cfg,
                )
                for reference in soft
            ],
        )
    )
    result["accepted"] = all(q["qualified"] for q in qualifications)
    result["reasons"] = sorted(
        set(reason for q in qualifications for reason in q["reasons"])
    )
    for repeat, qualification in enumerate(qualifications):
        draw = {"repeat": repeat, "qualification": qualification}
        if result["accepted"]:
            event = WorldEvent(
                "",
                row.event_id,
                initial.copy(),
                valid.copy(),
                soft[repeat].copy(),
                arrays["map_polylines"][index].copy(),
                arrays["map_polyline_valid"][index].copy(),
                omega.select(slice(repeat, repeat + 1)),
                vehicle_dimensions=dimensions.copy(),
                split="test",
                initial_history=arrays["agent_states"][
                    index, : ANCHOR_INDEX + 1
                ].copy(),
                initial_history_valid=arrays["agent_valid"][
                    index, : ANCHOR_INDEX + 1
                ].copy(),
            )
            instance = GeneratedInstance(
                event,
                json_hash(
                    {"source_event": row.event_id, "repeat": repeat, "seed": SEED}
                ),
                None,
                "final_test",
                dict(assets),
                source_kind="empirical_natural",
                source_metadata={
                    "recording_id": int(row.recording_id),
                    "source_event_id": row.event_id,
                    "interaction_group": row.interaction_group,
                    "repeat": repeat,
                    "qualification": qualification,
                },
            )
            instance = replace(
                instance, event=replace(event, event_id=instance.instance_hash)
            )
            path = EXECUTION / "instances" / (instance.instance_hash + ".npz")
            if not path.exists():
                instance.save(path)
            draw.update(instance_hash=instance.instance_hash, path=str(path))
        result["draws"].append(draw)
    write_json(target, result)
    return result


def freeze_source_protocol(sampler, assets, events, u):
    protocol = {
        "seed": SEED,
        "methods": list(METHODS),
        "target_events_per_method": TARGET_EVENTS,
        "rollouts_per_event": ROLLOUTS_PER_EVENT,
        "source_split": "test",
        "recordings": sorted(events.recording_id.unique().astype(int).tolist()),
        "evt_threshold_from_non_test_recordings": float(u),
        "selection": {
            "random": "Seeded event permutation; first representative per interaction group",
            "ttc": "Ascending minimum front TTC over the same logged 150-frame window; event ID breaks ties",
            "peak": "Descending peak_instant_risk; event ID breaks ties",
            "envelope_evt": "R > independent-fit u; descending peak-plus-exposure event_risk",
        },
        "ttc": "Positive front bumper gap / closing speed >0.05 m/s; lateral footprint overlap; absent/nonclosing actors contribute infinity",
        "deduplication": "One ranked representative per canonical interaction_group, before physical qualification; identical rule for all methods",
        "physical_admission": "Unmodified source initial geometry; all four fixed Diffusion/nominal-tracking draws must pass the same frozen reference_qualification; no ADS outcome used",
        "budget": "Scan each ordered list to the same accepted event budget; cap at200; reduce all methods to available qualified tail count before any ADS execution",
        "conditioning": "Measured M,C0,K,D, source road and actual25-frame history; ego future omitted; Flow inference not used",
        "randomness": "Four draws keyed by source event identity; overlapping selections reuse exactly the same generated inputs and ADS execution",
        "outcome": "At least one ego collision or offroad in the four rollouts; all qualified executions retained, including failures and background incidents",
        "interval": "95% recording cluster percentile bootstrap; independent unit recording, source event is nested; paired recording resampling for contrasts",
        "policy": str(POLICY),
        "policy_sha256": file_hash(POLICY),
        "assets": assets,
        "ddim_steps": sampler.ddim_steps,
        "production_models_retrained": False,
        "source_sha256": file_hash(Path(__file__)),
        "analysis_source_sha256": file_hash(RISK_SOURCE),
        "evt_protocol_sha256": file_hash(RESULTS / "evt_protocol.json"),
        "sequence_manifest_sha256": file_hash(
            ROOT
            / "natural_dataset/highD/prepared/sequence_cache/manifest.json"
        ),
    }
    path = RESULTS / "source_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("The frozen source-event protocol changed")
    write_json(path, protocol)
    return protocol


def run_source_tests():
    freeze_path = RESULTS / "source_freeze.json"
    freeze = None
    if freeze_path.exists():
        protocol_path = RESULTS / "source_protocol.json"
        protocol = json.loads(protocol_path.read_text())
        freeze = json.loads(freeze_path.read_text())
        if (
            freeze["protocol_sha256"] != file_hash(protocol_path)
            or protocol["policy_sha256"] != file_hash(POLICY)
            or freeze["selected_events_sha256"]
            != file_hash(RESULTS / "selected_source_events.csv")
            or freeze["source_admission_sha256"]
            != file_hash(RESULTS / "source_admission.csv")
        ):
            raise ValueError("Frozen source-event inputs changed")
        summary_path = RESULTS / "source_test_summary.json"
        if summary_path.exists():
            report = json.loads(summary_path.read_text())
            if report["status"] == "complete":
                for key, path in (
                    ("source_sha256", Path(__file__)),
                    ("analysis_source_sha256", RISK_SOURCE),
                ):
                    if protocol[key] != file_hash(FROZEN_SOURCE / path.name):
                        raise ValueError(f"Archived risk source changed: {path.name}")
                print(
                    "Source-event experiment complete; reusing frozen evidence without new execution",
                    flush=True,
                )
                return report
        if (
            protocol["source_sha256"] != file_hash(__file__)
            or protocol["analysis_source_sha256"] != file_hash(RISK_SOURCE)
        ):
            raise ValueError("Resume source-event execution with its frozen source")

    torch.set_num_threads(1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    EXECUTION.mkdir(parents=True, exist_ok=True)
    config = settings()
    sampler, _, _, assets = load_world(config)
    assets["source_context_contract"] = json_hash(
        {
            "C0_K": "canonical measured source conditions, no Flow inference or projection",
            "history": "actual source history including initial state; no future ego",
            "road": "source recording lane geometry",
            "rollouts": ROLLOUTS_PER_EVENT,
        }
    )
    if freeze is not None:
        if protocol["assets"] != assets:
            raise ValueError("Frozen source-event execution assets changed")
        selected = pd.read_csv(RESULTS / "selected_source_events.csv")
        attempts = pd.read_csv(RESULTS / "source_admission.csv")
        cache = {
            identifier: json.loads(
                (EXECUTION / "generation" / f"{identifier}.json").read_text()
            )
            for identifier in selected.event_id.unique()
        }
        del sampler
        torch.cuda.empty_cache()
        entries = evaluate_paths(
            freeze["instance_paths"],
            POLICY,
            EXECUTION / "evaluations",
            config,
            purpose="final_test",
            workers=WORKERS,
            save_trace=True,
            ledger_path=EXECUTION / "usage.sqlite",
        )
        return summarise_source_tests(
            entries, selected, attempts, protocol, freeze, cache
        )
    bundle, events = load_sources()
    evt = json.loads((RESULTS / "evt_validation.json").read_text())
    u = evt["fit"]["u"]
    record_source(RISK_SOURCE)
    record_source(Path(__file__))
    protocol = freeze_source_protocol(sampler, assets, events, u)
    events.to_csv(RESULTS / "source_candidates.csv", index=False)
    method_order = ("envelope_evt", "random", "ttc", "peak")
    selected, attempted, cache, budget = [], [], {}, TARGET_EVENTS
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=_single_thread) as pool:
        for method in method_order:
            ranks = ranked_representatives(events, method, u=u)
            accepted = 0
            for rank, row in enumerate(ranks.itertuples(index=False)):
                if row.event_id not in cache:
                    cache[row.event_id] = materialise_source(
                        row, bundle, sampler, assets, pool
                    )
                generated = cache[row.event_id]
                attempted.append(
                    {
                        "method": method,
                        "rank": rank,
                        "event_id": row.event_id,
                        "recording_id": int(row.recording_id),
                        "interaction_group": row.interaction_group,
                        "initial_legal": bool(generated["initial_legal"]),
                        "qualified_all_four": generated["accepted"],
                        "reasons": json.dumps(generated["reasons"]),
                    }
                )
                if generated["accepted"]:
                    selected.append(
                        {
                            "method": method,
                            "event_id": row.event_id,
                            "recording_id": int(row.recording_id),
                            "interaction_group": row.interaction_group,
                            "rank": rank,
                            "event_risk": row.event_risk,
                            "peak_instant_risk": row.peak_instant_risk,
                            "minimum_ttc_s": row.minimum_ttc_s,
                        }
                    )
                    accepted += 1
                    if accepted % 25 == 0:
                        print(
                            f"Source admission {method}: {accepted}/{budget}, attempted {rank + 1}",
                            flush=True,
                        )
                if accepted == budget:
                    break
            if method == "envelope_evt":
                budget = accepted
                if not budget:
                    raise ValueError(
                        "No tail events satisfy the frozen common physical support"
                    )
            elif accepted != budget:
                raise ValueError(
                    f"{method} has only {accepted}/{budget} qualified events"
                )
    selected = pd.DataFrame(selected)
    attempts = pd.DataFrame(attempted)
    selected.to_csv(RESULTS / "selected_source_events.csv", index=False)
    attempts.to_csv(RESULTS / "source_admission.csv", index=False)
    jobs = {}
    for identifier in selected.event_id.unique():
        for draw in cache[identifier]["draws"]:
            jobs[draw["instance_hash"]] = draw["path"]
    freeze = {
        "selected_events_sha256": file_hash(RESULTS / "selected_source_events.csv"),
        "source_admission_sha256": file_hash(RESULTS / "source_admission.csv"),
        "protocol_sha256": file_hash(RESULTS / "source_protocol.json"),
        "events_per_method": budget,
        "assignments": len(selected) * ROLLOUTS_PER_EVENT,
        "unique_source_events": len(jobs) // ROLLOUTS_PER_EVENT,
        "unique_rollout_inputs": len(jobs),
        "instance_paths": sorted(jobs.values()),
        "generation_elapsed_s": time.perf_counter() - started,
        "frozen_before_ads_execution": True,
    }
    write_json(RESULTS / "source_freeze.json", freeze)
    print(
        json.dumps({k: v for k, v in freeze.items() if k != "instance_paths"}),
        flush=True,
    )
    del sampler
    torch.cuda.empty_cache()
    entries = evaluate_paths(
        sorted(jobs.values()),
        POLICY,
        EXECUTION / "evaluations",
        config,
        purpose="final_test",
        workers=WORKERS,
        save_trace=True,
        ledger_path=EXECUTION / "usage.sqlite",
    )
    return summarise_source_tests(entries, selected, attempts, protocol, freeze, cache)


def summarise_source_tests(entries, selected, attempts, protocol, freeze, cache):
    by_hash = {entry["record"]["instance_hash"]: entry for entry in entries}
    outcomes = []
    for row in selected.itertuples(index=False):
        draws = [by_hash[d["instance_hash"]] for d in cache[row.event_id]["draws"]]
        outcomes.append(
            {
                "method": row.method,
                "event_id": row.event_id,
                "recording_id": row.recording_id,
                "interaction_group": row.interaction_group,
                "rollouts": len(draws),
                "failure_discovered": any(d["record"]["safety_failure"] for d in draws),
                "collision_discovered": any(d["record"]["collision"] for d in draws),
                "failure_rollouts": sum(d["record"]["safety_failure"] for d in draws),
                "collision_rollouts": sum(d["record"]["collision"] for d in draws),
                "background_incident_rollouts": sum(
                    d["record"]["npc_collision"]
                    or any(
                        reason in ("npc_overlap", "npc_offroad")
                        for reason in d["traffic_qualification"]["reasons"]
                    )
                    for d in draws
                ),
            }
        )
    frame = pd.DataFrame(outcomes)
    frame.to_csv(RESULTS / "source_event_outcomes.csv", index=False)
    recordings = protocol["recordings"]
    table, by_recording = [], []
    for method in METHODS:
        group = frame.loc[frame.method == method]
        group_attempts = attempts.loc[attempts.method == method]
        counts = (
            group.groupby("recording_id")
            .agg(
                failures=("failure_discovered", "sum"),
                events=("failure_discovered", "size"),
            )
            .reindex(recordings, fill_value=0)
        )
        interval = cluster_rate_interval(counts.failures, counts.events)
        row = {
            "method": method,
            "events": len(group),
            "rollouts_per_event": ROLLOUTS_PER_EVENT,
            "failed_events": int(group.failure_discovered.sum()),
            "event_failure_fraction": float(group.failure_discovered.mean()),
            "event_failure_ci95_lower": interval[0],
            "event_failure_ci95_upper": interval[1],
            "cluster_interval_degenerate": bool(interval[0] == interval[1]),
            "collision_events": int(group.collision_discovered.sum()),
            "failure_rollouts": int(group.failure_rollouts.sum()),
            "background_incident_rollouts": int(
                group.background_incident_rollouts.sum()
            ),
            "attempted_source_events": len(group_attempts),
            "initial_legal_events": int(group_attempts.initial_legal.sum()),
            "initial_legal_fraction": float(group_attempts.initial_legal.mean()),
            "all_four_qualified_fraction": len(group) / len(group_attempts),
            "rejection_reasons_nonexclusive": dict(
                Counter(
                    reason
                    for reasons in group_attempts.reasons
                    for reason in json.loads(reasons)
                )
            ),
        }
        table.append(row)
        by_recording.extend(
            {
                "method": method,
                "recording_id": int(rec),
                "failures": int(item.failures),
                "events": int(item.events),
            }
            for rec, item in counts.iterrows()
        )
    pd.DataFrame(table).to_csv(RESULTS / "source_method_comparison.csv", index=False)
    pd.DataFrame(by_recording).to_csv(
        RESULTS / "source_outcomes_by_recording.csv", index=False
    )
    counts = pd.DataFrame(by_recording)
    draws = np.random.default_rng(SEED).integers(
        len(recordings), size=(INTERVAL_REPLICATES, len(recordings))
    )
    distributions = {}
    for method in METHODS:
        rows = counts.loc[counts.method == method]
        numerator, denominator = rows.failures.to_numpy(), rows.events.to_numpy()
        total = denominator[draws].sum(axis=1)
        distributions[method] = np.divide(
            numerator[draws].sum(axis=1),
            total,
            out=np.full(len(draws), np.nan),
            where=total > 0,
        )
    contrasts = []
    for baseline in METHODS[:-1]:
        difference = distributions["envelope_evt"] - distributions[baseline]
        contrasts.append(
            {
                "baseline": baseline,
                "difference_ci95": np.nanquantile(difference, (0.025, 0.975)).tolist(),
                "difference": next(
                    row["event_failure_fraction"]
                    for row in table
                    if row["method"] == "envelope_evt"
                )
                - next(
                    row["event_failure_fraction"]
                    for row in table
                    if row["method"] == baseline
                ),
            }
        )
    report = {
        "status": "complete",
        "protocol": protocol,
        "freeze": {k: v for k, v in freeze.items() if k != "instance_paths"},
        "methods": table,
        "recording_bootstrap_contrasts": contrasts,
        "unique_ads_executions": len(entries),
        "new_ads_executions": sum(not d["cache_hit"] for d in entries),
        "production_evt_unchanged": json.loads(
            (RESULTS / "evt_protocol.json").read_text()
        )["production_evt_sha256"]
        == file_hash(ROOT / "results/evt/highD/evt_model.json"),
        "policy_unchanged": protocol["policy_sha256"] == file_hash(POLICY),
        "interpretation": "Source-event discovery under measured conditions and four fixed world draws; separate from unconditional Flow-generated-instance failure rates. Cluster intervals quantify variation over the nine heldout recordings.",
    }
    write_json(RESULTS / "source_test_summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", nargs="?", choices=("evt", "source", "all"), default="all"
    )
    args = parser.parse_args()
    if args.phase in ("evt", "all"):
        path = RESULTS / "evt_validation.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous.get("bootstrap_status") == "complete":
            if (
                previous["source_segments_sha256"]
                != file_hash(ROOT / "results/evt/highD/natural_segments.csv")
                or previous["production_evt_sha256"]
                != file_hash(ROOT / "results/evt/highD/evt_model.json")
                or previous["implementation_sha256"]
                != file_hash(FROZEN_SOURCE / RISK_SOURCE.name)
            ):
                raise ValueError(
                    "The completed EVT evaluation has different inputs or implementation"
                )
            print("EVT evaluation complete; reusing frozen diagnostics", flush=True)
        else:
            record_source(RISK_SOURCE)
            run_evt_validation(workers=WORKERS)
    if args.phase in ("source", "all"):
        run_source_tests()


if __name__ == "__main__":
    main()
