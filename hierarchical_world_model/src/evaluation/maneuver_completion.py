"""Re-score saved executions without simulation or modifying historical files."""

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tools.artifact_paths import read_artifact_json, resolve_artifact_path

from ..npc_experiments.lateral import lane_events
from .response.data import ROOT, save_json, sha

BASE = ROOT / "results/hierarchical_world_model/highD/evidence/regression"
OUT = BASE / "maneuver_completion"


@lru_cache(maxsize=1)
def old_detector():
    with zipfile.ZipFile(BASE / "source_snapshot.zip") as z:
        code = z.read("hierarchical_world_model/src/npc_experiments/lateral.py")
    namespace = {
        "__name__": "hierarchical_world_model.src.npc_experiments.original_lateral",
        "__package__": "hierarchical_world_model.src.npc_experiments",
    }
    exec(compile(code, "frozen_lateral.py", "exec"), namespace)
    return namespace["lane_events"]


def verify_inputs():
    """Verify the current input files without restoring obsolete stage archives."""
    paths = input_manifest()
    unique = {row["path"]: row["sha256"] for row in paths.values()}
    for path, digest in unique.items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Maneuver audit input changed: {path}")
    return paths


def load(path):
    with np.load(resolve_artifact_path(path)) as z:
        return {k: z[k] for k in z.files}


def classify(states, source, row, detector, legacy=False):
    actor = int(row["actor"])
    centers = np.sort(
        source["map_polylines"][source["map_polyline_valid"].any(-1), 0, 1]
    )
    log = source["agent_states"][24:]
    source_lanes = abs(log[:, actor, 1, None] - centers).argmin(-1)
    if legacy:
        hits = np.flatnonzero(np.diff(source_lanes) != 0) + 1
        hits = [
            h
            for h in hits
            if np.sign(centers[source_lanes[h]] - centers[source_lanes[h - 1]])
            == int(row["direction"])
        ]
        nearest = (
            min(hits, key=lambda h: abs(h - float(row["source_cross_index"])))
            if hits
            else None
        )
        expected = (
            (int(source_lanes[nearest - 1]), int(source_lanes[nearest]))
            if nearest is not None
            else (-1, -1)
        )
        direction = int(row["direction"])
    else:
        expected = (
            int(source_lanes[int(row["source_start_index"])]),
            int(source_lanes[int(row["source_end_index"])]),
        )
        direction = int(row["source_direction"])
    valid = (
        source["agent_valid"][24:]
        if legacy
        else np.broadcast_to(source["agent_valid"][24], states.shape[:-1])
    )
    events, _, _ = detector(states, valid, centers, source["vehicle_dimensions"])
    simulated = abs(states[:, actor, 1, None] - centers).argmin(-1)
    crossings = np.flatnonzero(np.diff(simulated) != 0) + 1
    matches = [
        e
        for e in events
        if e["vehicle"] == actor
        and e["completed"]
        and e["direction"] == direction
        and e["cross_frame"] >= max(1, int(row["source_start_index"]))
        and (int(simulated[e["cross_frame"] - 1]), int(simulated[e["cross_frame"]]))
        == expected
    ]
    actual_cross = any(
        (int(simulated[h - 1]), int(simulated[h])) == expected for h in crossings
    )
    statuses = [e["status"] for e in events if e["vehicle"] == actor]
    return {
        "completed": bool(matches),
        "strict_complete": any(e["observed_complete"] for e in matches),
        "crossed_expected": actual_cross,
        "terminal_expected": int(simulated[-1]) == expected[1],
        "expected_source_lane": expected[0],
        "expected_target_lane": expected[1],
        "statuses": ";".join(statuses),
        "crossings": len(crossings),
    }


@lru_cache(maxsize=1)
def input_manifest():
    return read_artifact_json(OUT / "input_files.json", relocate=True)


def audit_group(job):
    scope, event_id, records = job
    inputs = input_manifest()
    old = old_detector()
    if scope == "legacy_window":
        cohort = pd.read_csv(
            ROOT / "results/hierarchical_world_model/highD/evidence/reference/lane_cohort.csv"
        )
        row = cohort[cohort.event_id.eq(event_id)].iloc[0].to_dict()
        row["source_start_index"] = row["raw_start_frame"] - row["window_start_frame"]
        row["source_cross_index"] = row["raw_cross_frame"] - row["window_start_frame"]
        cache_dir = (
            ROOT
            / "natural_dataset/highD/prepared/sequence_cache"
        )
        cache = {
            k: np.load(cache_dir / (k + ".npy"), mmap_mode="r")
            for k in (
                "agent_states",
                "agent_valid",
                "map_polylines",
                "map_polyline_valid",
                "vehicle_dimensions",
            )
        }
        source = {
            k: np.asarray(cache[k][int(row["row"])])
            for k in (
                "agent_states",
                "agent_valid",
                "map_polylines",
                "map_polyline_valid",
                "vehicle_dimensions",
            )
        }
    else:
        split = records[0].get("split", "test")
        cohort = pd.read_csv(BASE / f"factual/cohort/{split}/event_inventory.csv")
        kind = "short" if scope == "new_short" else "long_log"
        row = (
            cohort[cohort.event_id.eq(event_id) & cohort.window_type.eq(kind)]
            .iloc[0]
            .to_dict()
        )
        source_key = f"source/{split}/{kind}/{event_id}"
        source = load(inputs[source_key]["path"])
    rows = []
    for record in records:
        mode, seed, ref = record["mode"], int(record["seed"]), record["reference"]
        split = record.get("split", "test")
        key = f"{scope}/{split}/{mode}/{ref}/{seed}/{event_id}"
        path = Path(inputs[key]["path"])
        digest = sha(path)
        trace = load(path)
        if scope == "legacy_window":
            trace = {
                k[len("natural_") :]: v
                for k, v in trace.items()
                if k.startswith("natural_")
            }
        states = np.concatenate((trace["initial_states"][None], trace["states"]))
        before = classify(states, source, row, old, scope == "legacy_window")
        after = classify(states, source, row, lane_events, scope == "legacy_window")
        # A failed reproduction is a real stop condition, never relabel silently.
        assert before["completed"] == bool(record["completed"]), (
            scope,
            event_id,
            mode,
            seed,
            before,
            record["completed"],
        )
        assert sha(path) == digest
        rows.append(
            {
                **record,
                **{f"old_{k}": v for k, v in before.items()},
                **{f"new_{k}": v for k, v in after.items()},
                "raw_sha256": digest,
                "raw_path": str(path),
                "label_changed": before != after,
                "completion_changed": before["completed"] != after["completed"],
            }
        )
    return rows


def run():
    destination = OUT
    destination.mkdir(parents=True, exist_ok=True)
    verify_inputs()
    original = pd.read_csv(BASE / "factual_future_only_event_runs.csv")
    original["split"] = "test"
    extra = pd.read_csv(OUT / "long_development_event_runs.csv")
    frame = pd.concat([original, extra], ignore_index=True)
    jobs = [
        (scope, eid, g.to_dict("records"))
        for (split, scope, eid), g in frame.groupby(["split", "scope", "event_id"])
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for index, result in enumerate(pool.map(audit_group, jobs, chunksize=4), 1):
            rows.extend(result)
            if index % 50 == 0:
                print("audited events", index, "/", len(jobs), flush=True)
    audited = pd.DataFrame(rows)
    assert len(audited) == len(frame), (len(audited), len(frame))
    audited.to_csv(destination / "event_labels.csv", index=False)
    audited.groupby(["split", "scope", "reference", "mode"]).agg(
        runs=("event_id", "size"),
        events=("event_id", "nunique"),
        old_completed=("old_completed", "sum"),
        new_completed=("new_completed", "sum"),
        crossed_expected=("new_crossed_expected", "sum"),
        terminal_expected=("new_terminal_expected", "sum"),
        completion_changes=("completion_changed", "sum"),
    ).reset_index().to_csv(destination / "summary.csv", index=False)
    corrected = audited[audited.split.eq("test")][
        original.columns.intersection(audited.columns)
    ].copy()
    corrected["completed"] = audited.loc[
        audited.split.eq("test"), "new_completed"
    ].to_numpy()
    corrected["strict_complete"] = audited.loc[
        audited.split.eq("test"), "new_strict_complete"
    ].to_numpy()
    corrected.to_csv(destination / "factual_corrected_event_runs.csv", index=False)
    save_json(
        destination / "verification.json",
        {
            "status": "pass",
            "runs": len(audited),
            "test_runs": len(corrected),
            "new_road_integrations": 0,
            "historical_reproduction_exact": True,
            "raw_files_unchanged": True,
            "assets_unchanged": all(
                sha(ROOT / p) == h
                for p, h in json.loads((OUT / "asset_freeze.json").read_text())[
                    "assets"
                ].items()
            ),
            "source_sha256": sha(Path(__file__)),
            "detector_sha256": sha(
                ROOT / "hierarchical_world_model/src/npc_experiments/lateral.py"
            ),
        },
    )


@lru_cache(maxsize=2)
def road_source(key):
    with np.load(
        ROOT / "natural_dataset/highD/prepared/driver_behavior/road_cohorts.npz"
    ) as z:
        return {k[len(key) + 2 :]: z[k] for k in z.files if k.startswith(key + "__")}


def audit_road(row):
    key = f"{int(row['recording']):02d}_{int(row['direction'])}"
    name = f"{row['version']}_{key}_{int(row['repeat']):02d}"
    c = road_source(key)
    raw = BASE / f"road/{row['version']}/{key}_{int(row['repeat']):02d}.npz"
    digest = sha(raw)
    trace = load(raw)
    old = old_detector()
    record = {
        k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()
    }
    record["raw_sha256"] = digest
    for label, x, valid in [
        ("model", trace["states"], trace["valid"]),
        ("real", c["states"], c["valid"]),
    ]:
        inside = (x[..., 0] >= c["bounds"][0]) & (x[..., 0] <= c["bounds"][1])
        kwargs = dict(recording=int(row["recording"]), vehicle_ids=c["vehicle_ids"])
        before = old(x, valid & inside, c["lane_centers"], c["dimensions"], **kwargs)[0]
        after = lane_events(
            x, valid & inside, c["lane_centers"], c["dimensions"], **kwargs
        )[0]
        for status in ("complete", "initial_continuation"):
            field = f"{label}_{status}_per_1000_vehicle_km"
            old_rate = (
                sum(e["status"] == status for e in before)
                / row["vehicle_km" if label == "model" else "real_vehicle_km"]
                * 1000
            )
            assert np.isclose(old_rate, row[field]), (name, field, old_rate, row[field])
            record["old_" + field] = row[field]
            record[field] = (
                sum(e["status"] == status for e in after)
                / row["vehicle_km" if label == "model" else "real_vehicle_km"]
                * 1000
            )
        record[f"{label}_completed_changes"] = sum(e["completed"] for e in after)
        if label == "model":
            model_events = [
                {
                    **event,
                    "version": row["version"],
                    "recording": int(row["recording"]),
                    "repeat": int(row["repeat"]),
                    "road_direction": int(row["direction"]),
                }
                for event in after
            ]
    assert sha(raw) == digest
    return record, model_events


def run_roads():
    frame = pd.read_csv(BASE / "road/runs.csv").sort_values(
        ["version", "recording", "direction", "repeat"]
    )
    records = []
    events = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for index, (record, run_events) in enumerate(
            pool.map(audit_road, frame.to_dict("records"), chunksize=4), 1
        ):
            records.append(record)
            events.extend(run_events)
            if index % 30 == 0:
                print("road reanalysis", index, "/", len(frame), flush=True)
    corrected = pd.DataFrame(records)
    assert len(corrected) == 576
    corrected.to_csv(OUT / "road_corrected_runs.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "road_maneuver_events.csv", index=False)
    metrics = [c for c in corrected if c.endswith("per_1000_vehicle_km")]
    corrected.groupby(["version", "recording"])[metrics].mean().reset_index().to_csv(
        OUT / "road_recording_metrics.csv", index=False
    )
    save_json(
        OUT / "road_verification.json",
        {
            "status": "pass",
            "runs": len(corrected),
            "new_road_integrations": 0,
            "historical_rates_reproduced": True,
            "raw_files_unchanged": True,
            "source_sha256": sha(Path(__file__)),
        },
    )


def collect_metrics():
    base = ROOT / "results/hierarchical_world_model/highD/evidence/regression"
    audit = OUT
    f = pd.read_csv(audit / "factual_corrected_event_runs.csv")
    summary = json.loads((base / "factual_summary.json").read_text())
    for row in summary:
        g = f[
            f.scope.eq(row["scope"])
            & f.reference.eq(row["reference"])
            & f["mode"].eq(row["mode"])
            & f.completion_evaluable.eq(True)
        ]
        row["completion_event_equal"] = float(
            g.groupby("event_id").completed.mean().mean()
        )
        row["completed_runs"] = int(g.completed.sum())
        row["evaluation_version"] = "actual_crossing_lane_identity"
    save_json(audit / "factual_corrected_summary.json", summary)
    r = pd.read_csv(audit / "road_corrected_runs.csv")
    r["completed_changes"] = r.model_completed_changes
    r.to_csv(audit / "road_corrected_runs.csv", index=False)
    oldrec = pd.read_csv(base / "road/analysis/recording_equal_metrics.csv")
    for prefix in ("model", "real"):
        for status in ("complete", "initial_continuation"):
            field = f"{prefix}_{status}_per_1000_vehicle_km"
            values = r.groupby(["version", "recording"])[field].mean()
            oldrec[field] = [
                values.loc[row.version, row.recording] for row in oldrec.itertuples()
            ]
        oldrec[f"{prefix}_completed_per_1000_vehicle_km"] = (
            oldrec[f"{prefix}_complete_per_1000_vehicle_km"]
            + oldrec[f"{prefix}_initial_continuation_per_1000_vehicle_km"]
        )
    for name, field in [
        ("initial_continuation_rate_absolute_error", "initial_continuation"),
        ("completed_rate_absolute_error", "completed"),
    ]:
        oldrec[name] = abs(
            oldrec[f"model_{field}_per_1000_vehicle_km"]
            - oldrec[f"real_{field}_per_1000_vehicle_km"]
        )
    oldrec.to_csv(audit / "road_corrected_recording_metrics.csv", index=False)
    road = json.loads((base / "road/analysis/paired_summary.json").read_text())
    fields = list(road["paired_effects"])
    road["recording_equal_means"] = [
        {"version": version, **g[fields].mean().to_dict()}
        for version, g in oldrec.groupby("version")
    ]
    old = oldrec[oldrec.version.eq("frozen")].sort_values("recording")
    new = oldrec[~oldrec.version.eq("frozen")].sort_values("recording")
    for field in fields:
        delta = new[field].to_numpy() - old[field].to_numpy()
        rng = np.random.default_rng(20261113)
        ci = np.quantile(
            delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(-1),
            [0.025, 0.975],
        )
        road["paired_effects"][field] = {
            "difference_new_minus_frozen": float(delta.mean()),
            "ci95_recording_cluster": ci.tolist(),
            "recordings": 9,
        }
    for total in road["run_totals"]:
        group = r[r.version.eq(total["version"])]
        for field in ("completed_changes", "real_completed_changes"):
            if field in total:
                total[field] = int(group[field].sum())
    road["evaluation_version"] = "actual_crossing_lane_identity"
    road["new_traffic_execution"] = False
    save_json(audit / "road_corrected_paired_summary.json", road)
    print("corrected factual and road derived tables saved")
