"""Summarize frozen maneuver labels and saved road executions."""

import json

import numpy as np
import pandas as pd

from .response.data import ROOT, save_json

BASE = ROOT / "results/hierarchical_world_model/highD/evidence/regression"
OUT = BASE / "maneuver_completion"


def collect_metrics():
    audit = OUT
    f = pd.read_csv(audit / "factual_corrected_event_runs.csv")
    summary = json.loads((BASE / "factual_summary.json").read_text())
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
    r = pd.read_csv(audit / "road_corrected_runs.csv", float_precision="round_trip")
    r["completed_changes"] = r.model_completed_changes
    oldrec = pd.read_csv(BASE / "road/analysis/recording_equal_metrics.csv")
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
    road = json.loads((BASE / "road/analysis/paired_summary.json").read_text())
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
