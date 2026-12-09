"""Execute the bounded frozen traffic-response evidence protocol."""

import argparse
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hierarchical_world_model.src.evaluation.frozen_assets import (
    REFERENCE_ASSETS,
    verify_frozen_assets,
)
from hierarchical_world_model.src.evaluation.response.data import (
    OUT,
    prepare,
    save_json,
    sha,
)
from hierarchical_world_model.src.evaluation.response.execution import run_event


def freeze():
    assets = json.loads(REFERENCE_ASSETS.read_text())
    for name, expected in assets.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen asset changed: {name}")
    paths = list((ROOT / "HighwayEnv/highway_env").rglob("*.py")) + list(
        (ROOT / "hierarchical_world_model/src").rglob("*.py")
    )
    paths += [
        Path(__file__),
        OUT / "cohort.csv",
        OUT / "selection_protocol.json",
    ]
    source = {str(p.relative_to(ROOT)): sha(p) for p in paths if p.exists()}
    record = {
        "assets": assets,
        "sources": source,
        "baseline": "IDM population log-mean; frozen MOBIL politeness/default physical thresholds; no learned hazard or longitudinal correction; shared frozen lane-trajectory executor and limits; all random inputs zero",
        "evaluation_adapter": "Only target slot admitted; other actors exogenous; unmodified target policy computation",
        "scoring": "observed previous action and observed physical memory; persistent model style and residual",
        "randomness": "per physical event, realization and purpose; stored complete arrays; no future inputs",
    }
    destination = OUT / "execution_freeze.json"
    if destination.exists() and json.loads(destination.read_text()) != record:
        raise ValueError("Frozen evaluation changed; do not mix runs")
    save_json(destination, record)
    with zipfile.ZipFile(
        OUT / "execution_sources.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for p in paths:
            if p.exists():
                archive.write(p, str(p.relative_to(ROOT)))


def check_sources():
    cohort = pd.read_csv(OUT / "cohort.csv")
    assert not cohort.duplicated(["split", "recording", "vehicle"]).any()
    assert len(cohort[cohort.split == "test"]) <= 270
    assert len(cohort[cohort.split == "val"]) <= 12
    for r in cohort.itertuples():
        with np.load(OUT / "sources" / (r.event_id + ".npz")) as z:
            assert z["vehicle_ids"][1] == r.vehicle
            assert z["frames"][24] == r.frame
            assert z["valid"][:25, 1].all()
            assert (np.diff(z["frames"]) == 1).all()
            assert z["valid"][:, 1].all()
            assert np.isfinite(z["states"]).all()
            assert not z["valid"][:, 0].any()
    save_json(
        OUT / "source_checks.json",
        {
            "status": "pass",
            "events": len(cohort),
            "deduplicated": True,
            "source_alignment": True,
            "contiguous_target_history": True,
            "window_horizons": cohort.groupby("split")
            .future_steps.describe()
            .to_dict(),
        },
    )
    return cohort


def run(split):
    assets = json.loads(REFERENCE_ASSETS.read_text())
    verify_frozen_assets(assets)
    if split == "test":
        if not (OUT / "val_interface_checks.json").exists():
            raise ValueError("Val interface checks must pass before Test")
    cohort = check_sources()
    rows = cohort[cohort.split == split].to_dict("records")
    status_path = OUT / "execution_status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    pending = []
    for r in rows:
        path = OUT / "runs" / (r["event_id"] + ".npz")
        if r["event_id"] in statuses:
            s = statuses[r["event_id"]]
            assert s["status"] == "complete" and sha(path) == s["output_sha256"]
            assert sha(OUT / "sources" / (r["event_id"] + ".npz")) == s["source_sha256"]
        else:
            pending.append(r)
    if pending:
        freeze()
        with ProcessPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(run_event, row) for row in pending]
            for future in as_completed(jobs):
                result = future.result()
                statuses[result["event_id"]] = result
                temporary = status_path.with_suffix(".pending")
                temporary.write_text(json.dumps(statuses, indent=2) + "\n")
                temporary.replace(status_path)
                print(split, result["event_id"], round(result["elapsed_s"], 2), flush=True)
    if split == "val":
        interface_checks(rows)


def interface_checks(rows):
    results = []
    for row in rows:
        with np.load(OUT / "sources" / (row["event_id"] + ".npz")) as z:
            source = {k: z[k] for k in z.files}
        with np.load(OUT / "runs" / (row["event_id"] + ".npz")) as z:
            output = {k: z[k] for k in z.files}
        steps = len(source["states"]) - 25
        for mode, repeats in (("frozen", 32), ("idm_mobil", 1)):
            for protocol in ("observed", "rollout"):
                key = f"{mode}_{protocol}_"
                assert output[key + "actions"].shape == (repeats, steps, 2)
                assert np.isfinite(output[key + "actions"]).all()
                assert np.abs(output[key + "actions"][..., 0]).max() <= 8.0001
                assert np.abs(output[key + "actions"][..., 1]).max() <= 0.60001
                assert int(output[key + "road_steps"]) == (
                    repeats * steps if protocol == "rollout" else 0
                )
                if protocol == "observed":
                    np.testing.assert_array_equal(
                        output[key + "states"],
                        np.broadcast_to(source["states"][25:, 1], (repeats, steps, 6)),
                    )
        results.append(
            {
                "event_id": row["event_id"],
                "class": row["class"],
                "steps": steps,
                "finite_actions": True,
                "units_limits": True,
                "observed_states_exact": True,
                "road_step_counts": True,
            }
        )
    save_json(
        OUT / "val_interface_checks.json",
        {
            "status": "pass",
            "events": results,
            "future_access": "Context contains current/history only; rollout updates own history from Road.step; future neighbor poses passed only to exogenous Road step",
            "label_alignment": "current highD acceleration projected at current velocity; previous-action limit uses prior observed control in scoring",
            "baseline_deterministic": "No learned hazard, no parameter variation, zero random arrays; shared executor",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "val", "test"))
    phase = parser.parse_args().phase
    torch.set_num_threads(1)
    if phase == "prepare":
        if (OUT / "execution_freeze.json").exists():
            raise ValueError("The response cohort is frozen. Use its saved trajectories for analysis.")
        prepare()
        check_sources()
    else:
        run(phase)


if __name__ == "__main__":
    main()
