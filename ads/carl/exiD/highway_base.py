"""Verify the frozen exiD CaRL Base on its recorded Val cohort."""

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import shapely
import torch

from ads.carl.exiD.ramp_cohort import TASKS, WORLD
from ads.carl.lanelet import CaRLLanelet
from ads.common.new_ads_admission import advance, assess, start_case, world_assets
from ads.common.new_ads_cases import freeze
from ads.common.randomness import PolicyRandomContext
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.geometry import corners
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.dataset_paths import ads_directory

ROOT = ads_directory("exiD", "carl")
CHECKPOINT = ROOT / "base_adaptation/base.pth"
BASE_SHA = "16c5f47aa1b9aa520ff911b1456b4a055ec89c5785581f9ba006f45d3325432a"
ADMISSION = ROOT / "base_admission"
ADAPTATION = ROOT / "base_adaptation"


def arm_weight(root, stage, arm):
    decision = root / "base_admission/base_decision.json"
    base = json.loads(decision.read_text())
    weights = resolve_artifact_path(base["frozen_base_path"], base=PROJECT_ROOT)
    if base["status"] != "base_frozen" or sha256(weights) != base["frozen_base_sha256"]:
        raise ValueError("Invalid exiD Base decision or checkpoint")
    if arm == "Base":
        return weights
    protocol = root / stage / "paired_training.json"
    result = json.loads((root / stage / arm / "receipt.json").read_text())
    path = resolve_artifact_path(result["weights"], base=PROJECT_ROOT)
    if (result["protocol_sha256"] != sha256(protocol) or result["weights_sha256"] != sha256(path) or
            json.loads(protocol.read_text())["base_sha256"] != base["frozen_base_sha256"]):
        raise ValueError("Arm differs from the frozen training protocol")
    return path


def read(path):
    return json.loads(path.read_text())


def verify_table(table, destination, expected=None):
    digest = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    original = sha256(destination)
    if digest != original or (expected is not None and original != expected):
        raise ValueError(f"Fresh execution differs from the frozen {destination.name}")


def assess_geometry(observations, cases):
    evidence = []
    for row in cases:
        scene, states, _ = observations.scene(row["recording_id"], row["slot_index"])
        poses = states[0, :, :3]
        polygons = shapely.polygons(corners(poses, scene.size[0]))
        legal = shapely.covers(scene.graph.drivable, polygons)
        stations = scene.paths[0].to_frenet(poses)[:, 0]
        curvature = np.abs(scene.paths[0].curvature(stations))
        clearances = shapely.distance(scene.graph.drivable.boundary, polygons)
        evidence.extend(
            {
                "instance_id": row["instance_id"],
                "frame": i,
                "recorded_footprint_on_road": bool(legal[i]),
                "footprint_boundary_distance_m": clearances[i],
                "route_station_m": stations[i],
                "route_curvature_abs_per_m": curvature[i],
                "recorded_heading_rad": poses[i, 2],
            }
            for i in range(len(poses))
        )
    table = pd.DataFrame(evidence)
    verify_table(table, ADMISSION / "entrance_geometry.csv")
    return [
        {
            "instance_id": key,
            "recorded_frames": len(t),
            "on_road_frames": int(t.recorded_footprint_on_road.sum()),
            "minimum_recorded_clearance_m": float(
                t.footprint_boundary_distance_m.min()
            ),
            "minimum_sampled_centerline_radius_m": float(
                1.0 / t.route_curvature_abs_per_m.max()
            ),
        }
        for key, t in table.groupby("instance_id")
    ]


def verify_admission():
    torch.set_num_threads(1)
    val = ADMISSION / "val_cohort.json"
    cohort = read(val)
    checkpoint_record = read(ADAPTATION / "reconstruction.json")["frozen_base_path"]
    checkpoint = resolve_artifact_path(checkpoint_record, base=PROJECT_ROOT)
    rows = sorted(
        cohort["selected"], key=lambda row: (row["recording_id"], row["slot_index"])
    )
    observations = Observations("exiD", WORLD)
    assets = world_assets(observations)
    if (
        Counter(r["task"] for r in rows) != dict.fromkeys(TASKS, 32)
        or len({r["instance_id"] for r in rows}) != 128
        or any(
            r["split"] != "val"
            or observations.split["recordings"][str(r["recording_id"])]["split"]
            != "val"
            for r in rows
        )
        or sha256(checkpoint) != BASE_SHA
    ):
        raise ValueError("Changed admission cohort, split or weights")
    adapter = CaRLLanelet("cuda", checkpoint=checkpoint)
    choices, frames, outcomes, audits = [], [], [], {}
    for i, row in enumerate(rows):
        case = start_case(observations, row, assets)
        context = PolicyRandomContext("carl", SEED, "development", row["instance_id"])
        if row["task"] not in audits:
            adapter.reset(case, context)
            audits[row["task"]] = adapter.attest(case.build(history=False))
        adapter.reset(case, context)
        decisions = advance(adapter, case)
        outcome, trace = assess(row, case.world, decisions, revised=True)
        outcomes.append(outcome)
        choices.extend({"instance_id": row["instance_id"], **r} for r in decisions)
        frames.extend({"instance_id": row["instance_id"], **r} for r in trace)
        if not (i + 1) % 16:
            print("CaRL Val", i + 1, "/", len(rows), flush=True)
    expected = read(ADMISSION / "registered_outcome_hashes.json")
    for name, contents in (
        ("outcomes", outcomes),
        ("decisions", choices),
        ("frames", frames),
    ):
        file = ADMISSION / f"val_{name}.csv"
        verify_table(pd.DataFrame(contents), file, expected[file.name])
    data = pd.DataFrame(outcomes)
    free = data.loc[
        (data.task == "free_mainline")
        & ~data.recorded_constrained
        & ~data.ended_before_window_without_legal_exit
        & data.world_valid_prefix
        & data.official_fallbacks.eq(0)
    ]
    limits = cohort["train_reference"]["free_mainline"]["p10_p90"]
    speed = float(free.mean_speed_mps.median())
    counts = {
        k: int(data[k].sum())
        for k in ("violation", "offroad", "collision", "official_fallbacks")
    }
    if (
        counts
        != {"violation": 9, "offroad": 7, "collision": 2, "official_fallbacks": 0}
        or round(speed, 2) != 27.29
        or not limits[0] <= speed <= limits[1]
    ):
        raise ValueError("The authorized Base's recorded Val results did not reproduce")
    curve = data[(data.task == "curved_onramp") & data.offroad]
    geometry = assess_geometry(observations, curve.to_dict("records"))
    if (
        len(curve) != 3
        or not curve.recording_id.eq(63).all()
        or not curve.site_id.eq(4).all()
    ):
        raise ValueError("Unexpected ramp failures")
    group = (
        data.groupby("task")[
            ["violation", "offroad", "collision", "official_fallbacks"]
        ]
        .sum()
        .to_dict("index")
    )
    deploy = ADMISSION / "deployment.json"
    freeze(
        deploy,
        {
            "native_direct_actions": True,
            "physics_hz": 25,
            "policy_hz": 10,
            "deployment": dict(adapter.evidence, checkpoint=checkpoint_record),
            "attestation": audits,
            "world_sha256": sha256(WORLD / "world_assets/frozen.json"),
        },
    )
    freeze(
        ADMISSION / "base_decision.json",
        {
            "dataset": "exiD",
            "model": "carl",
            "seed": SEED,
            "status": "base_frozen",
            "selected_update": 1200,
            "frozen_base_path": checkpoint_record,
            "frozen_base_sha256": BASE_SHA,
            "deployment_sha256": sha256(deploy),
            "world_sha256": sha256(WORLD / "world_assets/frozen.json"),
            "val_sha256": sha256(val),
            "by_task": group,
            "counts": counts,
            "tables_sha256": expected,
            "eligible_free_windows": len(free),
            "median_eligible_free_speed_mps": speed,
            "train_free_speed_p10_p90_mps": limits,
            "median_all_free_speed_mps": float(
                data.loc[data.task == "free_mainline", "mean_speed_mps"].median()
            ),
            "recording_geometry": geometry,
            "recorded_geometry_sha256": sha256(ADMISSION / "entrance_geometry.csv"),
            "generated_panel_evaluations_for_selection": 0,
            "test_policy_executions_for_selection": 0,
        },
    )
    print(counts, speed, geometry, flush=True)


if __name__ == "__main__":
    verify_admission()
