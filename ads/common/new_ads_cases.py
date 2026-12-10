"""Freeze policy-independent natural-window admission cohorts."""

from collections import Counter
from itertools import cycle
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common.cross_domain_gate_a import initial_observed_legal, pack_recorded_reference
from hierarchical_world_model.exid_ind.curved_world import FRAMES, tangent
from process_dataset.exid_ind.curved_slots import decode_route
from tools.artifact_paths import read_experiment_json
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256

TASKS = {"inD": ("through", "left", "right"), "exiD": ("free_mainline", "merge", "exit")}


def freeze(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload and read_experiment_json(path) != payload:
            raise ValueError(f"Frozen input differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def observed_constraint(poses, speed, present, size, *, crossing):
    """Visible same-lane leader or imminent lateral conflict under current motion."""
    if len(size) <= 1:
        return np.zeros(len(speed), bool)
    front = tangent(poses[0, :, 2])
    normal = tangent(poses[0, :, 2] + np.pi / 2)
    delta = poses[1:, :, :2] - poses[0, :, :2]
    ahead = (delta * front).sum(axis=-1)
    lateral = abs((delta * normal).sum(axis=-1))
    heading = abs(wrap(poses[1:, :, 2] - poses[0, :, 2]))
    clearance = (size[0, 1] + size[1:, 1, None]) / 2 + .75
    lead = ((ahead > 0.) & (ahead < 2.2 * speed[0] + 6.) & (lateral < clearance) & (heading < .35))
    if crossing:
        velocity = speed[..., None] * tangent(poses[..., 2])
        relative = velocity[1:] - velocity[0]
        approach = -(delta * relative).sum(axis=-1)
        t = np.clip(approach / np.maximum(np.square(relative).sum(axis=-1), .001), 0., 2.)
        gap = np.linalg.norm(delta + t[..., None] * relative, axis=-1)
        lead |= ((heading >= .35) & (ahead >= -2.) & (approach > 0.) & (gap < 4.0))
        lead |= ((heading >= .35) & (ahead >= -2.) & (np.linalg.norm(delta, axis=-1) < 6.0))
    return (lead & present[1:]).any(axis=0)


def recording_candidates(observations, recording, rows):
    dataset = observations.dataset
    graph = observations.graph(recording)
    state, frenet, size, routes, activity, _ = observations.recording(recording)
    times = np.arange(FRAMES)
    for row in rows.itertuples(index=False):
        j = row.slot_index
        trajectory = state[j, 0]
        progress = float(frenet[j, 0, -1, 0] - frenet[j, 0, 0, 0])
        if progress < 0 or activity[j, 0, 1] != FRAMES - 1:
            continue
        speed = np.linalg.norm(state[j, ..., 3:5], axis=-1)
        present = (activity[j, :, :1] <= times) & (times <= activity[j, :, 1:])
        heading_change = float(wrap(trajectory[-1, 2] - trajectory[0, 2]))
        if dataset == "inD":
            task = "left" if heading_change > np.pi / 6 else "right" if heading_change < -np.pi / 6 else "through"
        else:
            route = graph.route(*decode_route(routes[j, 0]))
            lane = route.lane(frenet[j, 0, :, 0])
            roles = [graph.lanes[int(key)].role for key in dict.fromkeys(lane)]
            if roles[0] == "onramp" and roles[-1] == "through":
                task = "merge"
            elif roles[0] == "through" and roles[-1] in {"offramp", "interchange"}:
                task = "exit"
            elif (set(roles) == {"through"} and speed[0].min() >= 20. and speed[0].max() <= 43.
                  and np.ptp(frenet[j, 0, :, 1]) <= 1.5 and np.ptp(np.unwrap(trajectory[:, 2])) <= .20
                  and row.neighbor_context != "unknown_or_omitted"):
                task = "free_mainline"
            else:
                continue
        constraint = observed_constraint(state[j, ..., :3], speed, present, size[j], crossing=dataset == "inD")
        if task == "free_mainline" and constraint.any():
            continue
        if not graph.on_road(trajectory[:, :3], size[j, 0]).all():
            continue
        scene, values, coords = observations.scene(recording, j)
        reference = pack_recorded_reference(scene, values, coords)
        if not initial_observed_legal(scene, reference):
            continue
        yield {
            "instance_id": f"{dataset}:recorded:{recording:02d}:{row.ego_id}:{row.frame}",
            "recording_id": int(recording), "site_id": int(row.site_id), "variant": row.variant,
            "ego_id": int(row.ego_id), "frame": int(row.frame), "slot_index": int(j), "split": row.split,
            "task": task, "neighbor_context": row.neighbor_context, "omitted_count": int(row.omitted_count),
            "vru_omitted_context": bool(row.vru_omitted_context), "initial_speed_mps": float(speed[0, 0]),
            "recorded_constrained": bool(constraint.any()), "recorded_constraint_frames": int(constraint.sum()),
            "human_progress_m": progress, "human_mean_speed_mps": float(speed[0].mean()),
        }


def choose(rows, task, cap=32):
    groups = {}
    for row in rows:
        if row["task"] == task:
            groups.setdefault((row["site_id"], row["variant"]), []).append(row)
    for bucket in groups.values():
        bucket.sort(key=lambda row: hashlib.sha256(f"{SEED}/{row['instance_id']}".encode()).digest())
    selected = []
    for key in cycle(sorted(groups)):
        if groups[key]:
            selected.append(groups[key].pop(0))
        if len(selected) == cap or not any(groups.values()):
            break
    return selected


def calibrate(observations, destination):
    path = destination / "val_cohort.json"
    if path.exists():
        data = json.loads(path.read_text())
        if (data["windows_sha256"] != sha256(observations.run / "slots/windows.csv")
                or data["split_sha256"] != sha256(observations.run / "recording_split.json")):
            raise ValueError("Frozen Val cohort source changed")
        return data
    windows = observations.windows.query("slot_index >= 0 and not tail and split in ['train', 'val']")
    records = {"train": [], "val": []}
    for recording, rows in windows.groupby("recording_id"):
        records[rows.split.iloc[0]].extend(recording_candidates(observations, int(recording), rows))
        print(f"{observations.dataset} admission input recording {recording:02d}", flush=True)
    dataset = observations.dataset
    selected, reference, counts = [], {}, {}
    for task in TASKS[dataset]:
        validation = choose(records["val"], task)
        selected.extend(validation)
        counts[task] = dict(Counter(f"{row['site_id']}/{row['variant']}" for row in validation))
        train = [r for r in records["train"] if r["task"] == task]
        comparable = np.array([r["initial_speed_mps"] for r in train])
        unconstrained = np.array([not r["recorded_constrained"] for r in train], bool)
        eligible = [v["initial_speed_mps"] for v in validation if not v["recorded_constrained"]]
        match = np.zeros(len(train), bool)
        for speed in eligible:
            match |= abs(comparable - speed) <= (2.5 if dataset == "inD" else 4.)
        matched = [r for r, valid in zip(train, match & unconstrained, strict=True) if valid]
        metric = "human_progress_m" if dataset == "inD" else "human_mean_speed_mps"
        limits = np.percentile([r[metric] for r in matched], [10, 90]).tolist() if matched else []
        reference[task] = {"metric": metric, "windows": len(matched), "p10_p90": limits,
                           "train_ids": [r["instance_id"] for r in matched]}
    inventory = pd.DataFrame(records["val"])
    destination.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(destination / "eligible_val_inventory.csv", index=False)
    data = {
        "dataset": dataset, "seed": SEED, "cap_per_task": 32, "selection": "equalized site and variant; SHA-256 of seed and window identity",
        "eligibility": "non-tail, complete and nonnegative observed legal-route progress; all actors legal and disjoint at entry; task realized in window",
        "reference_protocol": "Train unconstrained windows in the same task within 2.5 m/s (inD) or 4 m/s (exiD) of any unconstrained sampled Val initial speed; each Train window contributes once",
        "windows_sha256": sha256(observations.run / "slots/windows.csv"),
        "split_sha256": sha256(observations.run / "recording_split.json"),
        "eligibility_source_sha256": sha256(Path(__file__)), "eligible_val_inventory_sha256": sha256(destination / "eligible_val_inventory.csv"),
        "quotas": counts, "selected": selected, "train_reference": reference,
    }
    freeze(path, data)
    return data
