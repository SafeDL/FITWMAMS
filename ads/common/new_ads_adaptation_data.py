"""Sealed, task/site-balanced non-tail Train windows for baseline adaptation."""

import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.lanelet_native import WorldInput, logged_past
from ads.common.new_ads_admission import RUNS
from ads.common.new_ads_cases import TASKS, freeze, recording_candidates
from hierarchical_world_model.exid_ind.curved_world import DT, FRAMES, occupancy_mask, tangent
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import decode_route
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD

CAP_PER_TASK_SITE = 96


def recorded_world(scene, raw):
    state = raw[:len(scene.size)].transpose(1, 0, 2).astype(np.float64)
    speed = np.linalg.norm(state[..., 3:5], axis=-1)
    earlier = np.maximum(0, np.arange(FRAMES) - 3)
    elapsed = np.maximum(np.arange(FRAMES) - earlier, 1)[:, None] * DT
    acceleration = (speed - speed[earlier]) / elapsed
    yaw_rate = wrap(state[..., 2] - state[earlier, :, 2]) / elapsed
    slip = (yaw_rate * scene.size[None, :, 0] / (2 * np.maximum(speed, .3))).clip(-.40, .40)
    steering = np.arctan(2 * np.tan(np.arcsin(slip)))
    trace = np.dstack((state[..., :3], speed, acceleration, steering))
    return SimpleNamespace(scene=scene, size=scene.size, trace=trace, present=occupancy_mask(scene), frame=0)


def priority(record, ego, frame):
    return hashlib.sha256(f"{SEED}/baseline/{record}/{ego}/{frame}".encode()).hexdigest()


def shortlist(observations, recording, rows):
    if observations.dataset == "inD":
        return rows
    graph = observations.graph(recording)
    state, frenet, _, routes, _, _ = observations.recording(recording)
    ranked = defaultdict(list)
    for row in rows.itertuples():
        slot = row.slot_index
        path = graph.route(*decode_route(routes[slot, 0]))
        start, end = (graph.lanes[int(key)].role for key in path.lane(frenet[slot, 0, (0, -1), 0]))
        if start == "onramp" and end == "through":
            task = "merge"
        elif start == "through" and end in {"interchange", "offramp"}:
            task = "exit"
        elif start == end == "through" and row.neighbor_context != "unknown_or_omitted":
            speed = np.linalg.norm(state[slot, 0, :, 3:5], axis=1)
            if speed.min() < 20. or speed.max() > 43. or np.ptp(frenet[slot, 0, :, 1]) > 1.5:
                continue
            task = "free_mainline"
        else:
            continue
        ranked[task].append((priority(recording, row.ego_id, row.frame), row.Index))
    return rows.loc[sorted(index for group in ranked.values() for _, index in sorted(group)[:2 * CAP_PER_TASK_SITE])]


def pool(dataset, *, native=False):
    run = domain_run(dataset, RUNS[dataset])
    admission = (run / "lqr_tracking_admission/base_decision.json" if native and dataset == "inD"
                 else run / "route_admission/admission.json")
    gate = json.loads(admission.read_text())
    if gate["stage_outcome"] != "trigger_train_only_adaptation":
        raise ValueError("Train-only adaptation requires completed, unsuccessful zero-update Val admission")
    destination = run / ("native_base_adaptation" if native else "base_adaptation")
    path = destination / "train_cohort.json"
    observations = Observations(dataset, domain_run(dataset, MAPPED_EXIT_WORLD))
    sources = {str(item.relative_to(observations.run)): sha256(item) for item in
               (observations.run / "slots/windows.csv", observations.run / "recording_split.json")}
    if path.exists():
        data = json.loads(path.read_text())
        if data["source_sha256"] != sources or data["zero_update_admission_sha256"] != sha256(admission):
            raise ValueError("The sealed Train-only cohort has different source inputs")
        return observations, destination, data
    train = observations.windows.query("split == 'train'")
    base_train = train.query("slot_index >= 0 and not tail")
    tail = {k: sorted(g.frame) for k, g in train.query("tail").groupby(["recording_id", "ego_id"])}
    keep = []
    for row in base_train.itertuples():
        times = tail.get((row.recording_id, row.ego_id), ())
        first = bisect_left(times, row.frame - FRAMES + 1)
        if first == len(times) or times[first] >= row.frame + FRAMES:
            keep.append(row.Index)
    eligible = base_train.loc[keep]
    groups = defaultdict(list)
    for record, rows in eligible.groupby("recording_id"):
        if observations.split["recordings"][str(record)]["split"] != "train":
            raise ValueError(f"Non-Train recording in baseline adaptation: {record}")
        for row in recording_candidates(observations, int(record), shortlist(observations, int(record), rows)):
            groups[row["task"], row["site_id"]].append(row)
        print(f"{dataset} Train inventory recording {record:02d}", flush=True)
    selected = []
    for _, rows in sorted(groups.items()):
        by_record = defaultdict(list)
        for row in rows:
            by_record[row["recording_id"]].append(row)
        for items in by_record.values():
            items.sort(key=lambda item: priority(item["recording_id"], item["ego_id"], item["frame"]), reverse=True)
        accepted = 0
        while accepted < CAP_PER_TASK_SITE and any(by_record.values()):
            for items in by_record.values():
                if items and accepted < CAP_PER_TASK_SITE:
                    selected.append(items.pop())
                    accepted += 1
    if native:
        # Cycle nonempty task/site cells and recordings without replacement.
        target = 5500 if dataset == "exiD" else 2600
        ordered = []
        for cell, rows in sorted(groups.items()):
            recordings = defaultdict(list)
            for row in sorted(rows, key=lambda r: priority(r["recording_id"], r["ego_id"], r["frame"])):
                recordings[row["recording_id"]].append(row)
            cell_rows = []
            while any(recordings.values()):
                for queue in recordings.values():
                    if queue:
                        cell_rows.append(queue.pop())
            ordered.append(iter(cell_rows))
        selected = []
        while len(selected) < target:
            before = len(selected)
            for queue in ordered:
                row = next(queue, None)
                if row is not None:
                    selected.append(row)
                if len(selected) == target:
                    break
            if len(selected) == before:
                break
        if len(selected) < (5000 if dataset == "exiD" else 2500):
            raise ValueError(f"Insufficient unique eligible windows: {len(selected)}")
    if {row["task"] for row in selected} != set(TASKS[dataset]):
        raise ValueError("Baseline adaptation requires all sealed tasks")
    val = json.loads((run / "route_admission/val_cohort.json").read_text())["selected"]
    if {r["recording_id"] for r in val} & {r["recording_id"] for r in selected}:
        raise ValueError("Train-only dataset overlaps sealed Val recordings")
    data = {"dataset": dataset, "seed": SEED, "zero_update_admission_sha256": sha256(admission),
            "source_sha256": sources, "protocol_sha256": sha256(Path(__file__)),
            "native_balanced_allocation": native,
            "selection": "Train non-tail valid slots; remove same-ego time overlap with every Train tail; stable hash capped per task/site with recordings interleaved",
            "raw_train_nontail_windows": len(base_train), "after_tail_overlap_exclusion": len(eligible),
            "train_recordings": sorted(train.recording_id.unique().tolist()),
            "selected_counts": dict(Counter(f'{row["task"]}/{row["site_id"]}' for row in selected)),
            "selected": selected}
    freeze(path, data)
    pd.DataFrame(selected).to_csv(destination / "train_cohort.csv", index=False)
    return observations, destination, data


from functools import lru_cache


@lru_cache(maxsize=1)
def actor_slots(run, recording):
    with np.load(run / "slots/recordings" / f"{recording:02d}.npz") as payload:
        return payload["actors"]


def recorded_inputs(observations, row, *, with_logged_past=False):
    """Reader for supervised observations within a Train window, never a simulator rollout."""
    scene, state, _ = observations.scene(row["recording_id"], row["slot_index"])
    state = np.asarray(state[:len(scene.size)], dtype=np.float64).transpose(1, 0, 2)
    present = occupancy_mask(scene)
    pose = state[..., :3]
    speed = np.linalg.norm(state[..., 3:5], axis=-1)
    previous = np.maximum(np.arange(FRAMES) - 3, 0)
    elapsed = np.maximum(np.arange(FRAMES) - previous, 1)[:, None] * DT
    contiguous = present & present[previous]
    acceleration = np.where(contiguous, (speed - speed[previous]) / elapsed, 0.)
    yaw_rate = np.where(contiguous, wrap(pose[..., 2] - pose[previous, :, 2]) / elapsed, 0.)
    slip = (yaw_rate * scene.size[None, :, 0] / (2 * np.maximum(speed, .3))).clip(-.40, .40)
    steering = np.arctan(2 * np.tan(np.arcsin(slip)))
    trace = np.stack((pose[..., 0], pose[..., 1], pose[..., 2], speed, acceleration, steering), axis=-1)
    log = SimpleNamespace(scene=scene, size=scene.size, count=len(scene.size), trace=trace, present=present, frame=0)
    past = None
    if with_logged_past and observations.dataset == "inD":
        actors = actor_slots(observations.run, row["recording_id"])[row["slot_index"], :len(scene.size)]
        past = logged_past(observations.dataset, row["recording_id"], row["frame"], actors)
    return WorldInput(log, past)


def local_poses(poses, anchor):
    heading = anchor[2]
    offset = poses[..., :2] - anchor[:2]
    return np.stack((offset @ tangent(heading), offset @ tangent(heading + np.pi / 2),
                     wrap(poses[..., 2] - heading)), axis=-1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TASKS)
    arguments = parser.parse_args()
    _, _, cohort = pool(arguments.dataset)
    print(cohort["selected_counts"], flush=True)
