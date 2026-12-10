"""Freeze the four recorded exiD tasks for high-speed adaptation and admission."""

from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from ads.common.cross_domain_gate_a import initial_observed_legal, pack_recorded_reference
from ads.common.new_ads_cases import choose, freeze, observed_constraint
from hierarchical_world_model.exid_ind.curved_world import FRAMES
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import decode_route
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


WORLD = domain_run("exiD", MAPPED_EXIT_WORLD)
RUN = domain_run("exiD", "flow_highspeed_repair")
TRAIN = RUN / "base_adaptation/train_cohort.json"
VAL = RUN / "base_admission/val_cohort.json"
HISTORICAL = domain_run("exiD", "carl_repair")
TASKS = ("free_mainline", "merge", "exit", "curved_onramp")


def ramps(group):
    record, rows = group
    obs = Observations("exiD", WORLD)
    graph = obs.graph(record)
    state, frenet, size, routes, activity, _ = obs.recording(record)
    times = np.arange(FRAMES)
    result = []
    for row in rows.itertuples(index=False):
        j = row.slot_index
        if obs.split["recordings"][str(record)]["split"] != row.split or row.split not in {"train", "val"}:
            raise ValueError("Unexpected recording partition")
        route = graph.route(*decode_route(routes[j, 0]))
        ego = state[j, 0]
        start, end = (graph.lanes[int(key)].role for key in route.lane(frenet[j, 0, [0, -1], 0]))
        turn = float(np.ptp(np.unwrap(ego[:, 2])))
        progress = float(frenet[j, 0, -1, 0] - frenet[j, 0, 0, 0])
        if (start != "onramp" or (end == "through" and turn < .30) or progress < 0
                or tuple(activity[j, 0]) != (0, FRAMES - 1) or not graph.on_road(ego[:, :3], size[j, 0]).all()):
            continue
        scene, values, coords = obs.scene(record, j)
        if not initial_observed_legal(scene, pack_recorded_reference(scene, values, coords)):
            continue
        speed = np.linalg.norm(state[j, ..., 3:5], axis=-1)
        present = (activity[j, :, :1] <= times) & (times <= activity[j, :, 1:])
        constrained = observed_constraint(state[j, ..., :3], speed, present, size[j], crossing=False)
        result.append(dict(instance_id=f"exiD:recorded:{record:02d}:{row.ego_id}:{row.frame}", recording_id=int(record),
                           site_id=int(row.site_id), variant=row.variant, ego_id=int(row.ego_id), frame=int(row.frame),
                           slot_index=int(j), split=row.split, task=TASKS[-1], neighbor_context=row.neighbor_context,
                           omitted_count=int(row.omitted_count), vru_omitted_context=bool(row.vru_omitted_context),
                           initial_speed_mps=float(speed[0, 0]), human_mean_speed_mps=float(speed[0].mean()),
                           human_progress_m=progress, recorded_constrained=bool(constrained.any()),
                           recorded_constraint_frames=int(constrained.sum()), heading_span_rad=turn, end_role=end))
    print(f"Eligible ramp windows in recording {record}: {len(result)}", flush=True)
    return result


def build():
    old_val = HISTORICAL / "applicability/val_cohort.json"
    old_train = HISTORICAL / "native_base_adaptation/train_cohort.json"
    validation = json.loads(old_val.read_text())
    training = json.loads(old_train.read_text())
    sources = {name: sha256(WORLD / name) for name in ("slots/windows.csv", "recording_split.json")}
    if (sources != training["source_sha256"] or sources["slots/windows.csv"] != validation["windows_sha256"]
            or sources["recording_split.json"] != validation["split_sha256"]):
        raise ValueError("The historical eligible cohorts and the current observations differ")
    provenance = {"dataset": "exiD", "seed": SEED, "source_sha256": sources,
                  "selection_sha256": sha256(Path(__file__)), "original_train_sha256": sha256(old_train),
                  "original_val_sha256": sha256(old_val)}
    if all(path.exists() for path in (TRAIN, VAL)):
        for path in (TRAIN, VAL):
            if any(json.loads(path.read_text())[key] != val for key, val in provenance.items()):
                raise ValueError(f"Changed cohort inputs: {path}")
        return
    windows = Observations("exiD", WORLD).windows.query("split in ['train','val']")
    tails = {k: sorted(v.frame) for k, v in windows.query("split == 'train' and tail").groupby(["recording_id", "ego_id"])}
    keep = []
    for row in windows.query("slot_index >= 0 and not tail").itertuples():
        times = tails.get((row.recording_id, row.ego_id), ())
        i = bisect_left(times, row.frame - FRAMES + 1)
        if i == len(times) or times[i] >= row.frame + FRAMES:
            keep.append(row.Index)
    with ProcessPoolExecutor(8) as pool:
        extra = [r for rows in pool.map(ramps, windows.loc[keep].groupby("recording_id")) for r in rows]
    old_ids = {r["instance_id"] for r in validation["selected"]}
    valid_extra = choose([r for r in extra if r["split"] == "val" and r["instance_id"] not in old_ids], TASKS[-1])
    if not valid_extra:
        raise ValueError("No distinct legal Val ramp windows")
    held = [*validation["selected"], *valid_extra]
    train_ramps = [r for r in extra if r["split"] == "train"]
    ramp_ids = {r["instance_id"] for r in train_ramps}
    eligible = [r for r in training["selected"] if r["instance_id"] not in ramp_ids] + train_ramps
    by_task = {task: choose(eligible, task, cap=5600) for task in TASKS}
    selected = []
    while len(selected) < 5600:
        count = len(selected)
        for rows in by_task.values():
            if rows and len(selected) < 5600:
                selected.append(rows.pop(0))
        if count == len(selected):
            raise ValueError("Insufficient eligible Train windows")
    splits = {r["recording_id"] for r in held} & {r["recording_id"] for r in selected}
    if splits or len({r["instance_id"] for r in selected}) != len(selected):
        raise ValueError("Recording leak or duplicate training identities")
    reference = dict(validation["train_reference"])
    reference[TASKS[-1]] = {"metric": "human_mean_speed_mps", "windows": len(train_ramps),
                            "p10_p90": np.percentile([r["human_mean_speed_mps"] for r in train_ramps], [10, 90]).tolist()}
    for path, rows, info in [(TRAIN, selected, {}), (VAL, held, {"train_reference": reference})]:
        freeze(path, {**provenance, "selection": "site/variant round-robin; SHA256(seed/instance_id); original 96 Val retained",
                      "task_counts": dict(Counter(r["task"] for r in rows)), **info, "selected": rows})
        print(path, len(rows), flush=True)


if __name__ == "__main__":
    build()
