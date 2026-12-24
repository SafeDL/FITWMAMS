"""Held-out Test factual accuracy and 6 s marginal realism of every traffic world.

Neutral branches only (script=0). The window roster matches response_factual.csv.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from hierarchical_world_model.comparison import compliant_validation as val
from hierarchical_world_model.comparison import path_control as ctrl
from hierarchical_world_model.comparison import response_test as rt
from hierarchical_world_model.comparison import working_points as w
from hierarchical_world_model.comparison.road_queries import memoize
from hierarchical_world_model.src.npc_experiments.metrics import (
    FEATURE_EDGES,
    feature_counts,
    feature_values,
)
from hierarchical_world_model.src.weighted_feasibility import ARMS

SIZES = {"highD": 9841, "exiD": 23703, "rounD": 3154, "inD": 1813}
EXTERNAL = ("R", "A", "Route-IDM", "Det", "Emp")
PAIRED = (ARMS[1], ARMS[2], ARMS[4])
MODES = EXTERNAL + PAIRED
FEATURES = tuple(FEATURE_EDGES)


def score(mode, tr, events, slots, log, visible, size, domain):
    row = rt.describe(tr, log, visible, size, "Emp" if mode in PAIRED else mode)
    row.update(val.micro_kinematics(tr, events, slots))
    used = visible & tr.active
    counts = feature_counts(feature_values(tr.states, used, size, domain))
    return row, counts


def observer(events):
    def record(batch, frame, slot, event):
        events.setdefault(batch, []).append((int(frame), int(slot), bool(event.executed)))

    return record


def paired_rule(rule, mode):
    delta = val.ABLATION_DELTA if mode in ARMS[3:5] else 0.0
    return replace(rule, arm=mode, delta=delta)


def mark_adjusted(tr, events):
    adjusted = np.zeros((len(tr.action), tr.action.shape[1]), bool)
    for f, slot, executed in events:
        if executed and f < len(adjusted) and 1 <= slot <= adjusted.shape[1]:
            adjusted[f, slot - 1] = True
    tr.adjusted = adjusted


def high_block(domain, jobs, rule, det):
    out = [dict(modes={}) for _ in jobs]
    with patch.object(ctrl, "StraightRoute", rt.LoggedRoute):
        for mode in MODES:
            events = {}
            if mode in PAIRED:
                with val.gate(domain, paired_rule(rule, mode), observer(events)):
                    traces = w.high_run(jobs, "Emp", False, det)
            else:
                traces = w.high_run(jobs, mode, False, det)
            for b, (job, tr) in enumerate(zip(jobs, traces, strict=True)):
                _, aa, rr, *_ = w.bridge._DATA
                r = rr[job["index"]]
                slots = job["slots"]
                log = ctrl.straight(aa["agent_states"][r, 24:174][:, slots])
                visible = aa["agent_valid"][r, 24:174][:, slots]
                size = aa["vehicle_dimensions"][r, slots]
                out[b]["modes"][mode] = score(
                    mode, tr, events.get(b, []), slots, log, visible, size, domain
                )
                if mode == MODES[0]:
                    out[b]["real"] = feature_counts(feature_values(log, visible, size, domain))
    return out


def curve_block(domain, jobs, rule, det):
    out = []
    for job in jobs:
        scene = w.restore(job)
        log, visible, size = job["log"], job["visible"], scene.size
        item = dict(modes={})
        with memoize(scene):
            for mode in MODES:
                events = {}
                if mode in PAIRED:
                    with val.gate(domain, paired_rule(rule, mode), observer(events)):
                        tr = w.curve_run(job, scene, "Emp", False, det)
                    mark_adjusted(tr, events.get(0, []))
                else:
                    tr = rt.curve(job, scene, mode, False, det)
                item["modes"][mode] = score(
                    mode, tr, events.get(0, []), None, log, visible, size, domain
                )
        item["real"] = feature_counts(feature_values(log, visible, size, domain))
        out.append(item)
    return out


def block(task):
    domain, cache, idx, jobs, rule, det = task
    dest = cache / f"{idx:06}.pkl"
    if dest.exists():
        return
    results = (high_block if domain == "highD" else curve_block)(domain, jobs, rule, det)
    keep = []
    for job, item in zip(jobs, results, strict=True):
        keep.append(
            dict(
                window=job["window"],
                recording=job["recording_id"],
                real=item["real"],
                rows={m: (r, c) for m, (r, c) in item["modes"].items()},
            )
        )
    tmp = dest.with_suffix(".pending")
    pd.to_pickle(keep, tmp)
    tmp.replace(dest)


def consolidate(domain, cache, count, out, limit):
    rows, hist = [], {}
    for i in range(count):
        for item in pd.read_pickle(cache / f"{i:06}.pkl"):
            rec = int(item["recording"])
            for name, c in item["real"].items():
                hist.setdefault((rec, "real"), {}).setdefault(name, 0)
                hist[rec, "real"][name] = hist[rec, "real"][name] + c
            for mode, (row, counts) in item["rows"].items():
                rows.append(
                    dict(window=item["window"], recording=rec, mode=mode, domain=domain, **row)
                )
                for name, c in counts.items():
                    hist.setdefault((rec, mode), {}).setdefault(name, 0)
                    hist[rec, mode][name] = hist[rec, mode][name] + c
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["window", "mode"]).any()
    if limit is None:
        assert frame.window.nunique() == SIZES[domain], frame.window.nunique()
    recordings = np.array(sorted({r for r, _ in hist}))
    names = ["real", *MODES]
    arrays = {}
    for feature in FEATURES:
        n = len(FEATURE_EDGES[feature]) - 1
        arr = np.zeros((len(recordings), len(names), n), np.int64)
        for a, rec in enumerate(recordings):
            for b, name in enumerate(names):
                if (rec, name) in hist:
                    arr[a, b] = hist[rec, name][feature]
        arrays["counts_" + feature] = arr
    frame.to_csv(out / "factual_windows.csv.gz", index=False)
    np.savez_compressed(
        out / "factual_histograms.npz",
        recordings=recordings,
        modes=np.array(names),
        features=np.array(FEATURES),
        **arrays,
    )
    check = pd.read_csv(out / "factual_windows.csv.gz")
    assert len(check) == len(frame)
    with np.load(out / "factual_histograms.npz") as data:
        for feature in FEATURES:
            np.testing.assert_array_equal(data["counts_" + feature], arrays["counts_" + feature])


def run(domain, workers, *, limit=None, out=None, rule=None):
    out = Path(out) if out else val.folder(domain)
    out.mkdir(parents=True, exist_ok=True)
    rule = rule or val.chosen(domain)
    det = rt.thresholds(domain)[0]
    high = domain == "highD"
    size = min(48 if high else 16, limit or 10**9)
    cache = out / "factual_cache"
    cache.mkdir(exist_ok=True)
    source = iter(list(w.high_inputs("test"))) if high else w.curve_inputs(domain, "test")
    if limit:
        source = islice(source, limit)
    count = 0
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        pending = []
        while jobs := list(islice(source, size)):
            pending.append(pool.submit(block, (domain, cache, count, jobs, rule, det)))
            count += 1
            if len(pending) >= workers * 3:
                pending.pop(0).result()
            if count % 10 == 0:
                print(domain, count * size, flush=True)
        for p in pending:
            p.result()
    consolidate(domain, cache, count, out, limit)
    for p in cache.glob("*.pkl"):
        p.unlink()
    cache.rmdir()
    print(domain, "factual", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=list(SIZES))
    parser.add_argument("workers", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()
    run(args.domain, args.workers, limit=args.limit, out=args.out)
    sys.exit(0)
