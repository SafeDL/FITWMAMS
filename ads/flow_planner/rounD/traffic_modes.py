"""Disjoint roundabout mechanism and knot roots, with world-consistent witness replay."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
import numpy as np
import pandas as pd

from ads.flow_planner.rounD import (
    fresh_search as search,
    initial_states as initial,
    conditional_repair as repair,
)
from ads.comparison.lane_mechanism import alignment
from hierarchical_world_model.comparison.path_control import curved, MODES
from hierarchical_world_model.comparison.response_test import thresholds
from ads.comparison.protocol import sha256
from ads.common.new_ads_cases import freeze

base = search.base
OUT = search.OUTPUT / "mechanism"


def read(path):
    return json.loads(path.read_text())


def enroll():
    deny, history = search.exclusions(3)
    OUT.mkdir(exist_ok=True)
    freeze(
        OUT / "enrollment.json",
        dict(
            source=sha256(Path(__file__)),
            sampler=sha256(Path(search.__file__)),
            history=history,
            counts=[1024, 256],
        ),
    )
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(int, range(4)))
        control, _, _, decoder = search.legacy.configuration()
        model = search.legacy.References("cuda")
        flow = search.legacy.ScenarioSampler("tail", search.legacy.graph(), "cuda")
        for tag, count in [("mechanism", 1024), ("knots", 256)]:
            folder = OUT / tag
            path = folder / "roots.json"
            roots = (
                read(path)
                if path.exists()
                else search.prepare(
                    folder,
                    "safety-" + tag,
                    count,
                    deny,
                    pool,
                    model,
                    flow,
                    control,
                    decoder,
                )
            )
            assert len(roots["cases"]) == count
            for item in roots["cases"]:
                for field, key in search.FIELDS.items():
                    assert item[key] not in deny[field]
                    deny[field].add(item[key])


@contextmanager
def mode(name, t):
    factory = partial(curved, name, t, roundabout=True)
    with (
        patch.object(initial, "make_world", factory),
        patch.object(base, "make_world", factory),
    ):
        yield


@lru_cache(None)
def policy(arm, device="cuda"):
    return repair.load_policy(repair.ARM_NAMES[0 if arm == "Base" else 2], device)


def evaluate(entry, w, verify):
    meta = entry[0]
    info = initial.outcome(meta, w)
    status = w.summary()
    row = dict(
        instance=meta["instance_id"],
        root=meta["root_id"],
        physical_steps=w.frame,
        world_valid_prefix=info["background_valid"],
        violation=info["terminal"] is not None,
        **{k: status[k] for k in ("collision", "offroad", "progress_m")},
    )
    if not verify:
        return row
    eligible = row["violation"] and w.frame > 1 and row["world_valid_prefix"]
    if eligible:
        with TemporaryDirectory() as tmp:
            np.savez(
                Path(tmp) / "official.npz",
                trace=w.valid_trace(),
                commands=w.commands[: w.frame],
                present=w.present[: w.frame + 1],
            )
            item = {k: v for k, v in meta.items() if k != "history"}
            info = base.check_witness((item, info, tmp, base.WITNESS_CAP))
    verified = info["qualified_failure"]
    cost = info["witness_steps"]
    assert cost <= base.WITNESS_CAP
    reason = info.get("response_family") or (
        "no_failure"
        if not row["violation"]
        else "invalid_prefix"
        if w.frame <= 1
        else "background_anomaly"
        if not eligible
        else "budget_censored"
        if base.WITNESS_CAP - cost < 298
        else "unverified"
    )
    return dict(
        **row,
        eligible=eligible,
        reproduced=verified,
        verified=verified,
        witness_steps=cost,
        attempts=info.get("witness_trials", 0),
        reason=reason,
        start=info.get("reached_frame"),
    )


def entry(item):
    record, scene, ref = base.load_entry(item)
    record["policy_random_id"] = record["root_id"]
    return record, scene, ref


def regression():
    item = read(search.DEST / "0/roots.json")["cases"][0]
    x = entry(item)
    agent = policy("Base", "cpu")
    before = initial.run_ads([x], agent)[0]
    worlds = {}
    for name in MODES[:5]:
        with mode(name, thresholds("rounD")[0]):
            w = initial.run_ads([x], agent)[0]
            worlds[name] = w
            if name == "Emp":
                for attr in ("commands", "trace", "present"):
                    np.testing.assert_array_equal(
                        getattr(before, attr), getattr(w, attr)
                    )
            print(name, evaluate(x, w, True), flush=True)
    list(alignment(worlds))


def batch(start):
    path = OUT / "batches" / f"{start:04}.pkl"
    if path.exists():
        return
    inputs = [entry(item) for item in cases[start : start + 8]]
    records = []
    worlds = [{} for _ in inputs]
    for name in MODES[:5]:
        with mode(name, threshold):
            for arm in ["Base", "Repaired"] if name in ("Emp", "Det") else ["Base"]:
                result = initial.run_ads(inputs, policy(arm))
                for item, w, pairs in zip(inputs, result, worlds, strict=True):
                    if arm == "Base":
                        pairs[name] = w
                    records.append(
                        dict(mode=name, arm=arm, **evaluate(item, w, arm == "Base"))
                    )
    checks = [
        dict(instance=x[0]["instance_id"], **r)
        for x, g in zip(inputs, worlds, strict=True)
        for r in alignment(g)
    ]
    tmp = path.with_suffix(".tmp")
    pd.to_pickle((records, checks), tmp)
    tmp.replace(path)


def run(workers):
    global cases, threshold
    threshold = thresholds("rounD")[0]
    inputs = OUT / "mechanism/roots.json"
    cases = read(inputs)["cases"]
    assert len(cases) == 1024
    freeze(
        OUT / "execution.json",
        dict(
            arms=list(MODES[:5]),
            threshold=threshold,
            panel=sha256(inputs),
            runner=sha256(Path(__file__)),
            release=repair.release()[0],
            budget=base.WITNESS_CAP,
        ),
    )
    (OUT / "batches").mkdir(exist_ok=True)
    with get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(batch, range(0, len(cases), 8)), 1):
            print("rounD", 8 * i, flush=True)
    batches = [
        pd.read_pickle(OUT / "batches" / f"{i:04}.pkl") for i in range(0, len(cases), 8)
    ]
    for i, name in enumerate(("outcomes", "alignment")):
        pd.DataFrame([r for pair in batches for r in pair[i]]).to_csv(
            OUT / (name + ".csv.gz"), index=False
        )


if __name__ == "__main__":
    if sys.argv[1] == "check":
        regression()
    elif sys.argv[1] == "enroll":
        enroll()
    else:
        run(int(sys.argv[1]))
