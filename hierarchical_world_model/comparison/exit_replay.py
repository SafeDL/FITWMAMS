"""Audit HighwayEnv contacts before rounD removes vehicles at road outlets."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.comparison.protocol import sha256
from hierarchical_world_model.comparison import response_tables
from hierarchical_world_model.comparison import response_test as test
from hierarchical_world_model.comparison import working_points as w
from hierarchical_world_model.rounD.world import RoundVehicle

ROOT = w.folder("rounD")
KEYS = ["window", "mode", "script"]


def replay(job, scene, mode, script, threshold):
    create = w.control.curved
    check = RoundVehicle._is_colliding
    contacts, exits = [], []

    def observe(*args, **kwargs):
        engine = create(*args, **kwargs)
        advance = engine.step
        slots = {id(v): i for i, v in enumerate(engine.vehicles)}

        def collision(vehicle, other, dt):
            result = check(vehicle, other, dt)
            if result[0]:
                contacts.append(tuple(sorted((slots[id(vehicle)], slots[id(other)]))))
            return result

        def step(*a, **kw):
            f = engine.frame
            contacts.clear()
            result = advance(*a, **kw)
            was, now = engine.present[f : f + 2]
            for i in np.flatnonzero(was & ~now):
                pairs = [(j, k) for j, k in contacts if i in (j, k)]
                crashed = engine.vehicles[i].crashed
                assert not pairs or crashed
                exits.append(
                    dict(
                        step=f,
                        slot=i,
                        crashed=crashed,
                        partners=" ".join(str(j + k - i) for j, k in pairs),
                        ego=any(j == 0 for j, k in pairs),
                        background=any(j > 0 for j, k in pairs),
                    )
                )
            return result

        engine.step = step
        engine.check = collision
        return engine

    def monitor(*args, **kwargs):
        engine = observe(*args, **kwargs)
        for v in engine.vehicles:
            v._is_colliding = engine.check.__get__(v)
        return engine

    with patch.object(w.control, "curved", monitor):
        tr = test.curve(job, scene, mode, script, threshold)
    info = test.describe(tr, job["log"], job["visible"], scene.size, mode)
    return info, exits


def run_window(task):
    index, job, modes, cache = task
    path = cache / f"{index}.pkl"
    if path.exists():
        return
    scene = w.restore(job)
    possible = bool((scene.activity[:, 1] < 149).any())
    records, events = [], []
    for mode, t in modes:
        for script in range(1 + int(bool(job["stim"]))):
            key = dict(window=job["window"], mode=mode, script=script)
            info, exits = replay(job, scene, mode, script, t) if possible else ({}, [])
            records.append(dict(**key, replayed=possible, exits=len(exits), **info))
            events.extend(dict(**key, **e) for e in exits)
    tmp = path.with_suffix(".tmp")
    pd.to_pickle((records, events), tmp)
    tmp.replace(path)


def summarize(audit, events):
    dest = ROOT / "exit_replay"
    dest.mkdir(exist_ok=True)
    windows = pd.read_csv(ROOT / "windows.csv.gz").set_index(
        KEYS, verify_integrity=True
    )
    check = audit.set_index(KEYS, verify_integrity=True)
    assert check.index.symmetric_difference(windows.index).empty
    sample = check[check.replayed]
    for key in sample.columns.difference(["replayed", "exits"]):
        np.testing.assert_allclose(
            sample[key].astype(float),
            windows.loc[sample.index, key].astype(float),
            atol=1e-6,
            err_msg=key,
            equal_nan=True,
        )
    assert check.exits.sum() == len(events)
    old = pd.read_csv(ROOT / "exit_contact.csv")
    hit = events[events.ego | events.background]
    assert set(map(tuple, old[KEYS + ["stop_backend"]].values)) <= set(
        map(tuple, hit[KEYS + ["step"]].values)
    )
    original = windows.stop.copy()
    for flag, column in (("ego", "contact"), ("background", "background")):
        stop = hit[hit[flag]].groupby(KEYS).step.min()
        windows.loc[stop.index, column] = True
        windows.loc[stop.index, "contact"] = True
        windows.loc[stop.index, "stop"] = np.minimum(
            windows.loc[stop.index, "stop"], stop
        )
    check["original_stop"] = original
    check["corrected_stop"] = windows.stop
    check[["replayed", "exits", "original_stop", "corrected_stop"]].to_csv(
        dest / "coverage.csv.gz"
    )
    events.to_csv(dest / "departures.csv.gz", index=False)
    actors = pd.read_csv(ROOT / "actors.csv.gz")
    limit = windows.stop.groupby(level=["window", "mode"]).min()
    actors["stop"] = np.minimum(
        actors.stop,
        limit.loc[pd.MultiIndex.from_frame(actors[["window", "mode"]])].to_numpy(),
    )
    for name, df in response_tables.tables(
        "rounD", windows.reset_index(), actors
    ).items():
        df.to_csv(dest / (name + ".csv"), index=False)
    print(
        len(windows),
        len(sample),
        len(events),
        len(hit),
        hit.window.nunique(),
        (windows.stop < original).sum(),
    )


def main():
    cache = Path("/tmp") / ("round_contacts_" + sha256(Path(__file__))[:16])
    cache.mkdir(exist_ok=True)
    modes = test.settings("rounD")
    with ProcessPoolExecutor(14, mp_context=get_context("fork")) as pool:
        list(pool.map(int, range(14)))
        jobs = (
            (i, j, modes, cache) for i, j in enumerate(w.curve_inputs("rounD", "test"))
        )
        for count, _ in enumerate(pool.map(run_window, jobs), 1):
            if count % 100 == 0:
                print(count, flush=True)
    assert count == response_tables.SIZES["rounD"]
    parts = [pd.read_pickle(cache / f"{i}.pkl") for i in range(count)]
    summarize(*(pd.DataFrame([r for part in parts for r in part[k]]) for k in (0, 1)))


if __name__ == "__main__":
    main()
