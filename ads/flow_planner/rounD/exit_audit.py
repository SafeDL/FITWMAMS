"""Inspect same-step backend contacts on the original Flow Planner batches."""

from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ads.comparison.protocol import sha256
from ads.flow_planner.rounD import traffic_modes as traffic
from hierarchical_world_model.rounD.world import RoundVehicle

OUT = traffic.OUT / "exit_replay"
KEYS = ["instance", "mode", "arm"]


def instrument(world, *, include=False):
    """Record fresh contacts only. HighwayEnv's crashed flag persists across steps."""
    slots = {id(v): i for i, v in enumerate(world.vehicles)}
    hits = set()
    original = world.update_boundaries
    world.departures = []

    def detect(vehicle, other, dt):
        result = RoundVehicle._is_colliding(vehicle, other, dt)
        if result[0]:
            hits.add(tuple(sorted((slots[id(vehicle)], slots[id(other)]))))
        return result

    def boundary():
        original()
        f = world.frame
        exited = world.present[f - 1] & ~world.present[f]
        for i in np.flatnonzero(exited):
            pairs = sorted(pair for pair in hits if i in pair)
            assert not pairs or world.vehicles[i].crashed
            world.departures.append(
                dict(
                    step=f - 1,
                    slot=i,
                    crashed=world.vehicles[i].crashed,
                    partners=" ".join(str(a + b - i) for a, b in pairs),
                    ego=any(a == 0 for a, b in pairs),
                    background=any(a > 0 for a, b in pairs),
                )
            )
            if include:
                world.collision_pairs.update(pairs)
        hits.clear()

    for vehicle in world.vehicles:
        vehicle._is_colliding = detect.__get__(vehicle)
    world.update_boundaries = boundary
    return world


def batch(task):
    start, items, threshold = task
    path = OUT / "batches" / f"{start:04}.pkl"
    if path.exists():
        return
    entries = [traffic.entry(item) for item in items]
    rows, events = [], []
    for mode in traffic.MODES[:5]:
        with traffic.mode(mode, threshold):
            create = traffic.initial.make_world

            def factory(*args):
                return instrument(create(*args))

            with patch.object(traffic.initial, "make_world", factory):
                arms = ("Base", "Repaired") if mode in ("Det", "Emp") else ("Base",)
                for arm in arms:
                    worlds = traffic.initial.run_ads(entries, traffic.policy(arm))
                    for entry, world in zip(entries, worlds, strict=True):
                        row = traffic.evaluate(entry, world, False)
                        row.update(arm=arm, mode=mode, exits=len(world.departures))
                        rows.append(row)
                        events.extend(
                            dict(instance=row["instance"], mode=mode, arm=arm, **e)
                            for e in world.departures
                        )
    tmp = path.with_suffix(".tmp")
    pd.to_pickle((rows, events), tmp)
    tmp.replace(path)


def main():
    spec = traffic.read(traffic.OUT / "execution.json")
    inputs = traffic.OUT / "mechanism/roots.json"
    assert spec["runner"] == sha256(Path(traffic.__file__)) and spec["panel"] == sha256(
        inputs
    )
    assert spec["release"] == traffic.repair.release()[0]
    cases = traffic.read(inputs)["cases"]
    assert len(cases) == 1024
    (OUT / "batches").mkdir(exist_ok=True, parents=True)
    traffic.freeze(
        OUT / "protocol.json",
        dict(
            source=sha256(Path(__file__)),
            execution=sha256(traffic.OUT / "execution.json"),
            outcomes=sha256(traffic.OUT / "outcomes.csv.gz"),
            include=False,
            batch=8,
        ),
    )
    jobs = [(i, cases[i : i + 8], spec["threshold"]) for i in range(0, len(cases), 8)]
    with get_context("fork").Pool(5) as pool:
        for i, _ in enumerate(pool.imap_unordered(batch, jobs), 1):
            if i % 4 == 0:
                print(i, len(jobs), flush=True)
    data = [pd.read_pickle(OUT / "batches" / f"{i:04}.pkl") for i, _, _ in jobs]
    actual, events = (
        pd.DataFrame([r for part in data for r in part[k]]) for k in (0, 1)
    )
    old = pd.read_csv(traffic.OUT / "outcomes.csv.gz")
    combined = actual.merge(old, on=KEYS, validate="1:1")
    assert len(combined) == len(actual) == len(
        old
    ) == 7168 and actual.exits.sum() == len(events)
    for name in actual.columns.difference(KEYS + ["root", "exits"]):
        np.testing.assert_allclose(
            combined[name + "_x"], combined[name + "_y"], atol=1e-5, err_msg=name
        )
    assert combined.root_x.equals(combined.root_y)
    events.to_csv(OUT / "departures.csv.gz", index=False)
    actual.to_csv(OUT / "coverage.csv.gz", index=False)
    print(events[events.ego | events.background].to_string(index=False))


if __name__ == "__main__":
    main()
