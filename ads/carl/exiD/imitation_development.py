"""Run all five frozen exiD arms on the previously used 448-root development allocation."""

from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binom

from ads.carl.exiD.imitation import (
    ARMS,
    OUT,
    ROOT,
    WORLD,
    CaRLLanelet,
    Observations,
    arm_weight,
    freeze,
    read,
    sha256,
    world_assets,
)
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.independent_power import exact_paired_power, rejection_boundary
from ads.common.native_repair_world import execute
from ads.comparison.protocol import TABLES
from ads.comparison.route_challenge import disjoint, entries

DEV = OUT / "development"
ROSTER = ROOT.parent / "challenge/selection.csv"
WEIGHTS = ("Base", "Natural-Keep-Only", *ARMS)


def weights():
    result = {a: arm_weight(ROOT, "repair", a) for a in WEIGHTS[:2]}
    for a in ARMS:
        path = OUT / a / "weights.pth"
        record = read(path.parent / "receipt.json")
        if sha256(path) != record["weight"] or record["protocol"] != sha256(
            OUT / "training.json"
        ):
            raise ValueError(a)
        result[a] = path
    return result


@lru_cache(None)
def model(arm):
    return CaRLLanelet("cuda", checkpoint=weights()[arm])


def run(job):
    index, arm = job
    item = cases[index]
    meta = item[0]
    key = meta["instance_id"]
    path = DEV / arm / (key + ".npz")
    if not path.exists():
        policy = model(arm)
        start = perf_counter()
        w, decisions = execute(item, assets, policy)
        assert not any(d["fallback"] for d in decisions)
        row = assess_final_world({}, w, "exiD")
        n = w.frame
        data = dict(
            trace=w.trace[: n + 1],
            present=w.present[: n + 1],
            commands=w.commands[:n],
            size=w.size,
            contacts=np.asarray(sorted(w.collision_pairs)),
            offroad=w.offroad,
            takeovers=np.array([[a["frame"], a["slot"]] for a in w.takeovers]),
            actions=np.array([d["action"] for d in decisions]),
            seconds=perf_counter() - start,
            instance=key,
            arm=arm,
            physics_steps=n,
            protocol=protocol,
            **{
                k: row[k]
                for k in ("collision", "violation", "world_valid_prefix", "progress_m")
            },
            departure=row["offroad"],
        )
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
    with np.load(path) as a:
        assert (
            str(a["instance"]) == key
            and str(a["protocol"]) == protocol
            and str(a["arm"]) == arm
        )
        return dict(
            sha256=sha256(path), **{k: a[k].item() for k in a if a[k].ndim == 0}
        )


def power(table):
    spec = read(TABLES / "safety_protocol.json")["exiD"]
    wide = table.pivot(index="instance", columns="arm", values="violation")
    if wide.shape != (448, 5) or wide.isna().any().any():
        raise ValueError("unpaired")
    both, first, rows = [], [], []
    for n in spec["n"]:
        pair = []
        for arm, minimum in zip(ARMS[:2], spec["minimum_pp"], strict=True):
            r = exact_paired_power(wide[arm], wide.Full, n)
            pair.append(
                r["power"] if 100 * r["discounted_reduction"] >= minimum else 0.0
            )
            for factor in (0.8, 1.0, 1.2):
                reduction = r["discounted_reduction"]
                discord = max(abs(reduction), r["development_discordant_rate"] * factor)
                d = np.arange(n + 1)
                p = (
                    (
                        binom.pmf(d, n, discord)
                        @ binom.cdf(
                            rejection_boundary(n),
                            d,
                            (discord - reduction) / (2 * discord),
                        )
                    )
                    if discord
                    else 0
                )
                rows.append(
                    dict(
                        reference=arm,
                        minimum_pp=minimum,
                        **r,
                        discord_factor=factor,
                        sensitivity_power=p,
                    )
                )
        if sum(pair) - 1 >= 0.85:
            both.append(n)
        if pair[0] >= 0.85:
            first.append(n)
    pd.DataFrame(rows).to_csv(DEV / "power.csv", index=False)
    freeze(
        DEV / "frozen_weights.json",
        dict(
            dataset="exiD",
            weights={a: sha256(p) for a, p in weights().items()},
            pairs_per_layer=min(both or first or [5000]),
            formal=2 if both else 1 if first else 0,
            protocol=sha256(DEV / "protocol.json"),
            power=sha256(DEV / "power.csv"),
            development=sha256(DEV / "outcomes.csv"),
        ),
    )


def main():
    global cases, assets, protocol
    roster = pd.read_csv(ROSTER)
    disjoint("exiD", roster)
    cases = list(entries("exiD"))
    assert len(cases) == len(roster) == 448 and {
        (x["instance_id"], x["root_sha256"], x["exogenous_sha256"]) for x, *_ in cases
    } == set(zip(roster.instance, roster.root, roster.exogenous))
    assets = world_assets(Observations("exiD", WORLD))
    freeze(
        DEV / "protocol.json",
        dict(
            weights={a: sha256(p) for a, p in weights().items()},
            roster=sha256(ROSTER),
            plan=sha256(TABLES / "safety_protocol.json"),
            runner=sha256(Path(__file__)),
            executor=sha256(Path(execute.__code__.co_filename)),
            world=sha256(WORLD / "world_assets/frozen.json"),
        ),
    )
    protocol = sha256(DEV / "protocol.json")
    for arm in WEIGHTS:
        (DEV / arm).mkdir(exist_ok=True)
    jobs = [(i, arm) for arm in WEIGHTS for i in range(448)]
    records = []
    with get_context("fork").Pool(8) as pool:
        for row in pool.imap(run, jobs, chunksize=4):
            records.append(row)
            if len(records) % 64 == 0:
                print(len(records), flush=True)
    table = pd.DataFrame(records).rename(columns={"departure": "offroad"})
    table.to_csv(DEV / "outcomes.csv", index=False)
    power(table)


if __name__ == "__main__":
    main()
