"""Audit solutions by unassisted students on original training failures and development."""

import argparse
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

from ads.carl.exiD import handback_pilot as pilot
from ads.carl.exiD import imitation_development as dev
from ads.carl.exiD.handback_training import FIT, OUT, handback, native, search
from ads.common.cross_domain_evaluate import assess_final_world
from ads.comparison.protocol import SEED, freeze, sha256

EVAL = OUT / "evaluation"
ARMS = ("Base", "Natural-Keep-Only", *handback.ARMS)


def weights():
    old = dev.weights()
    check = dev.read(dev.DEV / "frozen_weights.json")
    paths = {arm: old[arm] for arm in ARMS[:2]}
    for arm, path in paths.items():
        assert sha256(path) == check["weights"][arm]
    for arm in handback.ARMS:
        path = FIT / arm / "weights.pth"
        info = dev.read(path.parent / "receipt.json")
        assert (
            info["protocol"] == sha256(FIT / "protocol.json") and info["updates"] == 250
        )
        assert not info["shield"] and info["weight"] == sha256(path)
        paths[arm] = path
    return paths


@lru_cache(None)
def policy(arm):
    return search.CaRLLanelet("cuda", checkpoint=paths[arm])


def execute(index):
    panel, item = records[index]
    key = item[0]["instance_id"]
    dest = EVAL / panel / (key + ".csv")
    if dest.exists():
        return
    rows = []
    for arm in ARMS:
        world, actions = search.execute(item, assets, policy(arm))
        assert not any(a["fallback"] for a in actions)
        outcome = assess_final_world({}, world, "exiD")
        if arm == "Base":
            saved = item[0] if panel == "training" else baseline.loc[key]
            assert (
                outcome["collision"] == saved["collision"]
                and outcome["offroad"] == saved["offroad"]
            )
            assert (
                world.frame
                == saved["ads_steps" if panel == "training" else "physics_steps"]
            )
        rows.append(
            dict(
                panel=panel,
                arm=arm,
                instance_id=key,
                root=item[0]["root_sha256"],
                status=native.status(world),
                **outcome
            )
        )
    tmp = dest.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(dest)


def report():
    tables = []
    for panel, item in records:
        key = item[0]["instance_id"]
        table = pd.read_csv(
            EVAL / panel / (key + ".csv"), dtype={"instance_id": str, "root": str}
        )
        assert tuple(table.arm) == ARMS and table.instance_id.eq(key).all()
        tables.append(table)
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(OUT / "student_outcomes.csv.gz", index=False)
    rows = []
    for name, panel in data.groupby("panel"):
        base = panel[panel.arm == "Base"].set_index(
            "instance_id", verify_integrity=True
        )
        for arm, part in panel.groupby("arm"):
            other = part.set_index("instance_id", verify_integrity=True).loc[base.index]
            valid = base.world_valid_prefix & other.world_valid_prefix
            safe = valid & ~base.violation & ~other.violation
            solved = valid & base.violation & other.status.eq("safe")
            summary = {
                "panel": name,
                "arm": arm,
                "total": len(base),
                "valid": valid.sum(),
                "background_invalid": (~valid).sum(),
                "physical_steps": other.physical_steps.sum(),
                "solved": solved.sum(),
                "solved_rate": solved.sum()
                / max(1, (base.world_valid_prefix & base.violation).sum()),
                "solved_collisions": (solved & base.collision).sum(),
                "solved_offroad": (solved & base.offroad).sum(),
                "common_safe": safe.sum(),
                "progress_delta_m": (other.progress_m - base.progress_m)[safe].mean(),
            }
            for label in ("collision", "offroad", "violation"):
                a, b = base[label], other[label]
                summary.update(
                    {
                        label + "_before": (a & valid).sum(),
                        label + "_after": (b & valid).sum(),
                        label + "_added": (~a & b & valid).sum(),
                        label + "_removed": (a & ~b & valid).sum(),
                        label + "_net": ((b.astype(int) - a.astype(int))[valid]).sum(),
                    }
                )
            rows.append(summary)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "student_resolution.csv", index=False)
    print(
        results[
            [
                "panel",
                "arm",
                "total",
                "valid",
                "solved",
                "collision_net",
                "offroad_net",
                "violation_net",
            ]
        ].to_string(index=False)
    )


def main(workers):
    global paths, records, assets, baseline
    torch.set_num_threads(1)
    cases = pilot.register()
    obs = search.Observations("exiD", search.WORLD)
    assets = search.world_assets(obs)
    paths = weights()
    source = dev.DEV / "outcomes.csv"
    assert sha256(source) == dev.read(dev.DEV / "frozen_weights.json")["development"]
    baseline = (
        pd.read_csv(source)
        .query("arm=='Base'")
        .set_index("instance", verify_integrity=True)
    )
    roster = pd.read_csv(dev.ROSTER)
    dev.disjoint("exiD", roster)
    records = [("development", item) for item in dev.entries("exiD")]
    assert (
        {item[0]["instance_id"] for _, item in records}
        == set(roster.instance)
        == set(baseline.index)
    )
    assert len(records) == 448
    records.extend(
        ("training", native.entry(row, obs)) for row in cases.to_dict("records")
    )
    freeze(
        EVAL / "protocol.json",
        {
            "seed": SEED,
            "training": sha256(FIT / "protocol.json"),
            "shield": False,
            "source": sha256(Path(__file__)),
            "dev": sha256(dev.ROSTER),
            "weights": {a: sha256(p) for a, p in paths.items()},
        },
    )
    for name in ("training", "development"):
        (EVAL / name).mkdir(exist_ok=True)
    todo = [
        i
        for i, (name, item) in enumerate(records)
        if not (EVAL / name / (item[0]["instance_id"] + ".csv")).exists()
    ]
    if todo:
        with get_context("fork").Pool(workers) as pool:
            for j, _ in enumerate(pool.imap_unordered(execute, todo), 1):
                if j % 50 == 0:
                    print(j, len(todo), flush=True)
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
