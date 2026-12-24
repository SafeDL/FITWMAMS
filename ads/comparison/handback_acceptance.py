"""Seal all students together, then evaluate each once on the 6.3 paired panels."""

import argparse
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import acceptance as panel
from ads.comparison import acceptance_execution as native
from ads.comparison import acceptance_report
from ads.comparison import handback_models as models
from ads.comparison import handback_supply as supply
from ads.comparison import matching_search as study
from ads.comparison.protocol import DOMAINS, SEED, TABLES, freeze, sha256

LOCK = TABLES / "handback_acceptance.json"
N = 7500
PRIOR = ("natural", "tail")
FIELDS = ["root_id", "instance_id", "layer", "prior", "batch"]
ORDER = ("exiD", "diffusion_planner", "carl", "rounD", "inD")


def location(group):
    return supply.folder(group) / "acceptance"


def registry(domain):
    data = panel.inputs(domain, N)
    records = data.loc[data.paired, FIELDS].reset_index(drop=True)
    assert records.groupby("prior").size().to_dict() == dict.fromkeys(PRIOR, N)
    assert records.instance_id.is_unique and records.root_id.is_unique
    return data, records


def isolation(domain, data):
    ids = study.identities(data)
    assert ids.issubset(study.verify(domain))
    rows = []
    for stage in study.STAGES:
        for job in study.jobs(stage):
            if study.GROUPS[job[0]][0] != domain:
                continue
            _, attempts = supply.report.read(job)
            tested = study.identities(attempts[attempts.admitted])
            rows.append(
                {
                    "domain": domain,
                    "stage": stage,
                    "group": job[0],
                    "run": job[2],
                    "arm": job[3],
                    "identities": len(tested),
                    "overlap": len(ids & tested),
                }
            )
    if domain == "exiD":
        pilot = supply.folder("exiD").parent
        for file in [pilot / "failures.csv", pilot / "student_outcomes.csv.gz"]:
            tested = study.keys(file)
            rows.append(
                {
                    "domain": domain,
                    "stage": "pilot",
                    "group": "exiD",
                    "run": 0,
                    "arm": file.stem,
                    "identities": len(tested),
                    "overlap": len(ids & tested),
                }
            )
    assert all(r["overlap"] == 0 for r in rows)
    return rows


def register():
    design = panel.plan()
    assert design["n"] == N and set(design["claims"].values()) == {"both"}
    assert set(ORDER) == set(models.GROUPS)
    weights = {g: models.weights(g) for g in ORDER}
    files = [
        panel.SIZE,
        study.DESIGN,
        Path(__file__),
        Path(__file__).with_name("handback_effects.py"),
        TABLES / "matching_formal_paired.csv",
    ]
    files.extend(
        Path(m.__file__)
        for m in (
            panel,
            panel.intake,
            panel.native,
            panel.native.seal,
            panel.power,
            acceptance_report,
            native,
            native.end_risk,
            native.retention,
            native.natural_keep,
            native.lane,
            native.lane.native,
            native.lane.vector,
            native.controls,
            native.controls.curves,
            native.controls.curves.ring,
            models,
            supply,
        )
    )
    for g in ORDER:
        root = supply.folder(g)
        files.extend(
            [
                root / "protocol.json",
                root / "capacity.csv",
                root / "roster.csv",
                root / "student_resolution.csv",
                models.training(g) / "protocol.json",
            ]
        )
    for stage in study.STAGES:
        files.extend(
            TABLES / f"matching_{stage}_{suffix}.csv"
            for suffix in ["isolation", "totals"]
        )
    checks = []
    for d in DOMAINS:
        data, records = registry(d)
        checks.extend(isolation(d, data))
        folder = panel.intake.folder(d)
        files.extend(folder / "tail" / f for f in ["quota.csv", "inventory.csv"])
        for layer in panel.layers(N):
            sub = folder / layer
            files.extend(
                sub / f for f in ["protocol.json", "cost.csv", "admission.csv.gz"]
            )
            if d in panel.native.DOMAINS:
                files.append(sub / "qualification.csv.gz")
            for r in pd.read_csv(sub / "cost.csv", dtype={"sha256": str}).itertuples():
                assert sha256(sub / f"{r.batch:03}.pkl.gz") == r.sha256
        roster = TABLES / f"{d}_handback_roots.csv"
        records.to_csv(roster, index=False)
        files.append(roster)
    audit = TABLES / "handback_isolation.csv"
    pd.DataFrame(checks).to_csv(audit, index=False)
    files.append(audit)
    freeze(
        LOCK,
        {
            "master": SEED,
            "design": design,
            "weights": weights,
            "files": {str(f): sha256(f) for f in files},
            "shield": False,
            "mode": "Emp",
            "purpose": "final_test",
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "width": panel.WIDTH,
            "primary": "paired tail violation against both Base and Natural-Keep-Only, valid and worst two-sided 99% upper limits strictly negative",
            "online": "D_minimal must pass the primary gate and both bounds against B_minimal and C_minimal, contingent on formal discovery and coverage",
            "secondary": "natural, component effects, common safe progress, allF gradient, A-D contrasts and supplemental controls",
            "reuse": "6.3 paired roster; M1 evaluated a subset with Base only; all repair identities excluded",
        },
    )


def verify(group):
    spec = json.loads(LOCK.read_text())
    assert all(sha256(Path(f)) == v for f, v in spec["files"].items())
    assert models.weights(group) == spec["weights"][group]
    return spec


def roster(domain):
    return pd.read_csv(TABLES / f"{domain}_handback_roots.csv", dtype=supply.TYPES)


class Executor(native.Executor):
    def __init__(self, group, arm):
        d = models.GROUPS[group][0]
        self.domain = d
        self.agents = {arm: models.policy(group, arm)}
        self.obs = self.assets = None
        if d == "highD":
            self.factory = native.retention.modes.Factory("Emp", 0.0)
        elif d != "rounD":
            data = panel.power.original.data
            self.obs = data.Observations(
                d,
                panel.power.original.highway_base.WORLD if d == "exiD" else data.WORLD,
            )
            self.assets = panel.power.original.world_assets(self.obs)


@lru_cache(maxsize=1)
def engine(group, arm):
    return Executor(group, arm)


def tasks(group, arms):
    d = models.GROUPS[group][0]
    records = roster(d)
    batches = []
    for layer, part in records.groupby("layer", sort=False):
        root = panel.intake.folder(d) / layer
        costs = pd.read_csv(root / "cost.csv", dtype={"sha256": str}).set_index(
            "batch", verify_integrity=True
        )
        for b, x in part.groupby("batch", sort=False):
            src = root / f"{b:03}.pkl.gz"
            batches.append((layer, src, costs.at[b, "sha256"], x.instance_id.tolist()))
    for arm, weight in arms.items():
        for layer, src, digest, keys in batches:
            dest = location(group) / arm / layer / src.name
            yield group, arm, weight, src, digest, keys, dest


def evaluate(job):
    group, arm, weight, src, digest, keys, dest = job
    if dest.exists():
        return
    assert sha256(src) == digest
    e = engine(group, arm)
    items = pd.read_pickle(src)[1]
    available = [
        i.instance_hash if e.domain == "highD" else i[0]["instance_id"] for i in items
    ]
    assert keys == available
    batch = [panel.intake.controls.decode(e.domain, i, e.obs) for i in items]
    rows = []
    for start in range(0, len(batch), panel.WIDTH):
        before = perf_counter()
        segment = batch[start : start + panel.WIDTH]
        results = list(e.rollouts(segment, arm, set()))
        elapsed = perf_counter() - before
        assert sorted(r["instance"] for r in results) == sorted(
            keys[start : start + panel.WIDTH]
        )
        for r in results:
            assert r["violation"] == (r["collision"] or r["offroad"])
            assert (
                0 < r["steps"] <= 149
                and np.isfinite(r["progress_m"])
                and r["witness_steps"] == 0
            )
            rows.append(
                dict(**r, arm=arm, weight=weight, batch_share_s=elapsed / len(segment))
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".pending.gz")
    pd.to_pickle((sha256(LOCK), rows), pending)
    pending.replace(dest)


def main(group, workers):
    torch.set_num_threads(1)
    arms = verify(group)["weights"][group]
    todo = [j for j in tasks(group, arms) if not j[-1].exists()]
    if todo:
        with get_context("fork").Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(evaluate, todo), 1):
                if i % 100 == 0:
                    print(group, i, len(todo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("register", *ORDER))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.group == "register":
        register()
    else:
        main(args.group, args.workers)
