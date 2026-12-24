"""Seal M1 input assignments, then execute each Step E tail Base batch once."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import acceptance as study
from ads.comparison import quota_isolation, quota_scale
from ads.comparison.protocol import DOMAINS, SEED, freeze, sha256
from ads.comparison.quota_scale import OUTPUT, manifest, scales
from ads.failure_search import risk_quota
from process_dataset.shared import risk_bands

SIZE = 7500
LOCK = OUTPUT / "quota_design.json"
POOL = OUTPUT / "quota_pool.csv"
ROSTER = OUTPUT / "quota_roster.csv"
INVENTORY = OUTPUT / "quota_cells.csv"
FRONT = OUTPUT / "quota_admission.csv"


def stock(domain):
    registry = study.inputs(domain, SIZE)
    bank = registry[registry.paired & registry.prior.eq("tail")].copy()
    assert len(bank) == SIZE and bank.topology.nunique() == study.intake.SITES[domain]
    charges = []
    for layer, group in bank.groupby("layer", sort=False):
        path = study.intake.folder(domain) / layer
        cost = pd.read_csv(path / "cost.csv")
        cost = cost[cost.batch.isin(group.batch)].copy()
        assert cost.admitted.sum() == len(group)
        for row in cost.itertuples():
            assert sha256(path / f"{row.batch:03d}.pkl.gz") == row.sha256
        charges.append(
            cost.assign(
                domain=domain, layer=layer, rejected=cost.proposed - cost.admitted
            )
        )
    cols = ["layer", "batch", "ordinal", "topology", "risk", *study.intake.IDENTITIES]
    x = bank[cols].assign(domain=domain)
    for method, limits in scales(domain).items():
        x[method] = risk_bands.classify(x.risk, limits)
    return x, pd.concat(charges), quota_isolation.isolation(domain, bank)


def register():
    assert json.loads(study.SIZE.read_text())["n"] == SIZE
    pools, charges, cells, roster = [], [], [], []
    audit = {}
    for d in DOMAINS:
        x, cost, audit[d] = stock(d)
        print(d, audit[d], flush=True)
        pools.append(x)
        charges.append(cost)
        for size in [600] if d == "exiD" else [600, 1200]:
            for cell, ids in risk_quota.delivery(x, scales(d), size, SEED):
                cells.append(dict(domain=d, **cell))
                roster.extend(
                    dict(
                        domain=d,
                        root_id=k,
                        **{
                            c: cell[c]
                            for c in ("size", "method", "profile", "site", "band")
                        },
                    )
                    for k in ids
                )
    plan = pd.DataFrame(roster)
    groups = ["domain", "size", "method", "profile"]
    assert not plan.duplicated(groups + ["root_id"]).any()
    assert pd.DataFrame(cells).shortfall.eq(0).all()
    for (_, n), part in plan.groupby(groups[:2]):
        sites = part.groupby(groups[2:] + ["site"]).size().unstack(fill_value=0)
        assert (
            len(sites) == 9
            and sites.sum(axis=1).eq(n).all()
            and sites.nunique().eq(1).all()
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, frame in [
        (ROSTER, plan),
        (INVENTORY, pd.DataFrame(cells)),
        (POOL, pd.concat(pools)),
        (FRONT, pd.concat(charges)),
    ]:
        if path.exists():
            assert frame.to_csv(index=False) == path.read_text()
        else:
            frame.to_csv(path, index=False)
    files = [
        POOL,
        FRONT,
        INVENTORY,
        ROSTER,
        study.SIZE,
        Path(__file__),
        Path(__file__).with_name("quota_report.py"),
    ]
    files.extend(
        Path(m.__file__)
        for m in (
            study,
            study.intake,
            study.execution,
            study.execution.end_risk,
            study.execution.retention,
            study.execution.lane,
            study.execution.lane.native,
            study.execution.lane.vector,
            study.execution.controls,
            study.execution.controls.curves.ring,
            risk_quota,
            quota_scale,
            quota_isolation,
            risk_bands,
        )
    )
    freeze(
        LOCK,
        {
            "master": SEED,
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "world": "Emp",
            "shield": False,
            "purpose": "final_test",
            "batch": study.WIDTH,
            "per_domain": SIZE,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "selection": "acceptance.paired tail: 5000 core + 2500 extension, common observed support for all quotas",
            "scales": {d: manifest(d) for d in DOMAINS},
            "isolation": audit,
            "primary": "all seeds, collision OR offroad; B3/B1, one-sided Fisher greater, nominal alpha 0.01 per ADS",
            "oos": "OOS vs B3 Fisher less, descriptive; empty denominators undefined",
            "quota": "largest remainder by shared site capacity, nested common random prefixes",
            "budget": "minimum full cost within ADS and size including all intake, ADS and replay steps",
            "qualified": "verified valid failure divided by all assigned seeds",
            "weights": {
                g: study.execution.weights(*dm)["Base"]
                for g, dm in study.GROUPS.items()
            },
            "files": {str(p): sha256(p) for p in files},
        },
    )


def check(group):
    lock = json.loads(LOCK.read_text())
    for file, digest in lock["files"].items():
        assert sha256(Path(file)) == digest, file
    assert (
        study.execution.weights(*study.GROUPS[group])["Base"] == lock["weights"][group]
    )
    assert (
        lock["batch"] == study.WIDTH and lock["world"] == "Emp" and not lock["shield"]
    )
    assert lock["master"] == SEED and lock["purpose"] == study.execution.MODE
    return lock, sha256(LOCK)


def batches(group):
    d, _ = study.GROUPS[group]
    pool = pd.read_csv(POOL, float_precision="round_trip").query("domain==@d")
    cost = pd.read_csv(FRONT).query("domain==@d").set_index(["layer", "batch"])
    for (layer, b), rows in pool.groupby(["layer", "batch"], sort=False):
        src = study.intake.folder(d) / layer / f"{b:03d}.pkl.gz"
        dest = OUTPUT / "base" / group / layer
        for start in range(0, len(rows), study.WIDTH):
            yield (
                dest / f"{b:03d}-{start:03d}.pkl.gz",
                src,
                cost.loc[(layer, b), "sha256"],
                start,
                rows.iloc[start : start + study.WIDTH],
            )


def execute(group, worker, workers):
    assert 0 <= worker < workers
    d, m = study.GROUPS[group]
    spec, digest = check(group)
    assert spec["device"] == torch.cuda.get_device_name() and spec["torch"] == str(
        torch.__version__
    )
    engine = study.execution.Executor(d, m, arms=("Base",))
    current = None
    for index, (file, src, checksum, start, rows) in enumerate(batches(group)):
        if index % workers != worker or file.exists():
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        pending = file.with_suffix(".pending.gz")
        with pending.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if file.exists():
                continue
            if current != src:
                assert sha256(src) == checksum
                items = pd.read_pickle(src)[1]
                current = src
            part = items[start : start + study.WIDTH]
            ids = [
                i.instance_hash if d == "highD" else i[0]["instance_id"] for i in part
            ]
            assert ids == rows.instance_id.tolist()
            batch = [study.intake.controls.decode(d, i, engine.obs) for i in part]
            before = perf_counter()
            values = list(engine.rollouts(batch, "Base", set(ids)))
            elapsed = perf_counter() - before
            assert sorted(ids) == sorted(r["instance"] for r in values)
            for r in values:
                assert 0 < r["steps"] <= 149 and np.isfinite(r["progress_m"])
                assert r["violation"] == (r["collision"] or r["offroad"])
                assert not r.get("verified") or (
                    r["world_valid_prefix"] and r["violation"]
                )
                r.update(
                    arm="Base",
                    weight=spec["weights"][group],
                    batch_share_s=elapsed / len(values),
                )
            pd.to_pickle((digest, values), pending)
            pending.replace(file)
            print(group, index, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", *study.GROUPS])
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.stage == "seal":
        register()
    else:
        execute(args.stage, args.worker, args.workers)
