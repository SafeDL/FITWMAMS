"""Seal the common analysis and unranked rosters before opening any outcomes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.comparison import acceptance_execution as execution
from ads.comparison import acceptance_intake as intake
from ads.comparison import acceptance_power as power
from ads.comparison import discovery_trial as trial
from ads.comparison import lane_acceptance as native
from ads.comparison.protocol import DOMAINS, SEED, TABLES, freeze, sha256

SIZE = TABLES / "acceptance_design.json"
LOCK = TABLES / "acceptance_seal.json"
GROUPS = trial.run.GROUPS
WIDTH = 10


def plan():
    path = TABLES / "acceptance_power.csv"
    data = pd.read_csv(path)
    ordered = []
    for n in power.SIZES:
        x = data[data.planned_per_layer.eq(n)].set_index(
            ["domain", "ads"], verify_integrity=True
        )
        assert set(x.index) == set(GROUPS.values())
        assert (
            x.base_development_pairs.eq(1024).all()
            and x.keep_development_pairs.eq(1024).all()
        )
        assert x.alpha.eq(power.ALPHA).all() and x.shrinkage.eq(0.7).all()
        assert x.joint_lower.notna().all()
        ordered.append(n)
        if x.joint_lower.ge(power.TARGET).all():
            break
    claims = {}
    for group, key in GROUPS.items():
        row = x.loc[key]
        claims[group] = (
            "both"
            if row.joint_lower >= power.TARGET
            else "base"
            if row.base_power >= power.TARGET
            else "estimate"
        )
    spec = {
        "n": ordered[-1],
        "power_table": sha256(path),
        "target": power.TARGET,
        "alpha": power.ALPHA,
        "claims": claims,
        "master": SEED,
        "primary": "tail_composite",
        "retention_margin": None,
    }
    freeze(SIZE, spec)
    print(spec)
    return spec


def layers(n):
    return ["tail", "natural"] + (
        ["tail_extension", "natural_extension"] if n > intake.CORE else []
    )


def inputs(d, n):
    base = intake.folder(d)
    records = []
    quota = pd.read_csv(base / "tail/quota.csv")
    for name in layers(n):
        path = base / name
        data = pd.read_csv(
            path / "admission.csv.gz",
            low_memory=False,
            float_precision="round_trip",
            dtype={"reference_seed": str},
        )
        cost = pd.read_csv(path / "cost.csv")
        protocol = json.loads((path / "protocol.json").read_text())
        lane = d in native.DOMAINS
        width = native.WIDTH if lane else intake.BATCH
        namespace = "native_acceptance" if lane else "acceptance"
        assert protocol["domain"] == d and protocol["stream"] == intake.seed(
            namespace, d, name
        )
        assert protocol["edges"] == intake.cuts(d) and protocol["width"] == width
        assert protocol["master"] == SEED and protocol["purpose"] == "final_test"
        assert protocol["prior"] == name.split("_")[0]
        assert cost.batch.tolist() == list(range(len(cost)))
        if lane:
            physical = pd.read_csv(path / "qualification.csv.gz")
            assert (
                physical.groupby("batch").background_steps.sum().tolist()
                == cost.background_steps.tolist()
            )
            assert (
                data.groupby("batch").attempts.sum().tolist() == cost.proposed.tolist()
            )
            assert protocol["source"] == sha256(Path(native.__file__))
            assert protocol["assign"] == sha256(Path(native.seal.__file__))
        else:
            module = intake.controls.high if d == "highD" else intake.controls.curves
            for source in (intake, intake.controls, module):
                file = Path(source.__file__)
                assert protocol["source"][file.name] == sha256(file)
            assert data.groupby("batch").size().tolist() == cost.proposed.tolist()
        x = data[data.admitted].copy()
        assert np.isfinite(x.risk).all() and x.groupby("batch").size().eq(width).all()
        assert len(x) == cost.admitted.sum() and cost.admitted.eq(width).all()
        if name == "tail":
            assert len(x) in (5000, 10000, 15000)
            counts = []
            for k in range(intake.CORE, len(x) + 1, intake.CORE):
                cells, chosen = intake.inventory(d, x.head(k), protocol["edges"])
                counts.extend(cells)
                if chosen:
                    assert k == len(x)
            assert chosen or k == intake.CEILING
            pd.testing.assert_frame_equal(
                pd.read_csv(path / "inventory.csv"),
                pd.DataFrame(counts),
                check_dtype=False,
            )
            pd.testing.assert_frame_equal(
                quota, pd.DataFrame(chosen, columns=quota.columns), check_dtype=False
            )
        else:
            assert len(x) == (
                n - intake.CORE if name.endswith("_extension") else intake.CORE
            )
        x["ordinal"] = np.arange(len(x))
        x["layer"] = name
        x["prior"] = name.split("_")[0]
        x["core"] = ~x.layer.str.endswith("_extension") & x.ordinal.lt(intake.CORE)
        x["paired"] = x.core | x.layer.str.endswith("_extension")
        x["quota"] = x.root_id.isin(quota.root_id)
        records.append(x)
    table = pd.concat(records, ignore_index=True)
    for c in intake.IDENTITIES:
        assert table[c].is_unique and table[c].notna().all()
    assert table.loc[table.paired].groupby("prior").size().tolist() == [n, n]
    assert table.loc[table.quota, "layer"].eq("tail").all()
    return table


def isolation(d, roster):
    denied = trial.previous(d, "formal")
    path = trial.controls.location(d, "tail").parents[1]
    paths = list(path.glob("formal/*/*/*/attempts.csv.gz"))
    design = json.loads((TABLES / "discovery_design.json").read_text())
    assert len(paths) == 4 * design["rounds"] * (2 if d == "highD" else 1)
    for p in paths:
        x = pd.read_csv(p, usecols=lambda k: k in trial.KEYS, low_memory=False)
        for field in x:
            denied.update(x[field].dropna())
    if d in native.DOMAINS:
        uniform = pd.read_csv(intake.folder(d).parent / "uniform_intake.csv.gz")
        for c in intake.IDENTITIES:
            denied.update(uniform[c].dropna())
    for c in trial.KEYS:
        if c in roster and not denied.isdisjoint(roster[c].dropna()):
            raise ValueError(f"{d}: {c} reused in evaluation")


def register():
    design = plan()
    inputs_sha = {}
    for d in DOMAINS:
        registry = inputs(d, design["n"])
        isolation(d, registry)
        folder = intake.folder(d)
        files = [folder / "tail" / f for f in ("quota.csv", "inventory.csv")]
        for name in layers(design["n"]):
            path = folder / name
            if d in native.DOMAINS:
                files.append(path / "qualification.csv.gz")
            files.extend(
                path / f for f in ("cost.csv", "protocol.json", "admission.csv.gz")
            )
            for r in pd.read_csv(path / "cost.csv").itertuples():
                assert sha256(path / f"{r.batch:03d}.pkl.gz") == r.sha256
        inputs_sha[d] = {str(p): sha256(p) for p in files}
    sources = [
        Path(m.__file__)
        for m in (
            execution,
            intake,
            native,
            native.seal,
            power,
            execution.end_risk,
            execution.retention,
            execution.natural_keep,
            execution.lane,
            execution.lane.native,
            execution.lane.vector,
            execution.controls,
            execution.controls.curves,
            execution.controls.curves.ring,
        )
    ]
    sources.extend(
        [
            Path(__file__),
            Path(__file__).with_name("acceptance_report.py"),
            SIZE,
            TABLES / "discovery_design.json",
            TABLES / "formal_cost.csv",
        ]
    )
    spec = {
        "master": SEED,
        "design": design,
        "inputs": inputs_sha,
        "weights": {g: execution.weights(*key) for g, key in GROUPS.items()},
        "sources": {str(p): sha256(p) for p in sources},
        "mode": "Emp",
        "purpose": "final_test",
        "shield": False,
        "batch": WIDTH,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    freeze(LOCK, spec)


def verify(group):
    d, m = GROUPS[group]
    spec = json.loads(LOCK.read_text())
    assert spec["device"] == torch.cuda.get_device_name() and spec["torch"] == str(
        torch.__version__
    )
    for p, digest in {**spec["sources"], **spec["inputs"][d]}.items():
        assert digest == sha256(Path(p)), p
    assert spec["weights"][group] == execution.weights(d, m)
    assert not spec["shield"] and spec["batch"] == WIDTH
    return spec


def evaluate(group, worker=0, workers=1):
    """Partition whole input batches so the inference batches stay identical."""
    if not 0 <= worker < workers:
        raise ValueError("Worker must be in [0, workers)")
    spec = verify(group)
    d, m = GROUPS[group]
    root = intake.folder(d)
    dest = root / m
    roster = inputs(d, spec["design"]["n"])
    engine = execution.Executor(d, m)
    start = perf_counter()
    batches = roster.groupby(["layer", "batch"], sort=False)
    for index, ((layer, b), bank) in enumerate(batches):
        if index % workers != worker or not (bank.paired | bank.quota).any():
            continue
        path = dest / layer / f"{b:03d}.pkl.gz"
        if path.exists():
            continue
        folder = root / layer
        src = folder / path.name
        assert sha256(src) == pd.read_csv(folder / "cost.csv").iloc[b].sha256
        items = pd.read_pickle(src)[1]
        keys = [i.instance_hash if d == "highD" else i[0]["instance_id"] for i in items]
        assert keys == bank.instance_id.tolist()
        data = {
            k: intake.controls.decode(d, item, engine.obs)
            for k, item in zip(bank.instance_id, items, strict=True)
        }
        rows = []
        for arm in execution.ARMS:
            required = bank[bank.paired | (bank.quota & (arm == "Base"))]
            quota = (
                set(required[required.quota].instance_id) if arm == "Base" else set()
            )
            for offset in range(0, len(required), WIDTH):
                ids = required.iloc[offset : offset + WIDTH].instance_id.tolist()
                before = perf_counter()
                results = list(engine.rollouts([data[k] for k in ids], arm, quota))
                duration = perf_counter() - before
                assert sorted(ids) == sorted(r["instance"] for r in results)
                for r in results:
                    assert r["violation"] == (r["collision"] or r["offroad"])
                    assert 0 < r["steps"] <= 149 and np.isfinite(r["progress_m"])
                    assert not r.get("verified", False) or (
                        r["instance"] in quota
                        and r["world_valid_prefix"]
                        and r["violation"]
                    )
                    rows.append(
                        {
                            **r,
                            "arm": arm,
                            "weight": spec["weights"][group][arm],
                            "batch_share_s": duration / len(ids),
                        }
                    )
        path.parent.mkdir(exist_ok=True, parents=True)
        pending = path.with_suffix(".pending.gz")
        pd.to_pickle((sha256(LOCK), rows), pending)
        pending.replace(path)
        print(group, layer, b, len(rows), perf_counter() - start, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "extend", "seal", *GROUPS))
    parser.add_argument("domain", nargs="?", choices=DOMAINS)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "extend":
        if not args.domain:
            parser.error("Choose a domain to extend")
        extra = plan()["n"] - intake.CORE
        if extra:
            for prior in ("tail", "natural"):
                generator = native if args.domain in native.DOMAINS else intake
                generator.generate(args.domain, prior, extra)
    elif args.stage == "seal":
        register()
    else:
        evaluate(args.stage, args.worker, args.workers)
