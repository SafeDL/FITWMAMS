"""Freeze the early replication before drawing any development outcomes."""

import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.instances import GeneratedSource, array_hash, file_hash, json_hash
from ads.common.randomness import PolicyRandomContext, named_stream
from ads.common.setup import load_policy, load_world
from ads.comparison.highD.braking import CACHE, FIT, MODEL, OUTPUT, REPORT, SEED
from ads.comparison.highD.student_panel import PANEL, SHARD, excluded
from ads.comparison.highD.student_stream import KEYS, SIZES
from ads.diffusion_planner.front_brake_policy import RULE
from ads.diffusion_planner.repair import configure_local_updates
from ads.diffusion_planner.repair_cohorts import cohort_settings, read, verify

DEST = REPORT / "early"
NAME = "highD_early_braking"
PLAN = DEST / "protocol.json"
STREAMS = DEST / "streams.csv"
PANELS = ("tail", "natural")
ARMS = ("B", "D")
FINAL = DEST / "independent"


def original():
    return {
        "base": verify(read(FIT / "protocol.json")["official"]),
        "A": verify(read(FIT / "early_training.json")["candidate"]),
    }


def history():
    known = excluded()
    known.update(pd.read_csv(PANEL)[KEYS].values.ravel())
    # Include even file-stem identities in the archived training and validation banks.
    for path in (OUTPUT / "materials").rglob("*.json"):
        known.update(re.findall(r"[0-9a-f]{64}", path.read_text()))
    return known


def exclusions(known):
    return {"count": len(known), "sha256": json_hash(sorted(known))}


def freeze():
    paths = original()
    checkpoint = read(FIT / "early_training.json")
    layers = configure_local_updates(load_policy(MODEL, paths["A"], device="cuda"))
    if checkpoint["updates"] != 250 or checkpoint["trainable"] != layers:
        raise ValueError("Different starting point or local layers")
    assets = {}
    reference = pd.read_csv(PANEL).groupby("panel").assets
    for k in PANELS:
        assets[k] = load_world(cohort_settings(NAME), distribution=k + "_generated")[-1]
        if set(reference.get_group(k)) != {json_hash(assets[k])}:
            raise ValueError("Different world or generator from student study")
    atomic_json(
        PLAN,
        {
            "seed": SEED,
            "name": NAME,
            "arms": {k: file_hash(p) for k, p in paths.items()},
            "trainable": layers,
            "updates": 250,
            "assets": assets,
            "excluded": exclusions(history()),
            "sizes": SIZES,
            "prior": "named_stream(seed, name, purpose, panel, shard)",
            "shard": SHARD,
            "acquisition": {
                "B": "A prefix, require release",
                "D": "Base prefix, no release filter",
                "rule": RULE,
                "first_decisions": [1, 24],
                "verified_suffixes": 2,
                "selection": "permutation by named_stream(seed, name, arm), truncate to smaller eligible pool before gradient checks",
            },
            "training": {
                "steps": 32,
                "batch": 8,
                "optimizer": "Adam",
                "rate": 1e-5,
                "coefficient": 1,
                "loss": "clipped unilateral Huber plus squared weight change",
                "schedule": "default_rng(seed), choice without replacement per step",
                "viable": ">=8 verified, positive gradient draws and changed weights",
            },
            "shield": False,
            "development": "tail union decreases, natural union and both components each panel do not increase",
            "power": {
                "minimum_pp": {"base": 0.5, "D": 0.25},
                "candidates": list(range(SHARD, 8193, SHARD)),
                "budget_per_panel": 8192,
                "shrinkage": 0.70,
                "target": 0.85,
                "alpha": 0.05,
                "order": ["base", "D"],
                "endpoint": "tail B minus reference, two-sided paired CI upper < 0",
                "selection": "smallest joint n with sum(power)-1 >= target if both eligible, else smallest powered primary n; stop if no formal primary",
                "secondary": "only after B acceptance including development safeguards; D requires matched budget and development pass",
            },
            "source": file_hash(Path(__file__)),
        },
    )


def generate(job):
    torch.set_num_threads(1)
    purpose, panel, shard = job
    domain = "natural" if panel == "natural" else "tail"
    kind = domain + "_generated"
    sampler, _, _, assets = load_world(cohort_settings(NAME), distribution=kind)
    if assets != read(PLAN)["assets"][domain]:
        raise ValueError("World asset mismatch")
    stream = named_stream(SEED, NAME, purpose, panel, shard)
    source = GeneratedSource(
        sampler,
        assets,
        master_seed=SEED,
        purpose=purpose,
        stream=stream,
        source_kind=kind,
    )
    rows = []
    for _ in range(SHARD // 32):
        for item in source.sample(32):
            if (
                item.parent_id is not None
                or item.purpose != purpose
                or item.source_kind != kind
            ):
                raise ValueError("Unexpected draw")
            uid = item.instance_hash
            path = CACHE / (uid + ".npz")
            if not path.exists():
                item.save(path)
            rows.append(
                {
                    "panel": panel,
                    "shard": shard,
                    "prior": stream,
                    "draw": item.source_metadata["prior_draw_index"],
                    "instance": uid,
                    "root": item.root_sample_id,
                    "exogenous": array_hash(item.event.exogenous_state.as_dict(), {}),
                    "stream": PolicyRandomContext(
                        MODEL, SEED, "training" if purpose == "repair" else purpose, uid
                    ).identity,
                    "file_sha256": file_hash(path),
                    "assets": json_hash(assets),
                }
            )
    if source.index != SHARD + len(source.rejections):
        raise ValueError("Unaccounted draws")
    print(job, source.index, len(rows), flush=True)
    return rows


def validate(table, sizes, known, final=False):
    plan = read(PLAN)
    if (
        table.groupby("panel").size().to_dict() != sizes
        or table[KEYS + ["stream"]].nunique().ne(len(table)).any()
        or known.intersection(table[KEYS].values.ravel())
        or table.groupby("prior").size().ne(SHARD).any()
        or table.duplicated(["prior", "draw"]).any()
    ):
        raise ValueError("Mixed identities, overlapping or missing roots")
    for (panel, shard), group in table.groupby(["panel", "shard"]):
        purpose = (
            "final_test"
            if final
            else ("repair" if panel == "training" else "development")
        )
        assets = plan["assets"]["natural" if panel == "natural" else "tail"]
        if (
            not group.assets.eq(json_hash(assets)).all()
            or not group.prior.eq(named_stream(SEED, NAME, purpose, panel, shard)).all()
        ):
            raise ValueError("Wrong generation stream")
    return {
        "excluded": exclusions(known),
        "sizes": sizes,
        "overlap": 0,
        "unique": table[KEYS + ["stream"]].nunique().to_dict(),
    }


def draw(folder, sizes, known, protocol, final=False):
    path = folder / ("panel.csv" if final else "streams.csv")
    jobs = [
        (
            "final_test" if final else ("repair" if p == "training" else "development"),
            p,
            i,
        )
        for p, n in sizes.items()
        for i in range(n // SHARD)
    ]
    if not path.exists():
        if read(PLAN)["source"] != file_hash(Path(__file__)):
            raise ValueError("Cannot generate new draws under a different protocol")
        CACHE.mkdir(exist_ok=True)
        with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
            table = pd.DataFrame(r for part in pool.map(generate, jobs) for r in part)
        validate(table, sizes, known, final)
        table.to_csv(path, index=False, mode="x")
    table = pd.read_csv(path)
    audit = validate(table, sizes, known, final)
    atomic_json(
        folder / "seal.json",
        dict(protocol=file_hash(protocol), panel=file_hash(path), **audit),
    )
    return table


def checked():
    known = history()
    plan = read(PLAN)
    if plan["excluded"] != exclusions(known) or plan["arms"] != {
        k: file_hash(v) for k, v in original().items()
    }:
        raise ValueError("Changed early protocol inputs")
    table = pd.read_csv(STREAMS)
    audit = validate(table, SIZES, known)
    if read(DEST / "seal.json") != dict(
        protocol=file_hash(PLAN), panel=file_hash(STREAMS), **audit
    ):
        raise ValueError("Different training or development seal")
    return table


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    with locked(DEST / "freeze.lock"):
        torch.set_num_threads(1)
        freeze()
        draw(DEST, SIZES, history(), PLAN)
        print(checked().groupby("panel").size())
