"""Extend the student-reached repair stream without reopening the sealed panels."""

import gzip
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
import torch

from ads.common.instances import GeneratedSource, array_hash, json_hash
from ads.common.new_ads_cases import freeze
from ads.common.randomness import named_stream
from ads.common.setup import load_world
from ads.comparison.highD.brake_anchors import protected
from ads.comparison.highD.braking import CACHE, FIT, OUTPUT, REPORT, SEED
from ads.diffusion_planner.repair_cohorts import cohort_settings, read

DEST = REPORT / "student"
KEYS = ["instance", "root", "exogenous"]
SIZES = {"training": 2048, "tail": 1024, "natural": 1024}
EXPANSION = DEST / "coverage"
TARGET = 500
SHARD_SIZE = 512
SHARDS = range(SIZES["training"] // SHARD_SIZE, 10)
NAME = "highD_student_reached_training"


def exclusions():
    known = protected()
    for name in ("training_stream", "natural_development"):
        known.update(pd.read_csv(REPORT / f"{name}.csv")[KEYS].values.ravel())
    known.update(
        pd.read_csv(REPORT / "archived_development.csv")[
            ["instance_id", "root", "exogenous_sha256"]
        ].values.ravel()
    )
    return known


def generate(shard):
    from ads.comparison.highD.safety_stream import physical

    torch.set_num_threads(1)
    sampler, _, _, assets = load_world(cohort_settings(NAME))
    stream = named_stream(NAME, shard)
    source = GeneratedSource(
        sampler,
        assets,
        master_seed=SEED,
        purpose="repair",
        source_kind="tail_generated",
        stream=stream,
    )
    rows = []
    for _ in range(SHARD_SIZE // 32):
        for item in source.sample(32):
            if item.parent_id is not None or item.purpose != "repair":
                raise ValueError("Expected an independent repair draw")
            path = CACHE / (item.instance_hash + ".npz")
            if not path.exists():
                item.save(path)
            rows.append(
                {
                    "panel": "training",
                    "stream": stream,
                    "draw": item.source_metadata["prior_draw_index"],
                    "physical": physical(item),
                    "assets": json_hash(assets),
                    "instance": item.instance_hash,
                    "root": item.root_sample_id,
                    "exogenous": array_hash(item.event.exogenous_state.as_dict(), {}),
                }
            )
    if source.index != len(rows) + len(source.rejections):
        raise ValueError("Unaccounted training proposals")
    print("training", shard, len(rows), source.index, flush=True)
    return rows


def validate(table):
    if (
        table.groupby("panel").size().to_dict() != SIZES
        or not table[KEYS].nunique().eq(len(table)).all()
        or exclusions().intersection(table[KEYS].values.ravel())
    ):
        raise ValueError("Invalid size or overlapping scenario identities")


def prior_identities():
    """Include independent rosters, archived training and unfinished search draws."""
    known = exclusions()
    pattern = re.compile(rb"[0-9a-f]{64}")
    for path in OUTPUT.parents[1].rglob("*"):
        if EXPANSION in path.parents:
            continue
        if path.name.endswith((".csv", ".csv.gz", ".json", ".jsonl")):
            with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as src:
                for line in src:
                    known.update(value.decode() for value in pattern.findall(line))
        elif path.name == "progress.pkl" and "formal" in path.parts:
            for row in pd.read_pickle(path)["rows"]:
                known.update(
                    x for x in row.values() if isinstance(x, str) and len(x) == 64
                )
    return known


def check_extension(table, known):
    settings = cohort_settings(NAME)
    settings["runtime"].update(device="cpu", world_device="cpu")
    sampler, _, _, current = load_world(settings)
    columns = [*KEYS, "physical"]
    if (
        table.isna().any().any()
        or not table[columns].nunique().eq(len(table)).all()
        or known.intersection(table[columns].values.ravel())
        or not table.panel.eq("training").all()
        or not table.assets.eq(json_hash(current)).all()
        or table.stream.tolist()
        != [named_stream(NAME, i) for i in SHARDS for _ in range(SHARD_SIZE)]
        or not pd.api.types.is_integer_dtype(table.draw)
        or table.draw.lt(0).any()
        or table.groupby("stream").draw.diff().le(0).any()
    ):
        raise ValueError("Overlapping, incomplete or incompatible repair stream")
    for stream, rows in table.groupby("stream", sort=False):
        source = GeneratedSource(
            sampler, current, master_seed=SEED, purpose="repair", stream=stream
        )
        if rows.root.tolist() != [source.prior_identity(i)[1] for i in rows.draw]:
            raise ValueError("Incorrect training root for stream and draw")


def protocol():
    return {
        "seed": SEED,
        "training_stream": NAME,
        "shards": list(SHARDS),
        "draws_per_shard": SHARD_SIZE,
        "purpose": "repair",
        "shield": False,
        "target": TARGET,
        "selection": "first verified distinct roots in original then shard and draw order",
        "initial": read(FIT / "conservative_training.json")["candidate"]["sha256"],
        "teacher": read(FIT / "protocol.json")["official"]["sha256"],
        "objective": "B: one-sided Huber after clipping, one shuffled pass, batch 8, Adam lr 1e-5",
    }


def extend():
    CACHE.mkdir(exist_ok=True)
    freeze(EXPANSION / "protocol.json", protocol())
    path = EXPANSION / "streams.csv"
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        results = pool.map(generate, SHARDS)
        known = prior_identities()
        table = pd.DataFrame(r for part in results for r in part)
    check_extension(table, known)
    if path.exists():
        pd.testing.assert_frame_equal(table, pd.read_csv(path))
    else:
        table.to_csv(path, index=False, mode="x")


if __name__ == "__main__":
    extend()
