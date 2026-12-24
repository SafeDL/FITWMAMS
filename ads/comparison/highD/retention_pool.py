"""Unranked natural highD roots reserved exclusively for retention training."""

import gzip
import re
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from ads.common.instances import array_hash
from ads.comparison.highD import discovery, safety_stream
from ads.comparison.protocol import SEED, freeze, seed, sha256

ROOT = safety_stream.DEST / "retention"
COUNT = 1024
BATCH = 32
STREAM = seed("highD", "retention", "natural")


def historical():
    known = safety_stream.history()
    base = safety_stream.DEST.parent
    for p in base.rglob("*"):
        if (
            p.name.endswith((".csv", ".csv.gz", ".json", ".jsonl"))
            and safety_stream.DEST not in p.parents
        ):
            with (gzip.open if p.suffix == ".gz" else open)(p, "rb") as f:
                for line in f:
                    known.update(v.decode() for v in re.findall(rb"[0-9a-f]{64}", line))
    return known


def generate():
    start = perf_counter()
    source = discovery.source(STREAM, "natural", purpose="repair")[0]
    freeze(
        ROOT / "protocol.json",
        {
            "master": SEED,
            "stream": STREAM,
            "source": sha256(Path(__file__)),
            "prior": "natural_generated",
            "purpose": "repair",
            "target": COUNT,
            "batch": BATCH,
            "assets": source.assets,
        },
    )
    denied = historical()
    for p in [
        safety_stream.DEST / "streams.csv",
        *safety_stream.DEST.glob("discovery/controls/*/admission.csv"),
    ]:
        data = pd.read_csv(p, low_memory=False)
        for col in (
            "root",
            "physical",
            "exogenous",
            "instance",
            "root_id",
            "root_sha256",
            "exogenous_sha256",
            "instance_id",
        ):
            if col in data:
                denied.update(data[col].dropna())
    folder = ROOT / "instances"
    folder.mkdir(exist_ok=True)
    rows = []
    for b in range(COUNT // BATCH):
        dest = folder / f"{b:03d}.pkl.gz"
        if dest.exists():
            items, steps, draws = pd.read_pickle(dest)
            source.index = draws
        else:
            before = source.generation_physics_steps
            items = source.sample(BATCH)
            steps = source.generation_physics_steps - before
            draws = source.index
            tmp = dest.with_suffix(".pending.gz")
            pd.to_pickle((items, steps, draws), tmp)
            tmp.replace(dest)
        assert len(items) == BATCH
        for j, item in enumerate(items):
            item.validate()
            assert item.purpose == "repair" and item.source_kind == "natural_generated"
            identities = {
                "root": item.root_sample_id,
                "instance": item.instance_hash,
                "physical": safety_stream.physical(item),
                "exogenous": array_hash(item.event.exogenous_state.as_dict(), {}),
            }
            if denied.intersection(identities.values()):
                raise ValueError(f"Root overlap in retention batch {b}, item {j}")
            denied.update(identities.values())
            rows.append(
                {
                    **identities,
                    "batch": b,
                    "index": j,
                    "draw": item.source_metadata["prior_draw_index"],
                    "batch_steps": steps,
                    "cumulative_proposals": draws,
                }
            )
        print(b, len(rows), draws, perf_counter() - start, flush=True)
    table = pd.DataFrame(rows)
    path = ROOT / "roots.csv"
    if path.exists():
        pd.testing.assert_frame_equal(table, pd.read_csv(path))
    else:
        table.to_csv(path, index=False, mode="x")


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate()
