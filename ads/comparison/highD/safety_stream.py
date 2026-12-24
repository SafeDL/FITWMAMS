"""Independent highD development streams with pre-execution physical and seed exclusions."""

import gzip
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

from ads.common.instances import GeneratedSource, array_hash, json_hash
from ads.common.new_ads_cases import freeze
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import load_world
from ads.comparison.highD.early_stream import (
    CACHE,
    MODEL,
    OUTPUT,
    SEED,
    cohort_settings,
    history,
)
from ads.comparison.protocol import TABLES, seed, sha256
from ads.diffusion_planner.repair_cohorts import read

DEST = OUTPUT.parents[1] / "safety"
SIZES = {
    "calibration": 256,
    "natural": 1024,
    "tail": 1024,
    "mechanism": 1024,
    "knots": 256,
}
PURPOSE = "development"


def physical(item):
    return array_hash(
        {
            k: v
            for k, v in item.arrays().items()
            if k in ("initial_states", "vehicle_dimensions", "valid")
        },
        {},
    )


def generate(job):
    panel, shard = job
    torch.set_num_threads(1)
    kind = (
        "natural_generated" if panel in ("calibration", "natural") else "tail_generated"
    )
    sampler, _, _, assets = load_world(
        cohort_settings("highD_safety"), distribution=kind
    )
    stream = seed("highD", panel, shard)
    source = GeneratedSource(
        sampler,
        assets,
        master_seed=SEED,
        purpose=PURPOSE,
        stream=stream,
        source_kind=kind,
    )
    rows = []
    for _ in range(8):
        for item in source.sample(32):
            uid = item.instance_hash
            path = CACHE / (uid + ".npz")
            if not path.exists():
                item.save(path)
            rows.append(
                dict(
                    panel=panel,
                    shard=shard,
                    prior=stream,
                    draw=item.source_metadata["prior_draw_index"],
                    root=item.root_sample_id,
                    instance=uid,
                    physical=physical(item),
                    exogenous=array_hash(item.event.exogenous_state.as_dict(), {}),
                    stream=PolicyRandomContext(MODEL, SEED, PURPOSE, uid).identity,
                    carl_stream=PolicyRandomContext(
                        "carl", SEED, PURPOSE, uid
                    ).identity,
                    assets=json_hash(assets),
                    file_sha256=sha256(path),
                )
            )
    if source.index != len(rows) + len(source.rejections):
        raise ValueError("draw count")
    print(panel, shard, source.index, flush=True)
    return (
        rows,
        [dict(panel=panel, shard=shard, **r) for r in source.rejections],
        dict(
            panel=panel,
            shard=shard,
            draws=source.index,
            steps=source.generation_physics_steps,
        ),
    )


def main():
    DEST.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    known = history()
    for p in sorted(DEST.parent.rglob("*")):
        if DEST in p.parents or not p.name.endswith(
            (".csv", ".csv.gz", ".json", ".jsonl")
        ):
            continue
        with (gzip.open if p.suffix == ".gz" else open)(p, "rb") as f:
            for line in f:
                known.update(x.decode() for x in re.findall(rb"[0-9a-f]{64}", line))
    freeze(
        DEST / "protocol.json",
        dict(
            seed=SEED,
            sizes=SIZES,
            source=sha256(Path(__file__)),
            protocol=sha256(TABLES / "safety_protocol.json"),
            prior_count=len(known),
            prior_digest=json_hash(sorted(known)),
        ),
    )
    path = DEST / "streams.csv"
    if not path.exists():
        with ProcessPoolExecutor(7, mp_context=get_context("spawn")) as pool:
            parts = list(
                pool.map(
                    generate,
                    [(k, i) for k, n in SIZES.items() for i in range(n // 256)],
                )
            )
        pd.DataFrame([r for part in parts for r in part[0]]).to_csv(path, index=False)
        pd.DataFrame([r for part in parts for r in part[1]]).to_csv(
            DEST / "rejections.csv", index=False
        )
        pd.DataFrame([part[2] for part in parts]).to_csv(DEST / "cost.csv", index=False)
    t = pd.read_csv(path)
    assert t.groupby("panel").size().to_dict() == SIZES
    for key in ["root", "instance", "physical", "exogenous", "stream", "carl_stream"]:
        if not t[key].is_unique or set(t[key]) & known:
            raise ValueError(key)
    freeze(
        DEST / "seal.json",
        dict(
            protocol=sha256(DEST / "protocol.json"),
            streams=sha256(path),
            rows=len(t),
            overlap=0,
        ),
    )


if __name__ == "__main__":
    main()
