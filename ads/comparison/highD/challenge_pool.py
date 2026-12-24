"""Outcome-blind highD development pools. Each block is a fixed ADS-call competition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import torch

from ads.common.instances import GeneratedSource, array_hash
from ads.common.randomness import named_stream
from ads.common.setup import load_world
from ads.comparison.highD.reference_risk import ROOT, probe_risk
from ads.diffusion_planner.repair_cohorts import cohort_settings

OUT = ROOT / "challenge"
CACHE = Path("/tmp/fitwmams_highd_challenge")
RUN = "highD_braking_reserve_development"
SHARDS = 4
PER_SHARD = 1024
BLOCK = 16


def generate(job):
    shard, replicate = job
    run = "highD_interaction_margin_replication" if replicate else RUN
    count = PER_SHARD * (2 if replicate else 1)
    block_size = BLOCK * (2 if replicate else 1)
    torch.set_num_threads(1)
    settings = cohort_settings(run)
    sampler, _, _, assets = load_world(settings)
    stream = named_stream(run, shard)
    source = GeneratedSource(
        sampler, assets, master_seed=settings["master_seed"], purpose="development", stream=stream
    )
    rows = []
    width = settings["runtime"]["generation_batch_size"]
    for start in range(0, count, width):
        batch = source.sample(min(width, count - start))
        for item, risk in zip(batch, probe_risk(batch), strict=True):
            uid = item.instance_hash
            item.save(CACHE / f"{uid}.npz")
            rows.append(
                dict(
                    shard=shard,
                    block=(shard * count + len(rows)) // block_size,
                    stream=stream,
                    draw=item.source_metadata["prior_draw_index"],
                    instance=uid,
                    root=item.root_sample_id,
                    risk=risk,
                    exogenous=array_hash(item.event.exogenous_state.as_dict(), {}),
                )
            )
        if len(rows) % 128 == 0:
            print(shard, len(rows), source.index, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", action="store_true")
    replicate = parser.parse_args().replicate
    destination = OUT / "replication" if replicate else OUT
    CACHE.mkdir(exist_ok=True)
    destination.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=SHARDS, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(generate, [(i, replicate) for i in range(SHARDS)]))
    data = pd.DataFrame([row for part in parts for row in part])
    if len(data) != SHARDS * PER_SHARD * (2 if replicate else 1):
        raise ValueError("Incomplete development pool")
    if not all(data[k].is_unique for k in ("instance", "root", "exogenous")):
        raise ValueError("Repeated instance, scenario root or exogenous stream")
    path = destination / "pool.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), data, check_dtype=False)
    else:
        data.to_csv(path, index=False)
