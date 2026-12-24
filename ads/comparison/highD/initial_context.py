"""Decompose the frozen 5,000-root contrasts by planned lane crossing and initial closing."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from ads.common.instances import array_hash
from ads.comparison.highD import reference_risk as source

OUT = source.OUTPUT
STRATA = ["crossing", "closing_band"]


def describe(item):
    event = item.event
    valid = event.valid[1:]
    states = event.initial_states
    size = event.vehicle_dimensions
    dx = states[1:, 0] - states[0, 0]
    dy = states[1:, 1] - states[0, 1]
    corridor = (abs(dy) < (size[0, 1] + size[1:, 1]) / 2 + 0.5) & valid
    gap = abs(dx) - (size[0, 0] + size[1:, 0]) / 2
    rate = (states[0, 2] - states[1:, 2]) * np.sign(dx)
    slot = np.argmin(np.where(corridor, gap, np.inf))
    closing = rate[slot] if corridor.any() else np.nan
    band = (
        "absent"
        if not corridor.any()
        else "opening"
        if closing <= 0
        else "0-5"
        if closing <= 5
        else "over5"
    )
    lanes = np.rint(event.soft_reference[:, :, 1] / 4)
    initial = np.rint(states[1:, 1] / 4)
    change = (lanes != initial[None, :]) & valid[None, :]
    return {
        "instance_id": item.instance_hash,
        "root": item.root_sample_id,
        "exogenous_sha256": array_hash(event.exogenous_state.as_dict(), {}),
        "crossing": bool(change.any()),
        "closing_band": band,
        "closing_mps": closing,
        "initial_gap": gap[slot] if corridor.any() else None,
        "draw_index": item.source_metadata["prior_draw_index"],
    }


def reconstruct(job):
    torch.set_num_threads(1)
    planner, panel = job
    base = source.ROOT / planner / "repair"
    if planner == "carl":
        prior = pd.read_csv(base / "independent/paired.csv").query("panel==@panel")
    else:
        prior = pd.read_csv(base / "independent" / f"{panel}.csv")
    original, width = source.original_stream(planner, panel, base)
    rows = []
    for start in range(0, 5000, width):
        batch = original.sample(min(width, 5000 - start))
        rows.extend(map(describe, batch))
        if start % 1024 == 0:
            print(planner, panel, len(rows), flush=True)
    matched = pd.DataFrame(rows).merge(
        prior, on=["instance_id", "root", "exogenous_sha256"], validate="1:1"
    )
    probe = pd.read_csv(OUT / "reference_probe.csv").query(
        "ads==@planner and panel==@panel"
    )
    matched = matched.merge(
        probe[["instance_id", "draw_index", "risk"]],
        on=["instance_id", "draw_index"],
        validate="1:1",
    )
    assert len(matched) == len(prior) == 5000
    intake = pd.read_csv(OUT / "probe_intake.csv").query(
        "ads==@planner and panel==@panel"
    )
    assert original.index == intake.attempted.item()
    result = matched[
        [
            "instance_id",
            "root",
            "draw_index",
            *STRATA,
            "closing_mps",
            "initial_gap",
            "risk",
            "official_collision_or_offroad",
        ]
    ]
    return result.assign(ads=planner, panel=panel), pd.DataFrame(
        original.rejections
    ).assign(ads=planner, panel=panel)


def summarize(frame):
    parts = []
    for planner, part in frame.groupby("ads"):
        groups = []
        for panel, df in part.groupby("panel"):
            name = panel.split("_")[0]
            s = df.groupby(STRATA).official_collision_or_offroad.agg(
                ["size", "sum", "mean"]
            )
            s["share"] = s["size"] / len(df)
            groups.append(s.add_prefix(name + "_"))
        both = pd.concat(groups, axis=1)
        common = both.tail_size.gt(0) & both.natural_size.gt(0)
        weights = (both.tail_size + both.natural_size).where(common, 0)
        both["weight"] = weights / weights.sum()
        both["contribution_pp"] = (
            100 * both.weight * (both.tail_mean - both.natural_mean)
        )
        print(planner, both.contribution_pp.sum(), flush=True)
        parts.append(both.reset_index().assign(ads=planner))
    return pd.concat(parts, ignore_index=True)


def main():
    jobs = [
        (p, k + "_generated")
        for p in ("carl", "diffusion_planner")
        for k in ("tail", "natural")
    ]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(reconstruct, jobs))
    frame, rejects = (
        pd.concat([part[k] for part in results], ignore_index=True) for k in (0, 1)
    )
    frame.to_csv(OUT / "initial_context.csv.gz", index=False)
    summarize(frame).to_csv(OUT / "initial_standardization.csv", index=False)
    rejects.to_csv(OUT / "context_rejections.csv.gz", index=False)


if __name__ == "__main__":
    main()
