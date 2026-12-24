"""Blocked, prospective highD development comparison of three outcome-blind selectors."""

import argparse

import numpy as np
import pandas as pd
import torch

from ads.common.batch_evaluation import evaluate_paths
from ads.common.instances import GeneratedInstance, array_hash
from ads.common.setup import REPO_ROOT
from ads.comparison.highD.challenge_pool import (
    BLOCK,
    CACHE,
    OUT,
    PER_SHARD,
    ROOT,
    RUN,
    SHARDS,
)
from ads.diffusion_planner.repair_cohorts import cohort_settings
from ads.failure_search.control_margin import ACTIONS, margin, travel, winner
from diffusion.highD.data import states_from_smooth_positions
from hierarchical_world_model.src.scene_geometry import paired_rectangle_separation
from process_dataset.comparison.refit_evt import challenge_levels

HORIZON = 75
MODELS = {
    "carl": "ads/carl/artifacts/official.pth",
    "diffusion_planner": "ads/diffusion_planner/artifacts/model.pth",
}
ARMS = ("uniform", "risk_only", "reserve")


def reserve(event, *, full_window=False):
    """Check a bank of straight-line counterproposals against fixed soft plans, before the ADS runs."""
    initial = event.initial_states
    speed = max(0.0, initial[0, 2])
    steps = len(event.soft_reference) if full_window else HORIZON
    x = initial[0, 0] + travel(speed, steps, pulse=full_window)
    ego = torch.from_numpy(np.stack([x, np.full_like(x, initial[0, 1])], -1))
    states = states_from_smooth_positions(initial[1:], event.soft_reference)[:steps]
    npc = torch.as_tensor(states[:, event.valid[1:]])
    size = torch.as_tensor(event.vehicle_dimensions)
    gap = paired_rectangle_separation(
        ego[:, :, None, :],
        ego[:, :, None, 0] * 0,
        size[0],
        npc[:, :, :2],
        torch.atan2(npc[:, :, 3], npc[:, :, 2]),
        size[1:][event.valid[1:]],
    )
    hits = (gap <= 0).any(-1).numpy()
    return margin(hits, np.ones_like(hits))[:3]


def select(pool, cutoff, *, replicate=False):
    """Maximise the blocked fraction while retaining at least one longitudinal escape."""
    if not (pool.groupby("block").size() == BLOCK * (2 if replicate else 1)).all():
        raise ValueError("Incomplete block")
    rows = []
    for block, group in pool.groupby("block"):
        maximum = group.loc[group.risk.idxmax()]
        if replicate:
            index, fallback = winner(group.assign(risk_cutoff=cutoff, free=len(ACTIONS) - group.blocked))
            candidate = group.loc[index]
        else:
            supported = group[
                (group.risk > cutoff) & (group.blocked < len(ACTIONS)) & np.isfinite(group.coast_hit_s)
            ]
            fallback = supported.empty
            candidate = (
                maximum
                if fallback
                else supported.sort_values(
                    ["blocked", "coast_hit_s", "risk", "draw"],
                    ascending=[False, True, False, True],
                ).iloc[0]
            )
        for arm, row in zip(ARMS, [group.iloc[0], maximum, candidate], strict=True):
            rows.append(
                dict(
                    block=block,
                    arm=arm,
                    instance=row.instance,
                    fallback=arm == "reserve" and fallback,
                )
            )
    return pd.DataFrame(rows)


def prepare(directory, replicate):
    torch.set_num_threads(1)
    pool = pd.read_csv(directory / "pool.csv")
    if len(pool) != PER_SHARD * SHARDS * (2 if replicate else 1) or not all(
        pool[k].is_unique for k in ("instance", "root", "exogenous")
    ):
        raise ValueError("Invalid development roster")
    if replicate:
        pilot = pd.read_csv(OUT / "pool.csv")
        for field in ["root", "instance", "exogenous"]:
            if set(pilot[field]) & set(pool[field]):
                raise ValueError("Development pools overlap")
    paths = [ROOT / "carl/repair/independent/paired.csv"] + [
        ROOT / f"diffusion_planner/repair/independent/{d}_generated.csv" for d in ("natural", "tail")
    ]
    for path in paths:
        baseline = pd.read_csv(path, usecols=["instance_id", "root", "exogenous_sha256"])
        for new, old in [
            ("instance", "instance_id"),
            ("root", "root"),
            ("exogenous", "exogenous_sha256"),
        ]:
            if set(pool[new]) & set(baseline[old]):
                raise ValueError("Overlap with independent evaluation")
    features = []
    for r in pool.itertuples():
        item = GeneratedInstance.load(CACHE / (r.instance + ".npz"))
        if (
            item.instance_hash != r.instance
            or item.root_sample_id != r.root
            or item.purpose != "development"
            or array_hash(item.event.exogenous_state.as_dict(), {}) != r.exogenous
        ):
            raise ValueError("Input identity changed")
        features.append(reserve(item.event, full_window=replicate))
    pool[["blocked", "coast_hit_s", "lost_margin"]] = features
    if not replicate:
        pool = pool.drop(columns="lost_margin")
    cutoff = challenge_levels("highD")[-1]
    panel = select(pool, cutoff, replicate=replicate).merge(
        pool, on=["block", "instance"], validate="many_to_one"
    )
    panel["risk_cutoff"] = cutoff
    path = directory / "selection.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), panel)
    else:
        panel.to_csv(path, index=False)
    print(panel.groupby("arm").agg({"risk": "mean", "blocked": "mean", "fallback": "sum"}))


def run(algorithm, directory):
    settings = cohort_settings(RUN)
    panel = pd.read_csv(directory / "selection.csv")
    ids = panel.instance.unique()
    entries = evaluate_paths(
        [CACHE / (uid + ".npz") for uid in ids],
        REPO_ROOT / MODELS[algorithm],
        CACHE / algorithm,
        settings,
        algorithm=algorithm,
        workers=7,
        save_trace=True,
    )
    rows = []
    for uid, entry in zip(ids, entries, strict=True):
        record = entry["record"]
        if (
            record["instance_hash"] != uid
            or not record["environment_valid"]
            or not record["numerical_valid"]
            or record["initial_safety_failure"]
            or (not record["safety_failure"] and record["physics_steps"] != 149)
        ):
            raise ValueError("Incomplete or invalid development execution")
        rows.append(
            dict(
                instance=uid,
                policy=entry["policy_sha256"],
                trace=entry["trajectory_sha256"],
                violation=bool(record["collision"] or record["offroad"]),
                **{
                    k: record[k]
                    for k in (
                        "policy_stream_id",
                        "collision",
                        "offroad",
                        "npc_collision",
                        "physics_steps",
                        "progress_m",
                        "event_risk",
                        "interaction_type",
                        "elapsed_s",
                        "stalled",
                    )
                },
            )
        )
    pd.DataFrame(rows).to_csv(directory / f"{algorithm}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["prepare", *MODELS])
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    directory = OUT / "replication" if args.replicate else OUT
    if args.job == "prepare":
        prepare(directory, args.replicate)
    else:
        run(args.job, directory)
