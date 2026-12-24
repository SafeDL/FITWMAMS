"""Audit all flagged-only conservative regressions without changing any endpoint."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD import braking
from ads.comparison.highD.braking import FIT, MODEL, OUT, REPORT
from ads.comparison.highD.student_stream import DEST
from ads.diffusion_planner.repair_cohorts import read, verify
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def geometry(item, env):
    states = np.asarray(env.physics_states)
    slots = np.flatnonzero(item.event.valid[1:]) + 1
    sizes = item.event.vehicle_dimensions
    poses = np.stack(
        [states[..., 0], states[..., 1], np.arctan2(states[..., 3], states[..., 2])], -1
    )
    gaps = oriented_box_gap(poses[:, :1], sizes[0], poses[:, slots], sizes[slots])
    nearest = gaps[-1].argmin()
    slot = slots[nearest]
    previous = poses[-2].copy()
    previous[:, :2] += states[-2, :, 2:4] * 0.04
    forecast = oriented_box_gap(previous[0], sizes[0], previous[slots], sizes[slots])
    return {
        "frame": len(states) - 1,
        "nearest_slot": slot,
        "nearest_dx_m": states[-1, slot, 0] - states[-1, 0, 0],
        "previous_gap_m": gaps[-2].min(),
        "previous_coast_gap_m": forecast.min(),
        "terminal_gap_m": gaps[-1, nearest],
        "min_gap_m": gaps.min(),
        "any_pair": any(x["collision_pairs"][0].any() for x in env.physics_diagnostics),
        "crash_flag": bool(env.physics_diagnostics[-1]["crashed"][0]),
    }


def initialize():
    torch.set_num_threads(1)
    weights = verify(read(FIT / "conservative_training.json")["candidate"])
    braking.models = {"conservative": load_policy(MODEL, weights, device="cuda")}
    braking.factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )


def replay(batch):
    return braking.execute(batch, audit=False, geometry=geometry)[0]


if __name__ == "__main__":
    query = "arm == 'conservative' and added_collision and contact == 'flag_only'"
    old = pd.read_csv(REPORT / "shard_outcomes.csv").query(query).set_index("instance")
    cases = pd.read_csv(OUT / "pool.csv").query("shard == 0").to_dict("records")
    batches = [cases[i : i + 8] for i in range(0, len(cases), 8)]
    with ProcessPoolExecutor(
        3, mp_context=get_context("spawn"), initializer=initialize
    ) as pool:
        results = pool.map(
            replay,
            [
                batch
                for batch in batches
                if any(r["instance"] in old.index for r in batch)
            ],
        )
        new = (
            pd.DataFrame(row for group in results for row in group)
            .set_index("instance")
            .loc[old.index]
        )
    if len(new) != 23 or not new.crash_flag.all():
        raise ValueError("Missing flagged collisions")
    pd.testing.assert_frame_equal(
        new[old.columns.intersection(new.columns)],
        old[old.columns.intersection(new.columns)],
        check_dtype=False,
        atol=1e-4,
        rtol=0.0,
    )
    new.to_csv(DEST / "flag_geometry.csv")
    print(
        new[
            ["previous_gap_m", "previous_coast_gap_m", "terminal_gap_m", "min_gap_m"]
        ].describe()
    )
