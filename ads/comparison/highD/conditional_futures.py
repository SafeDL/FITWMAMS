"""Reconstruct the fixed-start highD references used to score conditional draws."""

import numpy as np
import pandas as pd
import torch

from ads.common.instances import array_hash
from ads.comparison.highD.discovery import source
from ads.comparison.protocol import seed
from ads.comparison.quota_knots import DRAWS, read_draws
from ads.comparison.quota_scale import OUTPUT
from diffusion.highD.data import states_from_smooth_positions
from hierarchical_world_model.src.execution import trajectory_event_risk
from hierarchical_world_model.src.randomness import WorldExogenousState
from normalizing_flow.highD.constraints import KNOT_INDICES
from process_dataset.highD.natural_segments import SLOT_NAMES
from process_dataset.shared.interaction_retention import straight_intrusion
from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.risk_bands import BANDS
from process_dataset.shared.safety_envelope_risk import (
    smoothmax_axis,
    trajectory_safety_envelope_risk_trace,
)

TRACKS = OUTPUT / "highD_conditional_futures.csv"
DT = 0.04


def replay(generator, rows):
    """Restore one entire 32-draw batch, including the rejected references."""
    (proposal,) = rows.proposal.unique()
    key, _ = generator.prior_identity(int(proposal))
    root = WorldExogenousState.sample(1, seed=key)
    rng = np.random.default_rng(seed("conditional_knots", "highD", int(proposal)))
    inputs = root.concatenate([root] * DRAWS).as_dict()
    inputs["k_base_latent"] = rng.standard_normal(inputs["k_base_latent"].shape, dtype=np.float32)
    batch = generator.sampler.compose_exogenous(root.replace_arrays(inputs))
    fixed = {
        "initial_states": batch.initial_states,
        "valid": batch.initial_valid,
        "vehicle_dimensions": batch.vehicle_dimensions,
    }
    for values in (*fixed.values(), batch.scenario.c0, batch.scenario.slot_mask):
        np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
    digest = array_hash({k: v[0] for k, v in fixed.items()}, {})
    noise = array_hash({"diffusion_noise": root.diffusion_noise}, {})
    np.testing.assert_array_equal(rows.root_sha256, digest)
    np.testing.assert_array_equal(rows.decoder, noise)
    np.testing.assert_array_equal(rows.admitted, [r["qualified"] for r in batch.qualification])
    np.testing.assert_array_equal(
        rows.reason.fillna(""), ["|".join(r["reasons"]) for r in batch.qualification]
    )
    return batch


def select_case(draws, generator):
    """Minimize the road span among five-vehicle starts with ≥3 samples in each band."""
    candidates = []
    for origin, rows in draws.groupby("origin"):
        if min((rows.evt == band).sum() for band in BANDS[:3]) < 3:
            continue
        batch = replay(generator, rows)
        valid = batch.initial_valid[0]
        if valid.sum() == 5:
            span = np.ptp(batch.initial_states[0, valid, 0])
            candidates.append((span, origin, batch))
    _, origin, batch = min(candidates, key=lambda item: item[:2])
    return draws.loc[draws.origin == origin].set_index("draw", verify_integrity=True), batch


def median_draws(rows):
    """Use an observed draw at the lower median of each band, breaking ties by draw."""
    for band in BANDS[:3]:
        group = rows.loc[rows.evt == band].sort_index().sort_values("risk", kind="stable")
        yield group.index[(len(group) - 1) // 2]


def probe_states(batch, rows):
    """Same straight, constant-speed ego probe and unmodified soft plans as quota_knots."""
    states = np.repeat(batch.initial_states[:, None], batch.soft_plan.shape[1] + 1, axis=1)
    states[:, 1:, 1:] = states_from_smooth_positions(batch.initial_states[:, 1:], batch.soft_plan)
    states[:, :, 0, 0] += batch.initial_states[:, None, 0, 2] * (np.arange(states.shape[1]) * DT)
    states[:, :, 0, 3:] = 0
    scores = trajectory_event_risk(
        states, batch.initial_valid, vehicle_dimensions=batch.vehicle_dimensions
    )
    np.testing.assert_array_equal(scores, rows.risk.to_numpy(np.float32))
    return states


def tracks(rows, batch):
    states = probe_states(batch, rows)
    slots = np.flatnonzero(batch.initial_valid[0])
    sizes = batch.vehicle_dimensions[0, slots]
    times = np.arange(states.shape[1]) * DT
    selected = list(median_draws(rows))
    knots = batch.scenario.trajectory_constraint[selected][:, slots[1:] - 1]
    assert len(np.unique(knots, axis=0)) == 3
    tables = []
    for draw, constraints in zip(selected, knots, strict=True):
        x = states[draw][:, slots]
        pose = np.insert(x[..., :4], 2, 0, axis=-1)
        pairs = [
            straight_intrusion(pose[:, 0], pose[:, j], sizes[0], sizes[j])
            for j in range(1, len(slots))
        ]
        instant = smoothmax_axis(np.stack(pairs), OPTIONS.pair_smooth_beta, axis=0)
        score = trajectory_safety_envelope_risk_trace(instant, options=OPTIONS, dt_seconds=DT)
        row = rows.loc[draw]
        np.testing.assert_allclose(score[-1], row.risk, rtol=0, atol=1e-6)
        for j, slot in enumerate(slots):
            targets = np.full((len(times), 2), np.nan)
            if slot:
                targets[list(KNOT_INDICES)] = constraints[j - 1].reshape(-1, 2)
            tables.append(
                pd.DataFrame(
                    {
                        "origin": row.origin,
                        "draw": draw,
                        "evt": row.evt,
                        "time_s": times,
                        "slot": slot,
                        "vehicle": ("ego", *SLOT_NAMES)[slot],
                        "length_m": sizes[j, 0],
                        "width_m": sizes[j, 1],
                        "x_m": x[:, j, 0],
                        "y_m": x[:, j, 1],
                        "vx_mps": x[:, j, 2],
                        "vy_mps": x[:, j, 3],
                        "knot_dx_m": targets[:, 0],
                        "knot_dy_m": targets[:, 1],
                        "running_score": score if slot == 0 else np.full_like(score, np.nan),
                    }
                )
            )
    return pd.concat(tables, ignore_index=True)


def main():
    torch.set_num_threads(1)
    draws = read_draws("highD").sort_values(["origin", "draw"])
    generator, _, _ = source(seed("projected_starts", "highD"), "tail")
    rows, batch = select_case(draws, generator)
    data = tracks(rows, batch)
    data.to_csv(TRACKS, index=False)
    print(TRACKS, data.origin.unique(), data.draw.unique())


if __name__ == "__main__":
    main()
