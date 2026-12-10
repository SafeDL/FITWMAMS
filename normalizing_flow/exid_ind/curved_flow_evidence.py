"""Evaluate frozen Lanelet2 Flow draws before background-world admission."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from scipy.stats import ks_2samp, wasserstein_distance

from diffusion.exid_ind.reference import decode_reference
from hierarchical_world_model.exid_ind.curved_qualification import reference_envelope
from normalizing_flow.exid_ind.curved_conditions import (
    K_DIM,
    Observations,
    legal,
    project_initial,
)
from normalizing_flow.exid_ind.curved_flow import KINDS, ScenarioSampler, verify
from normalizing_flow.shared.utils import select_device
from process_dataset.exid_ind.curved_slots import SLOTS
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import world_component, world_directory

DATASETS = ("exiD", "inD")
PROPOSALS = 2048
ANCHORS_PER_STRATUM = 4
KNOT_DRAWS = 32
FEATURES = (
    "background_slots",
    "ego_speed_mps",
    "ego_progress_m",
    "represented_risk",
)


def observed_features(folder, rows):
    """Read the projected starts and knots from the actual fitting population."""
    blocks = []
    for recording, group in rows.groupby("recording_id"):
        with np.load(folder / f"{recording:02d}.npz") as prepared:
            index = group.record_index.to_numpy()
            valid = prepared["valid"][index]
            index = index[valid]
            identity = ["topology", "recording_id", "ego_id", "frame", "slot_index"]
            blocks.append(
                group.loc[valid, identity].assign(
                    background_slots=prepared["active"][index].sum(axis=1) - 1,
                    ego_speed_mps=prepared["projected"][index, 0, 3],
                    ego_progress_m=prepared["k"][index, 0, :3].sum(axis=1),
                    represented_risk=group.loc[valid, "slot_risk"].to_numpy(),
                )
            )
    return pd.concat(blocks, ignore_index=True)


def proposals(observations, model, kind, counts):
    rng = np.random.default_rng(SEED)
    counts = counts.reindex(range(len(observations.strata)), fill_value=0)
    allocation = rng.multinomial(PROPOSALS, counts / counts.sum())
    rows = []
    for topology, total in enumerate(allocation):
        for start in range(0, total, 64):
            with torch.inference_mode():
                draws = model.draw(topology, min(64, total - start), rng)
            for i, (raw, projected) in enumerate(draws, start):
                row = {
                    "topology": topology,
                    "proposal": i,
                    "raw_legal": legal(raw),
                    "projected_legal": projected is not None,
                }
                if projected is not None:
                    row.update(
                        background_slots=len(projected.route_keys) - 1,
                        ego_speed_mps=projected.c0[0, 3],
                        ego_progress_m=projected.k[0, :3].sum(),
                        represented_risk=reference_envelope(
                            projected, decode_reference(projected)
                        ),
                    )
                rows.append(row)
        print(
            f"{observations.dataset} {kind} stratum {topology}: {total} draws",
            flush=True,
        )
    return pd.DataFrame(rows)


def fixed_c0_samples(observations, model, observed):
    anchors = pd.concat(
        [
            group.sample(
                n=min(ANCHORS_PER_STRATUM, len(group)),
                random_state=SEED + int(topology),
            )
            for topology, group in observed.groupby("topology")
        ]
    ).sort_values(["recording_id", "slot_index"])
    rows = []
    for row in anchors.itertuples(index=False):
        raw, *_ = observations.scene(row.recording_id, row.slot_index)
        scene = project_initial(raw, speed_limit=model.data["speed_limit"])
        if scene is None:
            raise ValueError(
                "An anchor selected from projected fit support is not projectable"
            )
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED, int(row.recording_id), int(row.slot_index)])
        )
        noise = rng.standard_normal((KNOT_DRAWS, SLOTS * K_DIM), dtype=np.float32)
        with torch.inference_mode():
            draws = model.sample_knots([scene] * KNOT_DRAWS, noise)
        if not all(
            np.array_equal(draw.c0, scene.c0)
            and np.array_equal(draw.activity, scene.activity)
            and draw.route_keys == scene.route_keys
            and np.array_equal(draw.size, scene.size)
            for draw in draws
        ):
            raise ValueError(
                "Conditional K sampling changed the fixed initial condition"
            )
        trajectories = np.stack([draw.soft().ravel() for draw in draws])
        spread = pdist(trajectories) / np.sqrt(trajectories.shape[1] / 2)
        rows.append(
            {
                "topology": row.topology,
                "recording_id": row.recording_id,
                "ego_id": row.ego_id,
                "frame": row.frame,
                "conditional_k": True,
                "arm": "three_stage",
                "draws": KNOT_DRAWS,
                "mean_pairwise_rms_m": spread.mean(),
                "minimum_pairwise_rms_m": spread.min(),
                "distinct_trajectories": len(np.unique(trajectories, axis=0)),
            }
        )
    return pd.DataFrame(rows)


def compare(observed, generated):
    levels = np.linspace(0, 1, 101)
    curves, distances = [], []
    for feature in FEATURES:
        for arm, sample in (("observed", observed), ("three_stage", generated)):
            curves.extend(
                {
                    "feature": feature,
                    "arm": arm,
                    "probability": p,
                    "value": value,
                    "windows": len(sample),
                }
                for p, value in zip(
                    levels, sample[feature].quantile(levels), strict=True
                )
            )
        for topology in ["all", *sorted(observed.topology.unique())]:
            a = (
                observed[feature]
                if topology == "all"
                else observed.loc[observed.topology.eq(topology), feature]
            )
            b = (
                generated[feature]
                if topology == "all"
                else generated.loc[generated.topology.eq(topology), feature]
            )
            if a.empty or b.empty:
                continue
            distances.append(
                {
                    "topology": topology,
                    "feature": feature,
                    "observed_windows": len(a),
                    "generated_windows": len(b),
                    "ks": ks_2samp(a, b).statistic,
                    "wasserstein": wasserstein_distance(a, b),
                }
            )
    return curves, distances


def evaluate(dataset, device):
    observations = Observations(dataset, world_directory(dataset, ""))
    output = world_component(observations.run, "normalizing_flow")
    inputs = output / "observations"
    receipts = verify(observations, KINDS)
    rows = pd.read_csv(inputs / "rows.csv")
    metadata = {}
    draws, curves, distances = [], [], []
    for kind, receipt in zip(KINDS, receipts, strict=True):
        pool = (
            rows.loc[rows.tail_eligible]
            if kind == "tail"
            else rows.loc[rows.split.ne("test")]
        )
        observed = observed_features(inputs, pool)
        if len(pool) != receipt["windows"] or len(observed) != receipt["valid_k_rows"]:
            raise ValueError(
                "Flow diagnostic source differs from frozen fitting populations"
            )
        model = ScenarioSampler(dataset, observations.run, kind, device)
        sample = proposals(observations, model, kind, pool.topology.value_counts())
        valid = sample.loc[sample.projected_legal]
        if (
            len(sample) != PROPOSALS
            or valid.empty
            or not np.isfinite(valid[list(FEATURES)]).all().all()
        ):
            raise ValueError("Incomplete Flow proposal results")
        c, d = compare(observed, valid)
        draws.append(sample.assign(population=kind))
        curves.extend(dict(population=kind, **row) for row in c)
        distances.extend(dict(population=kind, **row) for row in d)
        fixed = fixed_c0_samples(observations, model, observed)
        fixed.to_csv(output / f"{kind}_fixed_c0_diversity.csv", index=False)
        metadata[kind] = {
            "checkpoint_sha256": receipt["sha256"],
            "source_windows": len(pool),
            "source_legal_windows": len(observed),
            "legal_draws": len(valid),
            "fixed_c0_anchors": len(fixed),
        }
    for name, table in (
        ("proposal_draws", pd.concat(draws, ignore_index=True)),
        ("proposal_quantiles", pd.DataFrame(curves)),
        ("proposal_distances", pd.DataFrame(distances)),
    ):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "proposal_protocol.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "seed": SEED,
                "proposals_per_population": PROPOSALS,
                "device": str(device),
                "source_manifest_sha256": sha256(inputs / "rows.csv"),
                "populations": metadata,
                "allocation": "multinomial using the fitting population's map-stratum shares",
                "conditioning": "population and map stratum",
                "comparison": "projected legal C0 and soft-plan K, before Diffusion or physics screening",
                "risk": "represented source risk on observed slots and PCHIP soft-plan risk on drawn slots",
                "fixed_c0": {
                    "anchors_per_stratum": ANCHORS_PER_STRATUM,
                    "draws_per_anchor": KNOT_DRAWS,
                    "spread": "pairwise RMS of the Frenet soft plans with the same projected C0, routes, activity and size",
                },
            },
            indent=2,
        )
        + "\n"
    )
    return output / "proposal_distances.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(evaluate(args.dataset, select_device(args.device)))
