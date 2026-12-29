"""Position-wise energy scores of frozen conditional NPC samples on observed frames."""

import argparse

import numpy as np
import pandas as pd
import torch

from diffusion.comparison.case_evidence import (
    CURVED_DATASETS,
    ROOT,
    curved_case_inputs,
    reference_pairs,
)
from diffusion.comparison.multidraw import roundabout_statistics
from diffusion.exid_ind.evaluation import recording_effect
from normalizing_flow.shared.utils import select_device
from process_dataset.shared.risk_construction import INTERVAL_REPLICATES
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_INK,
    PAPER_ORANGE_DARK,
    manuscript_pyplot,
    style_axes,
)

DOMAINS = ("highD", *CURVED_DATASETS)
COMPARISON = ROOT / "dataset_comparison"


@torch.inference_mode()
def replay(dataset, device):
    if dataset == "highD":
        return pd.read_csv(ROOT / "highD/reference_multidraw_pairs.csv")
    table = reference_pairs(dataset)
    if dataset == "rounD":
        fresh = roundabout_statistics(device, workers=10).set_index("event_id").loc[table.event_id]
        for key in (
            "recording_id",
            "weight",
            "draws",
            "residual_single_draw",
            "min_ade_k_m",
            "pairwise_distance_m",
        ):
            np.testing.assert_allclose(fresh[key], table[key], rtol=1e-4, atol=2e-5)
        return fresh.reset_index()
    cases = list(table.itertuples())
    inputs = curved_case_inputs(dataset, cases, device)
    rows = []
    for i, (case, item) in enumerate(zip(cases, inputs, strict=True)):
        scene, truth, _, observed, pchip, _, samples = item
        first, last = scene.activity[1:].T
        t = np.arange(truth.shape[1])
        valid = observed[1:].astype(bool) & (t >= first[:, None]) & (t <= last[:, None])
        if valid.sum() != case.weight or len(samples) != case.draws:
            raise ValueError("Observed frame support changed")
        target = truth[1:, :, :2][valid]
        positions = np.asarray(samples)[:, 1:, :, :2][:, valid]
        ade = np.linalg.norm(positions - target, axis=-1).mean(1)
        baseline = np.linalg.norm(pchip[1:, :, :2][valid] - target, axis=-1).mean()
        a, b = np.triu_indices(len(ade), 1)
        spread = np.linalg.norm(positions[a] - positions[b], axis=-1).mean()
        np.testing.assert_allclose(
            [baseline, ade[0], ade.min(), spread],
            [case.pchip, case.residual_single_draw, case.min_ade_k_m, case.pairwise_distance_m],
            rtol=1e-4,
            atol=2e-5,
            err_msg=f"{dataset} row {i}",
        )
        rows.append((float(ade.mean()), float(spread)))
        if i % 250 == 0:
            print(dataset, i, len(table), flush=True)
    table[["residual_sample_mean", "pairwise_distance_m"]] = rows
    return table


def scores(table):
    """Fair score uses distinct pairs. Empirical score includes zero diagonal terms."""
    if not table.draws.gt(1).all() or not table.weight.gt(0).all():
        raise ValueError("Need at least two draws and positive observation weights")
    distance = table.pairwise_distance_m
    fair = table.residual_sample_mean - distance / 2
    empirical = fair + distance / (2 * table.draws)
    if not np.isfinite([fair, empirical]).all() or fair.min() < -1e-6 or distance.min() < 0:
        raise ValueError("Invalid distance or score")
    return table.assign(fair_score_m=fair, empirical_score_m=empirical)


def summarize(dataset):
    table = pd.read_csv(ROOT / dataset / "position_scores.csv").set_index("recording_id")
    row = dict(
        dataset=dataset,
        windows=len(table),
        recordings=table.index.nunique(),
        draws=table.draws.unique().item(),
        recording_bootstraps=INTERVAL_REPLICATES,
        weighting="window" if dataset == "highD" else "observed NPC frame",
    )
    for key in [
        "pchip",
        "residual_zero_latent",
        "residual_single_draw",
        "residual_sample_mean",
        "pairwise_distance_m",
        "fair_score_m",
        "empirical_score_m",
    ]:
        row[key] = np.average(table[key], weights=table.weight)
    for key, difference in [
        ("fair_vs_pchip", table.fair_score_m - table.pchip),
        ("empirical_vs_pchip", table.empirical_score_m - table.pchip),
        ("fair_vs_zero", table.fair_score_m - table.residual_zero_latent),
        ("spread", table.pairwise_distance_m),
    ]:
        effect = recording_effect(difference, table.weight)
        row[key + "_m"] = effect["difference_m"]
        row[key + "_lower_m"], row[key + "_upper_m"] = effect["interval_95_m"]
    return row


def plot(result):
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_WIDTH, 2.75))
    fig.subplots_adjust(left=0.093, right=0.985, bottom=0.26, top=0.84, wspace=0.49)
    x = np.arange(len(result))
    actual, spread, energy = axes
    for j, (col, label, color) in enumerate(
        [
            ("residual_zero_latent", "Zero latent", PAPER_ORANGE_DARK),
            ("residual_single_draw", "One draw", PAPER_BLUE_DARK),
        ]
    ):
        actual.bar(x + (j - 0.5) * 0.36, result[col] / result.pchip, width=0.33, color=color, label=label)
    bars = spread.bar(x, result.pairwise_distance_m * 100, color=PAPER_BLUE_DARK, width=0.62)
    spread.bar_label(bars, fmt="%.1f", padding=2, fontsize=9.5)
    spread.set(ylim=(0, 20), ylabel="Pairwise distance (cm)")
    for j, (col, label, color) in enumerate(
        [("fair_score_m", "Fair", PAPER_BLUE_DARK), ("empirical_score_m", "Finite set", PAPER_BLUE_LIGHT)]
    ):
        energy.bar(x + (j - 0.5) * 0.36, result[col] / result.pchip, width=0.33, color=color, label=label)
    for axis, label, ymax in [(actual, "ADE / PCHIP", 1.48), (energy, "Score / PCHIP", 1.16)]:
        axis.set(ylim=(0, ymax), ylabel=label)
        axis.axhline(1, color=PAPER_INK, lw=0.9, ls="--")
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            fontsize=9.5,
            ncols=2,
            columnspacing=1.0,
            handlelength=1.0,
        )
    for axis, title in zip(
        axes, ["Factual accuracy", "Sample spread", "Energy score"], strict=True
    ):
        axis.set_xticks(x, result.dataset, fontsize=9.5)
        axis.set_title(title, fontsize=10.5, pad=7)
        style_axes(axis, grid=False)
    path, _ = save_audited_panels(fig, list(axes), COMPARISON / "position_scores.png")
    print(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DOMAINS)
    args = parser.parse_args()
    if args.dataset:
        rows = scores(replay(args.dataset, select_device()))
        rows.to_csv(ROOT / args.dataset / "position_scores.csv", index=False)
    else:
        result = pd.DataFrame([summarize(d) for d in DOMAINS])
        result.to_csv(COMPARISON / "position_scores.csv", index=False)
        plot(result)
        print(result[["dataset", "fair_vs_pchip_m", "fair_vs_pchip_lower_m", "fair_vs_pchip_upper_m"]])
