"""Render the separate Flow baseline comparisons in highD and rounD."""

import json

import numpy as np
import pandas as pd

from normalizing_flow.highD.evaluation import render_saved_figures
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_ORANGE_DARK,
    manuscript_pyplot,
    style_axes,
)

ROOT = PROJECT_ROOT / "results/normalizing_flow"
POPULATIONS = ("tail", "natural")
POPULATION_LABELS = ("Long tail", "Natural")


def roundabout_baselines(directory, plt):
    methods = ("single_stage", "three_stage")
    contract = json.loads((directory / "flow_comparison.json").read_text())
    marginals, joint = {}, {}
    for kind in POPULATIONS:
        marginals[kind] = pd.read_csv(directory / f"{kind}_marginals.csv").groupby("arm").ks.mean()
        joint[kind] = (
            pd.read_csv(directory / f"{kind}_tail_coverage.csv")
            .query("topology == 'all'")
            .set_index("arm")
        )
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.40))
    fig.subplots_adjust(left=0.099, right=0.985, bottom=0.10, top=0.85, wspace=0.35, hspace=0.45)
    x = np.arange(len(POPULATIONS))
    for i, (arm, label, color) in enumerate(
        zip(
            methods,
            ("Single-stage Flow", "Ours"),
            (PAPER_ORANGE_DARK, PAPER_BLUE_DARK),
            strict=True,
        )
    ):
        values = (
            [marginals[kind][arm] for kind in POPULATIONS],
            [joint[kind].at[arm, "joint_sliced_wasserstein"] for kind in POPULATIONS],
            [100 * contract["distributions"][kind][arm]["raw_legal"] for kind in POPULATIONS],
            [100 * contract["distributions"][kind][arm]["projected_legal"] for kind in POPULATIONS],
        )
        for ax, data in zip(axes.flat, values, strict=True):
            ax.bar(x + (i - 0.5) * 0.34, data, width=0.32, color=color, label=label)
    for ax, label in zip(
        axes.flat,
        (
            "Mean marginal KS",
            "Joint sliced Wasserstein",
            "Legal before projection (%)",
            "Legal after projection (%)",
        ),
        strict=True,
    ):
        ax.set(xticks=x, xticklabels=POPULATION_LABELS, ylabel=label, ylim=(0, None))
        style_axes(ax, axis="y")
    for ax in axes[1]:
        ax.set_ylim(0, 100)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
    )
    return fig, list(axes.flat), "source_distribution.png"


def render_roundabout():
    plt = manuscript_pyplot()
    directory = ROOT / "rounD"
    fig, axes, name = roundabout_baselines(directory, plt)
    path, _ = save_audited_panels(fig, axes, directory / name)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    render_saved_figures()
    render_roundabout()
