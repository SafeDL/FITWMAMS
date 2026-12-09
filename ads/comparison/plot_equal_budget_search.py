"""Render the matched-cost search evidence across the four road domains."""

import json

import numpy as np
import pandas as pd

from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

DIRECTORY = PROJECT_ROOT / "results/ads/dataset_comparison"
ADS = {
    ("highD", "carl"): "highD\nCaRL",
    ("highD", "diffusion_planner"): "highD\nDiffusion",
    ("exiD", "carl"): "exiD\nCaRL",
    ("rounD", "flow_planner"): "rounD\nFlow",
    ("inD", "vector_planner"): "inD\nVectorPlanner",
}
METRICS = {
    "collision_cases": "Verified collision cases",
    "scene_roots": "Distinct scene roots",
    "maximum_root_share": "Largest root share (%)",
    "cover_1m": "Trajectory cover at 1 m",
}


def matched_means(table):
    if set(table[["dataset", "ads"]].itertuples(index=False, name=None)) != set(ADS):
        raise ValueError("Matched-cost evidence must include all five ADS settings")
    group = ["dataset", "ads", "repetition"]
    if table.duplicated([*group, "arm"]).any() or set(table.arm) != {
        "uniform",
        "adaptive",
    }:
        raise ValueError("Expected two distinct search arms per repetition")
    pairs = table.groupby(group)
    same_scope = pairs[["matched_budget", "budget_unit", "coverage_scope"]].nunique()
    repetitions = pairs.size()
    if (
        not repetitions.eq(2).all()
        or not repetitions.groupby(level=[0, 1]).size().eq(3).all()
        or not same_scope.eq(1).all().all()
    ):
        raise ValueError(
            "The search table must have three complete budget-matched repetitions per setting"
        )
    if (
        not np.isfinite(table[list(METRICS)]).all().all()
        or not table.coverage_scope.eq(
            np.where(table.dataset.eq("highD"), "collision", "all")
        ).all()
    ):
        raise ValueError("Unexpected endpoint values or trajectory-cover scope")
    return table.groupby(["dataset", "ads", "arm"])[list(METRICS)].mean()


def render():
    values = matched_means(pd.read_csv(DIRECTORY / "four_domain_equal_budget.csv"))
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.25), sharex=True)
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.11, top=0.86, hspace=0.30, wspace=0.30
    )
    x = np.arange(len(ADS))
    for ax, (metric, ylabel) in zip(axes.flat, METRICS.items(), strict=True):
        for arm, color, shift, label in (
            ("uniform", REAL_COLOR, -0.18, "Uniform"),
            ("adaptive", GENERATED_COLOR, 0.18, "Adaptive"),
        ):
            data = np.asarray([values.at[(*key, arm), metric] for key in ADS])
            if metric == "maximum_root_share":
                data *= 100
            ax.bar(x + shift, data, width=0.34, color=color, label=label)
        ax.set(ylabel=ylabel, ylim=(0, 105 if metric == "maximum_root_share" else None))
        style_axes(ax, grid=True, axis="y")
    for ax in axes[-1]:
        ax.set_xticks(x, ADS.values(), fontsize=7.5)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
        ncols=2,
    )
    path, qa = save_audited_panels(
        fig, list(axes.flat), DIRECTORY / "four_topology_equal_budget_search.png"
    )
    (DIRECTORY / "equal_budget_figure_qa.json").write_text(
        json.dumps(qa, indent=2) + "\n"
    )
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
