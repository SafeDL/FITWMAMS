"""Render training and source-distribution evidence for the curved-domain Flow models."""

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

ROOT = PROJECT_ROOT / "results/normalizing_flow"
POPULATIONS = ("tail", "natural")
POPULATION_LABELS = ("Long tail", "Natural")
FEATURE_LABELS = {
    "ego_speed_mps": "Initial ego speed (m/s)",
    "ego_progress_m": "Ego soft-plan progress (m)",
    "represented_risk": "Represented risk score",
}


def training(directory, plt):
    roundabout = directory.name == "rounD"
    suffix = "staged_training" if roundabout else "training"
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.80))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.17, top=0.82, wspace=0.36)
    paths = [directory / f"{kind}_{suffix}.csv" for kind in POPULATIONS]
    logs = [pd.read_csv(path) for path in paths]
    for ax, metric, name in zip(
        axes,
        ("c0_nll", "knots_nll"),
        ("Initial state", "Conditional knots"),
        strict=True,
    ):
        for log, label, color, line in zip(
            logs,
            POPULATION_LABELS,
            (GENERATED_COLOR, REAL_COLOR),
            ("-", "--"),
            strict=True,
        ):
            ax.plot(
                log.epoch,
                log[metric],
                label=label,
                color=color,
                linestyle=line,
                linewidth=1.35,
            )
        ax.set(xlabel="Training epoch", ylabel=f"{name} NLL")
        style_axes(ax)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.96),
    )
    return fig, list(axes), "training_diagnostics.png"


def proposal_quantiles(directory, plt):
    curves = pd.read_csv(directory / "proposal_quantiles.csv")
    protocol = json.loads((directory / "proposal_protocol.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_DOUBLE_WIDTH, 4.40), sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.11, top=0.89, hspace=0.45, wspace=0.22
    )
    for rows, kind, label in zip(axes, POPULATIONS, POPULATION_LABELS, strict=True):
        data = curves.loc[curves.population.eq(kind)]
        for ax, (feature, xlabel) in zip(rows, FEATURE_LABELS.items(), strict=True):
            for arm, color, line in (
                ("observed", REAL_COLOR, "-"),
                ("three_stage", GENERATED_COLOR, "--"),
            ):
                q = data.loc[data.feature.eq(feature) & data.arm.eq(arm)].sort_values(
                    "probability"
                )
                ax.plot(
                    q.value,
                    100 * q.probability,
                    color=color,
                    linestyle=line,
                    linewidth=1.35,
                    label="Observed source"
                    if arm == "observed"
                    else "Three-stage Flow",
                )
            ax.set(xlabel=xlabel, ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
            style_axes(ax)
        rows[0].set_ylabel(f"{label} percentile (%)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
    )
    return fig, list(axes.flat), "source_distribution.png"


def roundabout_baselines(directory, plt):
    methods = ("single_stage", "three_stage")
    contract = json.loads((directory / "flow_comparison.json").read_text())
    marginals, joint = {}, {}
    for kind in POPULATIONS:
        marginals[kind] = (
            pd.read_csv(directory / f"{kind}_marginals.csv").groupby("arm").ks.mean()
        )
        joint[kind] = (
            pd.read_csv(directory / f"{kind}_tail_coverage.csv")
            .query("topology == 'all'")
            .set_index("arm")
        )
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.40))
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.10, top=0.89, wspace=0.35, hspace=0.45
    )
    x = np.arange(len(POPULATIONS))
    for i, (arm, label, color) in enumerate(
        zip(
            methods,
            ("Single-stage Flow", "Three-stage Flow"),
            (REAL_COLOR, GENERATED_COLOR),
            strict=True,
        )
    ):
        values = (
            [marginals[kind][arm] for kind in POPULATIONS],
            [joint[kind].at[arm, "joint_sliced_wasserstein"] for kind in POPULATIONS],
            [
                100 * contract["distributions"][kind][arm]["raw_legal"]
                for kind in POPULATIONS
            ],
            [
                100 * contract["distributions"][kind][arm]["projected_legal"]
                for kind in POPULATIONS
            ],
        )
        for ax, data in zip(axes.flat, values, strict=True):
            ax.bar(x + (i - 0.5) * 0.34, data, width=0.32, color=color, label=label)
    for ax, label in zip(
        axes.flat,
        (
            "Mean marginal KS",
            "Joint sliced Wasserstein",
            "Raw start legal (%)",
            "Projected start legal (%)",
        ),
        strict=True,
    ):
        ax.set(xticks=x, xticklabels=POPULATION_LABELS, ylabel=label, ylim=(0, None))
        style_axes(ax)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_ylim(0, 100)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncols=2,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
    )
    return fig, list(axes.flat), "source_distribution.png"


def fixed_initial_state(directory, plt):
    groups = [
        pd.read_csv(directory / f"{kind}_fixed_c0_diversity.csv")
        for kind in POPULATIONS
    ]
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.18, top=0.77, wspace=0.20)
    for ax, group, label in zip(axes, groups, POPULATION_LABELS, strict=True):
        count = int(group.conditional_k.sum())
        for arm, arm_label, color, line in (
            ("three_stage", "Conditional K", GENERATED_COLOR, "-"),
            (
                "single_stage_k_only_posthoc",
                "Reattached single-stage K",
                REAL_COLOR,
                "--",
            ),
        ):
            selected = group.loc[group.arm.eq(arm), "mean_pairwise_rms_m"]
            if selected.empty:
                continue
            values = np.sort(selected.to_numpy())
            ax.step(
                np.r_[0.0, values],
                100 * np.arange(len(values) + 1) / len(values),
                where="post",
                color=color,
                linestyle=line,
                label=arm_label,
                linewidth=1.35,
            )
        ax.set(
            xlabel="Mean pairwise Frenet RMS (m)",
            xlim=(0, None),
            ylim=(0, 100),
            title=f"{label} · {count} fixed states",
        )
        style_axes(ax)
    axes[0].set_ylabel("Fixed states (%)")
    if directory.name == "rounD":
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.54, 0.965),
            ncols=2,
        )
    return fig, list(axes), "fixed_c0_knot_diversity.png"


def render(directory):
    plt = manuscript_pyplot()
    renderer = roundabout_baselines if directory.name == "rounD" else proposal_quantiles
    reports = {}
    for plot in (training, renderer, fixed_initial_state):
        fig, axes, name = plot(directory, plt)
        path, reports[name] = save_audited_panels(fig, axes, directory / name)
        plt.close(fig)
        print(path)
    (directory / "figure_qa.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    for dataset in ("exiD", "rounD", "inD"):
        render(ROOT / dataset)
