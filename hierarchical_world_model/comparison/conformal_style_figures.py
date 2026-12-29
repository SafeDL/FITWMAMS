"""Four-domain handover and driver-style comparisons from frozen source tables."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from PIL import Image

from tools.figure_paths import ROOT, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    PAPER_ORANGE_LIGHT,
    PAPER_ORANGE_MID,
    freeze_layout,
    manuscript_pyplot,
    style_axes,
)

BASE = ROOT / "results/hierarchical_world_model/dataset_comparison"
CONFORMAL = BASE / "conformal_handover"
STYLE = BASE / "style_takeover"
DOMAINS = ["highD", "exiD", "rounD", "inD"]
COLORS = [PAPER_BLUE_LIGHT, PAPER_BLUE_DARK]
MAIN = "路线 Frenet 定向共形反事实移交"
EXECUTORS = ["Population-Calibrated Microscopic Driver Baseline", "Ours"]
PLANNERS = [
    "highD\nCaRL",
    "highD\nDiffusion Planner",
    "exiD\nCaRL",
    "rounD\nFlow-Planner",
    "inD\nVectorPlanner",
]
plt = manuscript_pyplot()


def save(fig, folder, name):
    try:
        freeze_layout(fig)
        path = save_research_figure(fig, folder / f"{name}.png")
    finally:
        plt.close(fig)
    with Image.open(path) as image:
        assert image.format == "PNG" and min(image.size) > 500
        assert np.allclose(image.info["dpi"], 300, atol=0.01)
        image.verify()


def seam_bars(axis, table, title):
    if not np.isfinite(table.values).all() or (table.values < 0).any():
        raise ValueError(f"Expected finite nonnegative values for {title}")
    style_axes(axis, axis="x")
    positions = np.arange(len(table))
    width = 0.70 / len(table.columns)
    for index, (column, color) in enumerate(zip(table, COLORS, strict=True)):
        offset = (index - (len(table.columns) - 1) / 2) * width
        axis.barh(
            positions + offset, table[column], width * 0.91, color=color, label=column
        )
    axis.set_yticks(positions, table.index)
    axis.set_ylim(len(table) - 0.5, -0.5)
    axis.set_xlim(0, table.values.max() * 1.09 or 1.0)
    axis.set_title(title, loc="left", weight="bold")


def legend(fig, *axes):
    entries = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    fig.legend(
        entries.values(), entries.keys(), loc="outside upper center", ncols=len(entries)
    )


def horizon_sensitivity():
    """Show all measured horizons at their true spacing, with no fitted trend."""
    validation = pd.read_csv(CONFORMAL / "validation.csv")
    selected = validation[validation.method == MAIN]
    fig, axes = plt.subplots(
        2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.2), layout="constrained", sharex=True
    )
    horizons = [1.0, 1.6, 2.0]
    panels = [
        ("(a) Neutral triggers", "neutral"),
        ("(b) Scripted triggers", "script"),
        ("(c) Related responses", "responses"),
        ("(d) Early responses", "early"),
    ]
    styles = [
        (PAPER_BLUE_DARK, "-", "o"),
        (PAPER_ORANGE_DARK, "--", "s"),
        (PAPER_MUTED, ":", "^"),
        (PAPER_ORANGE_MID, "-.", "D"),
    ]
    for ax, (title, metric) in zip(axes.flat, panels, strict=True):
        counts = selected.pivot(index="horizon_s", columns="domain", values=metric).loc[
            horizons, DOMAINS
        ]
        if not np.isfinite(counts.values).all() or (counts.values < 0).any():
            raise ValueError(f"Invalid validation counts for {metric}")
        for domain, (color, ls, marker) in zip(DOMAINS, styles, strict=True):
            ax.plot(
                horizons,
                counts[domain],
                label=domain,
                color=color,
                ls=ls,
                marker=marker,
                ms=7.2 if domain == "highD" else 5,
                markerfacecolor="none",
                markeredgewidth=1.3,
            )
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(horizons)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        style_axes(ax, axis="y")
    for ax in axes[1]:
        ax.set_xlabel("Prediction horizon (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Count")
    legend(fig, axes[0, 0])
    save(fig, CONFORMAL, "horizon_sensitivity_4domain")


def observability():
    """Decompose the mean prior SD into the posterior SD and its contraction."""
    audit = pd.read_csv(STYLE / "observability_audit_4domain.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.73), sharey=True, layout="constrained"
    )
    for axis, (title, group) in zip(
        axes,
        [
            ("(a) No social evidence", "e_soc==0"),
            ("(b) Observed social interaction", "e_soc>0"),
        ],
        strict=True,
    ):
        table = (
            audit[audit.group == group]
            .set_index("domain", verify_integrity=True)
            .loc[DOMAINS]
        )
        delta = table.prior_sigma - table.sigma
        if not np.isfinite(delta).all() or (delta < 0).any() or (table.sigma < 0).any():
            raise ValueError(
                "Expected finite posterior SD no greater than the prior SD"
            )
        pos = np.arange(len(table))
        axis.bar(
            pos, table.sigma, width=0.57, label="Posterior SD", color=PAPER_BLUE_DARK
        )
        axis.bar(
            pos,
            delta,
            bottom=table.sigma,
            width=0.57,
            label="Prior SD − posterior SD",
            color=PAPER_ORANGE_LIGHT,
        )
        axis.set_xticks(pos, [f"{d}\n(n = {n})" for d, n in table["count"].items()])
        axis.set_title(title, loc="left", weight="bold")
        style_axes(axis, axis="y")
    axes[0].set_ylabel("Mean social latent SD")
    legend(fig, axes[0])
    save(fig, STYLE, "observability_contraction_4domain")


def seams():
    # highD records the realized yaw rate at 25 Hz. The other worlds record
    # steering commands at 5 Hz, so these quantities cannot share an axis.
    events = pd.read_csv(STYLE / "benchmark_b_seams_4domain.csv")
    events["domain"] = events.domain + "\n" + events.planner
    methods = [
        "路线 Frenet 定向共形移交加既有规则基座",
        "路线 Frenet 定向共形移交加变分因果风格编码器",
    ]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, 4.12),
        sharey="row",
        height_ratios=(2, 3),
        layout="constrained",
    )
    titles = [
        ("(a) Acceleration change (m/s²)", "(b) Yaw rate change (mrad/s)"),
        ("(c) Acceleration change (m/s²)", "(d) Steering change (rad)"),
    ]
    for col, metric in enumerate(["mean_da_switch", "mean_dsteer_or_yaw_switch"]):
        table = events.pivot(index="domain", columns="method", values=metric).loc[
            PLANNERS, methods
        ]
        table.columns = EXECUTORS
        for row, subset in enumerate([table.iloc[:2], table.iloc[2:]]):
            scale = 1000 if (row, col) == (0, 1) else 1
            seam_bars(axes[row, col], subset * scale, titles[row][col])
            axes[row, col].xaxis.set_major_locator(MaxNLocator(nbins=5))
    legend(fig, axes[0, 0])
    save(fig, STYLE, "benchmark_b_seams_4domain")


def render_all():
    horizon_sensitivity()
    observability()
    seams()


if __name__ == "__main__":
    render_all()
