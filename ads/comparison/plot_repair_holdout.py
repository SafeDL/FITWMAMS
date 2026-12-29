"""Paired violations and changes in the two component rates on held-out scenes."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ads.comparison.closed_loop_figures import DATA_DIR, FIG_DIR, GROUPS
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "repair_holdout.png"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
INK, GRAY, LIGHT = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_BLUE_LIGHT
PRIORS = {"tail": "Long-tail scenes", "natural": "Natural scenes"}
ENDPOINTS = ("violation", "collision", "offroad")
LABELS = {
    "carl": "highD CaRL",
    "diffusion_planner": "highD DP",
    "exiD": "exiD",
    "rounD": "rounD",
    "inD": "inD",
}
# Text positions in percentage points. The symbols always use the measured rates.
LABEL_XY = {
    "tail": {
        "carl": (-1.25, -0.86),
        "diffusion_planner": (-1.02, 0.48),
        "exiD": (-1.49, -1.52),
        "rounD": (-1.99, 0.89),
        "inD": (0.59, -1.73),
    },
    "natural": {
        "carl": (-1.46, -0.40),
        "diffusion_planner": (-0.71, 0.96),
        "exiD": (-1.26, -1.02),
        "rounD": (-2.15, 0.65),
        "inD": (0.57, -1.76),
    },
}


def holdout(path=DATA_DIR / "paired_score_statistics.csv"):
    """Use Base pairs for all endpoints, including both highD planners."""
    rows = pd.read_csv(path)
    keys = ["group", "prior", "endpoint"]
    expected = pd.MultiIndex.from_product([GROUPS, PRIORS, ENDPOINTS], names=keys)
    rows = (
        rows.loc[rows.control == "Base"]
        .set_index(keys, verify_integrity=True)
        .loc[expected]
    )
    if not (
        (rows.total == 5000)
        & (rows.pairs > 0)
        & (rows.pairs + rows.excluded == rows.total)
        & (rows.after - rows.before == rows.net)
        & (rows.added - rows.eliminated == rows.net)
        & np.isclose(rows.difference_pp, 100 * rows.net / rows.pairs)
    ).all():
        raise ValueError("Inconsistent paired counts or rate changes")
    if rows.pairs.unstack().nunique(axis=1).ne(1).any():
        raise ValueError("Endpoints require the same matched sample")
    for name in ("before", "after"):
        counts = rows[name].unstack()
        if not counts.violation.between(
            counts[["collision", "offroad"]].max(axis=1),
            counts.collision + counts.offroad,
        ).all():
            raise ValueError("Violation count is incompatible with the union of events")
    return rows


def bars(ax, rates, highd):
    """Separate zero-based scales keep highD readable against higher-rate domains."""
    x = np.arange(len(rates))
    ymax = 3.25 if highd else 54
    ax.set(ylim=(0, ymax), xlim=(-0.53, len(x) - 0.47))
    ax.set_yticks([0, 1, 2, 3] if highd else [0, 10, 20, 30, 40, 50])
    style.style_axes(ax, grid=False)
    for j, (key, color) in enumerate([("before", LIGHT), ("after", BLUE)]):
        ax.bar(x + (j - 0.5) * 0.38, 100 * rates[key] / rates.pairs, 0.35, color=color)
    ax.set_xticks(x, [LABELS[group].replace(" ", "\n") for group in rates.index])
    for i, row in enumerate(rates.itertuples()):
        height = 100 * max(row.before, row.after) / row.pairs
        ax.text(
            i,
            height + 0.038 * ymax,
            f"{row.net:+d}".replace("-", "−"),
            ha="center",
            va="bottom",
            color=INK,
            fontsize=10.4,
            weight="bold",
        )


def quadrant(ax, changes, prior):
    xmin, xmax, ymin, ymax = -3.05, 1.0, -2.52, 1.43
    ax.set(
        xlim=(xmin, xmax), ylim=(ymin, ymax), xticks=range(-3, 2), yticks=range(-2, 2)
    )
    for x, w, y, h, color in [
        (xmin, -xmin, ymin, -ymin, LIGHT),
        (xmin, -xmin, 0, ymax, style.PAPER_ORANGE_LIGHT),
        (0, xmax, ymin, -ymin, style.PAPER_ORANGE_LIGHT),
    ]:
        ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", alpha=0.23))
    style.style_axes(ax, grid=False)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.axhline(0, color=GRAY, lw=0.8)
    for group, row in changes.iterrows():
        x, y = row.collision, row.offroad
        if x > 0 or y > 0:
            color, marker = ORANGE, "D"
        elif x == 0 or y == 0:
            color, marker = GRAY, "s"
        else:
            color, marker = BLUE, "o"
        ax.scatter(
            x,
            y,
            marker=marker,
            s=56,
            color=color,
            edgecolors="white",
            linewidths=0.85,
            zorder=4,
        )
        ax.annotate(
            LABELS[group],
            (x, y),
            xytext=LABEL_XY[prior][group],
            ha="center",
            va="center",
            color=INK,
            fontsize=10.4,
            weight="bold" if group in ("carl", "diffusion_planner") else "normal",
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 0.85,
                "shrinkA": 1,
                "shrinkB": 3.5,
            },
        )
    ax.set_xlabel("Change in collision rate (pp)")


def draw():
    data = holdout()
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 5.40), dpi=300)
    fig.legend(
        handles=[Patch(fc=LIGHT, label="Base"), Patch(fc=BLUE, label="Ours")],
        loc="center left",
        bbox_to_anchor=(0.063, 0.963),
        ncol=2,
        fontsize=10.7,
    )
    fig.text(
        0.975,
        0.963,
        "Labels show the change in violation counts (Ours − Base)",
        va="center",
        ha="right",
        fontsize=10.3,
        color=INK,
    )
    grid = fig.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.977,
        bottom=0.103,
        top=0.856,
        height_ratios=[242, 312],
        hspace=0.199 / 0.277,
        wspace=0.094 / 0.399,
    )
    for i, (prior, title) in enumerate(PRIORS.items()):
        x = 0.085 + i * 0.493
        rows = data.xs(prior, level="prior")
        rates = rows.xs("violation", level="endpoint").loc[list(GROUPS)]
        for y, letter, subtitle in [(0.890, "ab"[i], title), (0.451, "cd"[i], title)]:
            fig.text(
                x,
                y,
                f"({letter})  {subtitle}",
                weight="bold",
                va="center",
                fontsize=11.6,
            )
        domains = grid[0, i].subgridspec(1, 2, width_ratios=[147, 201], wspace=51 / 174)
        left = fig.add_subplot(domains[0])
        right = fig.add_subplot(domains[1])
        bars(left, rates.iloc[:2], True)
        bars(right, rates.iloc[2:], False)
        ax = fig.add_subplot(grid[1, i])
        quadrant(ax, rows.difference_pp.unstack(), prior)
        if i == 0:
            left.set_ylabel("Violation rate (%)")
            ax.set_ylabel("Change in off-road rate (pp)")
    handles = [
        Line2D([], [], lw=0, marker=m, color=c, markersize=6.4, label=label)
        for m, c, label in [
            ("o", BLUE, "Both rates fell"),
            ("s", GRAY, "One unchanged"),
            ("D", ORANGE, "One rate rose"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.526, 0.512),
        ncol=3,
        fontsize=10.4,
        columnspacing=2.0,
    )
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
