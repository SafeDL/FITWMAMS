"""Plot verified highD discoveries and reconcile them with all failure events."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ads.comparison.highD import search_efficiency as study
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_search_efficiency.png"
INK, GRAY, PALE = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
BLUE, STEEL, ORANGE = (
    style.PAPER_BLUE_DARK,
    style.PAPER_BLUE_MID,
    style.PAPER_ORANGE_DARK,
)
END = study.BUDGET // 1000
DESIGNS = [
    ("Natural gap filter", "Natural", GRAY, (0, (1.1, 1.3))),
    ("Tail sampling", "Tail", STEEL, (0, (5, 1.7, 1, 1.7))),
    ("CEM", "CEM", ORANGE, (0, (4, 1.6))),
    ("Ours", "Ours", BLUE, "-"),
]
PLANNERS = ["CaRL", "Diffusion Planner"]


def legend(fig):
    handles = [
        Line2D([], [], label=label, ls=ls, color=color, lw=1.8)
        for label, _, color, ls in DESIGNS
    ]
    handles.append(Patch(facecolor=PALE, label="Repeated failures"))
    fig.text(0.018, 0.975, "highD", fontsize=11.25, va="center", weight="bold")
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.994, 0.975),
        borderaxespad=0,
        ncol=len(handles),
        columnspacing=1.4,
        handlelength=2.20,
        fontsize=10.2,
    )
    fig.text(
        0.5,
        0.029,
        "† One case with no safe alternative found       ‡ One replay stopped at the budget limit",
        ha="center",
        va="center",
        fontsize=10,
    )


def axes_style(ax, row, *, zoom=False):
    limit, tick = [(485, 100), (848, 200)][row]
    ax.set(ylim=(0, limit), yticks=np.arange(0, limit, tick))
    for value in ax.get_yticks()[1:]:
        fraction = value / limit
        if fraction > 0.92 and not zoom:
            continue
        start = 0.57 if zoom and fraction > 0.48 else 0
        ax.axhline(value, xmin=start, lw=0.52, color=PALE, zorder=0)
    ax.tick_params(axis="both", length=3, pad=3, labelsize=10)


def verified_curve(ax, trials, row):
    """A successful repeated witness contributes steps but no new case."""
    axes_style(ax, row, zoom=True)
    ax.set(xlim=(0, END), xticks=[0, 150, 300, END])
    ax.set_title(
        f"({'ac'[row]})  {PLANNERS[row]}   ·   Verified avoidable failures",
        weight="bold",
        pad=8,
    )
    zoom_top = (30, 50)[row]
    ax.axhspan(0, zoom_top, facecolor=style.PAPER_BG_NEUTRAL, zorder=0)
    zoom = ax.inset_axes([0.092, 0.586, 0.395, 0.353])
    zoom.set_facecolor(style.PAPER_BG_NEUTRAL)
    zoom.set(
        xlim=(0, END),
        ylim=(0, zoom_top),
        xticks=[0, END],
        yticks=[0, zoom_top // 2, zoom_top],
    )
    zoom.tick_params(length=2, pad=2)
    zoom.grid(axis="y", color=PALE, lw=0.45)
    for i, (part, (_, _, color, ls)) in enumerate(zip(trials, DESIGNS, strict=True)):
        verified = (
            part.loc[part.outcome.eq("verified"), "q_at"]
            .sort_values()
            .to_numpy(dtype=int)
        )
        n = len(verified)
        x = np.r_[0, verified / 1000, END]
        y = np.r_[0, np.arange(1, n + 1), n]
        for panel in [ax, zoom] if i < 2 else [ax]:
            panel.step(
                x,
                y,
                where="post",
                color=color,
                ls=ls,
                lw=1.55 if i >= 2 else 1.25,
                dash_capstyle="butt",
                solid_capstyle="butt",
            )
        dest = zoom if i < 2 else ax
        delta = 0
        if row == 1 and i >= 2:
            delta = 2.5 if i == 2 else -2.5
        dest.annotate(
            str(n),
            xy=(END, n),
            xytext=(4, delta),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=10.2,
            weight="bold",
        )
    if row == 1:
        ax.set_xlabel("Simulation steps (thousands)", labelpad=4)


def breakdown(ax, trials, row):
    """Partition events by novelty and mark single cases missing a witness."""
    axes_style(ax, row)
    ax.set_title(f"({'bd'[row]})  All failures at {END}k steps", weight="bold", pad=8)
    ax.set(xlim=(-0.52, 3.52), xticks=range(4), xticklabels=[d[1] for d in DESIGNS])
    ax.tick_params(axis="x", length=0, pad=5)
    ax.get_xticklabels()[-1].set_weight("bold")
    width = 0.66
    for x, (part, (_, _, color, _)) in enumerate(zip(trials, DESIGNS, strict=True)):
        total = len(part)
        repeated = part.outcome.eq("repeat").sum()
        distinct = total - repeated
        verified = part.outcome.eq("verified").sum()
        censored = part.outcome.eq("censored").sum()
        unverified = part.outcome.eq("unverified").sum()
        assert distinct - verified == unverified + censored <= 1
        mark = "‡" if censored else "†" if unverified else ""
        ax.bar(x, distinct, width, color=color)
        if repeated:
            ax.bar(x, repeated, width, bottom=distinct, color=PALE)
            ax.text(
                x,
                distinct + repeated / 2,
                str(repeated),
                color=INK,
                ha="center",
                va="center",
                fontsize=10,
            )
            ax.text(
                x,
                distinct / 2,
                f"{distinct}{mark}",
                color="white",
                ha="center",
                va="center",
                fontsize=10.5,
                weight="bold",
            )
        ax.annotate(
            str(total) if repeated else f"{total}{mark}",
            xy=(x, total),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            weight="bold",
            fontsize=10.5,
        )


def draw():
    records = pd.read_csv(study.CSV)
    study.validate(records)
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 5.48), dpi=300)
    grid = fig.add_gridspec(
        2,
        11,
        left=0.073,
        right=0.985,
        top=0.885,
        bottom=0.145,
        hspace=0.38,
        wspace=0.34,
    )
    legend(fig)
    for row, planner in enumerate(study.PLANNERS):
        trials = [
            records[(records.planner == planner) & (records.method == method)]
            for method in study.METHODS
        ]
        verified_curve(fig.add_subplot(grid[row, :6]), trials, row)
        breakdown(fig.add_subplot(grid[row, 7:]), trials, row)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
