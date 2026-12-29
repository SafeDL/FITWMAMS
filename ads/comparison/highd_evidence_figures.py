"""Build the highD repair figure from frozen experimental results."""

import numpy as np
import pandas as pd

from tools import plot_style as style
from tools.figure_paths import FIGURES, ROOT, save_research_figure

BASE = ROOT / "results/ads/dataset_comparison"
LOOP = BASE / "closed_loop"
DEST = FIGURES / "ads/highD"
BLUE = style.PAPER_BLUE_DARK
ORANGE, NEUTRAL = style.PAPER_ORANGE_DARK, style.PAPER_MUTED
INK = style.PAPER_INK
POLICIES = ("carl", "diffusion_planner")
NAMES = ("CaRL", "DP")
plt = style.manuscript_pyplot()
plt.rcParams.update(
    {
        "legend.columnspacing": 0.7,
        "axes.labelpad": 3,
        "axes.unicode_minus": True,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
    }
)


def layout():
    fig, axes = plt.subplots(
        1, 3, figsize=(style.IEEE_DOUBLE_WIDTH, 2.89), dpi=style.PAPER_FIGURE_DPI
    )
    fig.subplots_adjust(left=0.098, right=0.991, bottom=0.208, top=0.79, wspace=0.437)
    for ax, letter in zip(axes, "abc", strict=True):
        style.style_axes(ax, axis="y")
        ax.text(
            -0.245,
            1.19,
            f"({letter})",
            transform=ax.transAxes,
            fontsize=11,
            va="center",
            ha="center",
            fontweight="bold",
        )
    return fig, axes


def above(ax, columns, **kwargs):
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.522, 1.19),
        ncol=columns,
        borderaxespad=0,
        borderpad=0,
        labelspacing=0.30,
        **kwargs,
    )


def export(fig, name):
    try:
        save_research_figure(fig, DEST / f"{name}.png")
    finally:
        plt.close(fig)


def _handback_and_selection(ax, bx):
    cases = pd.read_csv(LOOP / "handback_intersection_summary.csv").set_index("group")
    capacity = pd.read_csv(LOOP / "natural_repair_capacity.csv")
    capacity = capacity[(capacity.domain == "highD") & (capacity.arm == "minimal")].set_index(
        "group"
    )
    for i, (model, name, color) in enumerate(zip(POLICIES, NAMES, [BLUE, ORANGE], strict=True)):
        folder = ROOT / "results/ads/highD" / model / "closed_loop"
        record = cases.loc[model]
        selected = capacity.loc[model]
        choices = pd.read_csv(folder / "supply/choices.csv.gz")
        passed = choices[(choices.arm == "minimal") & choices.qualified]
        assert len(passed) == record.finite_verified and passed.instance_id.is_unique
        n = record.qualified_pool
        steps = passed["count"].to_numpy(dtype=int)
        assert (steps > 0).all() and (steps == passed["count"]).all()
        counts = np.r_[np.bincount(np.minimum(steps, 5), minlength=6)[1:], n - len(steps)]
        assert counts.sum() == n and counts[0] == record.fixed_one
        ax.bar(
            np.arange(6) + (i - 0.5) * 0.4,
            100 * counts / n,
            width=0.36,
            edgecolor=color,
            linewidth=0.65,
            facecolor=color if i == 0 else style.PAPER_ORANGE_LIGHT,
            label=name,
        )
        order = pd.read_csv(folder / "natural_repair/selection/roster.csv").sort_values(
            "selection_rank"
        )
        assert order.instance_id.is_unique and set(order.instance_id).issubset(
            set(passed.instance_id)
        )
        assert (order.selection_rank == np.arange(selected.selected)).all()
        gains = order.marginal_gain.to_numpy()
        assert np.all(gains > 0) and np.isclose(gains.sum(), selected.full_pool_utility_F)
        bx.plot(
            np.arange(len(order) + 1),
            np.r_[0, np.cumsum(gains)],
            color=color,
            ls="-" if i == 0 else "--",
            label=name,
        )
        bx.plot(len(order), gains.sum(), "o" if i == 0 else "s", color=color, ms=3.7)
        bx.annotate(
            f"{len(order)}",
            (len(order), gains.sum()),
            (-1, 5 if i == 0 else -13),
            textcoords="offset points",
            ha="right",
            color=color,
        )
    ax.set(
        xlim=(-0.55, 5.55),
        ylim=(0, 85),
        yticks=range(0, 81, 20),
        xlabel="Minimum guidance (steps)",
        ylabel="Avoidable failures (%)",
    )
    ax.set_xticks(range(6), ["1", "2", "3", "4", "≥5", "Fail"])
    above(ax, 2)
    bx.set(
        xlim=(0, 370),
        ylim=(0, 75),
        xticks=[0, 100, 200, 300],
        yticks=[0, 20, 40, 60],
        xlabel="Selected demonstrations",
        ylabel=r"Coverage utility $F(\sigma)$",
    )
    above(bx, 2)


def _observed_events(cx):
    pairs = pd.read_csv(LOOP / "paired_score_statistics.csv")
    pairs = pairs[(pairs.domain == "highD") & (pairs.control == "Base") & (pairs.prior == "tail")]
    pairs = pairs.set_index(["group", "endpoint"])
    offsets = np.array([0, 1.1, 2.45, 3.55])
    records = pairs.loc[[(m, t) for t in ["collision", "offroad"] for m in POLICIES]]
    assert (records.after - records.before == records.added - records.eliminated).all()
    cx.bar(offsets, -records.eliminated, width=0.62, color=BLUE, label="Removed")
    cx.bar(offsets, records.added, width=0.62, color=ORANGE, label="Added")
    cx.axhline(0, color=INK, linewidth=0.65)
    cx.axvline(1.775, color=NEUTRAL, linewidth=0.6, ls=":")
    cx.set(
        xlim=(-0.58, 4.25),
        ylim=(-54, 12),
        yticks=[-50, -40, -30, -20, -10, 0, 10],
        ylabel="Change in event count",
    )
    cx.set_xticks(offsets, NAMES * 2)
    for offset, name in zip([0.55, 3], ["Collision", "Off-road"], strict=True):
        cx.text(
            offset,
            -0.206,
            name,
            transform=cx.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
        )
    above(cx, 2)


def repair():
    """Distributions of minimal guidance, diminishing coverage, and held-out events."""
    fig, (ax, bx, cx) = layout()
    _handback_and_selection(ax, bx)
    _observed_events(cx)
    export(fig, "highd_repair_mechanisms")


if __name__ == "__main__":
    repair()
