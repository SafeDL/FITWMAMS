"""Three matched development runs on ramps and roundabouts, separate from Table VII."""

import numpy as np
import pandas as pd

from ads.comparison.closed_loop_figures import DATA_DIR, FIG_DIR
from ads.comparison.highD.plot_search_efficiency import DESIGNS
from ads.comparison.highD.search_efficiency import BUDGET, METHODS
from ads.failure_search.trajectory_diversity import RADII_M
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "search_repeats.png"
DOMAINS = {"exiD": "CaRL", "rounD": "Flow-Planner"}
COVER = [f"failure_cover_{r:g}m" for r in RADII_M]
METRICS = ["failure_distinct", "failure_max_share", *COVER]


def matched_means(directory=DATA_DIR):
    """Check shared streams and reconcile the 24 rows with the frozen means."""
    totals = pd.read_csv(directory / "discovery_development_totals.csv")
    data = totals[totals.method.isin(METHODS)].set_index(
        ["domain", "run", "method"], verify_integrity=True
    )
    keys = pd.MultiIndex.from_product(
        [DOMAINS, range(3), METHODS], names=data.index.names
    )
    if (
        not data.index.sort_values().equals(keys.sort_values())
        or not data.stage.eq("development").all()
        or not data[["budget", "physical_steps"]].eq(BUDGET).all().all()
        or not data.overlap.eq(0).all()
        or not data.groupby(level=["domain", "run"]).stream.nunique().eq(1).all()
        or data.stream.nunique() != len(DOMAINS) * 3
        or data.stream.isna().any()
    ):
        raise ValueError(
            "Unmatched runs, budget or isolation in discovery development data"
        )
    counts = data[["failure_distinct", *COVER]].to_numpy()
    if not (
        (counts > 0).all()
        and (np.diff(counts, axis=1) <= 0).all()
        and data.failure_max_share.between(0, 1).all()
    ):
        raise ValueError("Inconsistent coverage counts or seed shares")
    means = (
        data.loc[keys, METRICS].groupby(level=["domain", "method"], sort=False).mean()
    )
    frozen = pd.read_csv(
        directory / "discovery_exid_round_3round_summary.csv"
    ).set_index(["domain", "method"], verify_integrity=True)
    if not frozen.rounds.eq(3).all() or len(frozen) != len(means):
        raise ValueError("Expected three runs for every method and domain")
    pd.testing.assert_frame_equal(
        means, frozen.loc[means.index, METRICS], check_dtype=False
    )
    return means


def curves(ax, data):
    ax.set_xscale("log", base=2)
    ax.set(xlim=(0.217, 4.60), ylim=(0, 290), yticks=range(0, 281, 70))
    ax.set_xticks(RADII_M, [f"{r:g}" for r in RADII_M])
    ax.set_ylabel("Representative paths")
    style.style_axes(ax, axis="y")
    for (_, values), (name, _, color, line), marker in zip(
        data.iterrows(), DESIGNS, ("v", "s", "^", "o"), strict=True
    ):
        ax.plot(
            RADII_M,
            values[COVER],
            label=name,
            color=color,
            ls=line,
            lw=1.65,
            marker=marker,
            ms=3.9,
            mec=color,
            mew=1.05,
            mfc=color if marker in ("o", "^") else "white",
        )


def bars(ax, values, limit, step):
    style.style_axes(ax, grid=False)
    ax.set(ylim=(0, limit), yticks=np.arange(0, limit, step), xlim=(-0.57, 3.52))
    ax.set_xticks(range(4), [name for _, name, _, _ in DESIGNS])
    ax.tick_params(axis="x", length=0, pad=5)
    for i, (value, (_, _, color, _)) in enumerate(zip(values, DESIGNS, strict=True)):
        bar = ax.bar(i, value, color=color, width=0.77)
        ax.bar_label(bar, fmt="%.1f", padding=5, fontsize=9.5, color=style.PAPER_INK)


def draw():
    means = matched_means()
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 4.80), dpi=300)
    grid = fig.add_gridspec(
        2,
        7,
        left=0.084,
        right=0.986,
        bottom=0.148,
        top=0.846,
        hspace=0.58,
        wspace=0.69,
    )
    for i, (domain, planner) in enumerate(DOMAINS.items()):
        data = means.loc[domain].loc[list(METHODS)]
        left = fig.add_subplot(grid[i, :3])
        middle = fig.add_subplot(grid[i, 3:5])
        right = fig.add_subplot(grid[i, 5:])
        curves(left, data)
        bars(middle, data.failure_distinct, 445, 100)
        bars(right, 100 * data.failure_max_share, 56, 10)
        left.set_title(f"({'ad'[i]})  {domain}   ·   {planner}", weight="bold", pad=7)
        middle.set_title(f"({'be'[i]})  Distinct failures", weight="bold", pad=7)
        right.set_title(f"({'cf'[i]})  Top seed share (%)", weight="bold", pad=7)
    left.set_xlabel("Separation threshold (m)")
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.953),
        ncols=4,
        handlelength=2.4,
        columnspacing=2.2,
        fontsize=10.5,
    )
    fig.text(
        0.5,
        0.034,
        "Mean of three matched runs     ·     450,000 simulation steps per method and run",
        ha="center",
        va="center",
        fontsize=10,
    )
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
