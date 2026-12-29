"""Conditional reachability and M1 comparisons from frozen source tables."""

import numpy as np
import pandas as pd

from ads.comparison.quota_knots import DRAWS, STARTS, read_draws
from ads.comparison.quota_scale import OUTPUT
from process_dataset.shared.risk_bands import BANDS
from tools.figure_paths import save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_GRID,
    PAPER_INK,
    PAPER_ORANGE_DARK,
    freeze_layout,
    manuscript_pyplot,
    style_axes,
)

plt = manuscript_pyplot()
BLUE = PAPER_BLUE_DARK
ORANGE = PAPER_ORANGE_DARK
NAMES = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow-Planner",
    "vector_planner": "VectorPlanner",
}
SYSTEMS = [
    ("highD", "carl"),
    ("highD", "diffusion_planner"),
    ("exiD", "carl"),
    ("rounD", "flow_planner"),
    ("inD", "vector_planner"),
]


def _band_coverage(domain, summary):
    """Count distinct in-support bands reached in each frozen draw prefix."""
    frame = read_draws(domain).sort_values(["origin", "draw"])
    labels = frame.evt.to_numpy().reshape(STARTS, DRAWS)
    reached = np.sum(
        [np.logical_or.accumulate(labels == label, axis=1) for label in BANDS[:3]],
        axis=0,
    )
    row = summary.loc[domain, "evt"]
    np.testing.assert_array_equal(
        np.bincount(reached[:, -1], minlength=4), row[["zero", "one", "two", "three"]]
    )
    return np.array([(reached >= k).sum(axis=0) for k in (1, 2, 3)])


def quota_yield(data):
    """Contrast fixed scenario count and fixed total physical steps within each ADS."""
    columns = ["domain", "planner", "size"]
    order = [(d, p, n) for d, p in SYSTEMS for n in (600, 1200) if not (d == "exiD" and n == 1200)]
    high = data[data.profile.eq("1:2:3")]
    free, quota = [
        high[high.method.eq(m)].set_index(columns, verify_integrity=True).loc[order]
        for m in ("free", "evt")
    ]
    if not (free.equal_steps.eq(quota.equal_steps).all() and free.n.eq(quota.n).all()):
        raise ValueError("Unmatched scenario counts or physical budgets")
    fig, axes = plt.subplots(2, 1, figsize=(IEEE_DOUBLE_WIDTH, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.84, bottom=0.165, hspace=0.36)
    x = np.arange(len(order))
    for ax, category, title in zip(
        axes,
        ["failures", "qualified"],
        ["(a)  Valid failures", "(b)  Avoidable failures"],
        strict=True,
    ):
        ax.axhline(0, color=PAPER_INK, lw=0.8)
        for offset, key, color, label in [
            (-0.18, category, PAPER_BLUE_LIGHT, "Equal scenario count"),
            (0.18, "equal_" + category, BLUE, "Equal physical steps"),
        ]:
            if not free[key].gt(0).all():
                raise ValueError(f"No free-sampling denominator for {key}")
            change = 100 * (quota[key] / free[key] - 1)
            ax.bar(x + offset, change, width=0.34, color=color, label=label)
        ax.set_title(title, loc="left", weight="bold")
        ax.set(
            ylabel="Count change (%)",
            yticks=[-20, 0, 20, 40, 60],
            ylim=(-20, 63),
            xlim=(-0.55, len(x) - 0.45),
        )
        for line in (1.5, 3.5, 4.5, 6.5):
            ax.axvline(line, color=PAPER_GRID, lw=0.8)
        style_axes(ax, axis="y")
    axes[-1].set_xticks(x, [f"{n:,}" for d, p, n in order])
    for d, p in SYSTEMS:
        center = np.mean([i for i, row in enumerate(order) if row[:2] == (d, p)])
        axes[-1].text(
            center,
            -0.21,
            f"{d}\n{NAMES[p]}",
            transform=axes[-1].get_xaxis_transform(),
            ha="center",
            va="top",
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncols=2,
        title="Ours (1:2:3 quota) relative to free sampling",
    )
    return fig


def main():
    fig = quota_yield(pd.read_csv(OUTPUT / "quota_comparison.csv"))
    try:
        freeze_layout(fig)
        save_research_figure(fig, OUTPUT / "quota_yield.png")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
