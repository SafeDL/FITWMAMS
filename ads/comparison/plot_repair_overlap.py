"""Compare net rate changes and shared fixes on the jointly valid mechanism panel."""

import numpy as np

from ads.comparison import repair_overlap as study
from ads.comparison.closed_loop_figures import FIG_DIR
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "repair_overlap.png"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_MID
GRAY, INK = style.PAPER_MUTED, style.PAPER_INK
SAMPLES = (
    "highD CaRL",
    "highD DP",
    "exiD CaRL",
    "rounD Flow-Planner",
    "inD VectorPlanner",
)


def rates(ax, data, y):
    values = data[list(study.WORLDS)].div(data.common, axis=0) * 100
    labels = ["Ours", "LitSim-style", "Autonomous"]
    for j, (key, name, color) in enumerate(
        zip(study.WORLDS, labels, [BLUE, ORANGE, INK], strict=True)
    ):
        pos = y + (j - 1) * 0.25
        ax.barh(pos, values[key], height=0.218, color=color, label=name)
        for row, number in zip(pos, values[key], strict=True):
            if number == 0:
                ax.text(
                    -0.154,
                    row,
                    "0",
                    ha="right",
                    va="center",
                    fontsize=10,
                    weight="bold",
                )
    if values.to_numpy().max() > 0 or values.to_numpy().min() < -3:
        raise ValueError("The signed rate change falls outside the plotted range")
    ax.set(xlim=(-3.0, 0), xticks=[-3, -2, -1, 0])
    ax.axvline(0, lw=0.80, c=GRAY)
    ax.set_yticks(
        y,
        [f"{label}\nn = {n:,}" for label, n in zip(SAMPLES, data.common, strict=True)],
    )
    ax.tick_params(axis="y", length=0, labelsize=10.2, pad=6)
    ax.set_xlabel("Violation rate after − before (pp)", labelpad=5)


def overlap(ax, data, y):
    hits = data[["in_1", "in_2", "in_3"]]
    total = hits.sum(axis=1)
    if total.le(0).any():
        raise ValueError("Undefined overlap among scenes with no eliminated violations")
    shares = hits.div(total, axis=0) * 100
    start = np.zeros(len(y))
    for key, label, color in zip(
        hits,
        ["1 model", "2 models", "All 3"],
        [style.PAPER_GRID, style.PAPER_BLUE_LIGHT, BLUE],
        strict=True,
    ):
        width = shares[key].to_numpy()
        ax.barh(
            y, width, left=start, height=0.51, fc=color, label=label, ec="white", lw=0.7
        )
        for x, cy, w, n in zip(start, y, width, hits[key], strict=True):
            if n:
                ax.text(
                    x + w / 2,
                    cy,
                    f"{n}",
                    ha="center",
                    va="center",
                    fontsize=10.3,
                    weight="bold",
                    color="white" if key == "in_3" else INK,
                )
        start += width
    ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[])
    ax.set_xlabel("Share of scenes improved in ≥1 model (%)", labelpad=5)


def draw():
    data = study.counts()
    y = np.arange(len(data))
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 3.92), dpi=300)
    grid = fig.add_gridspec(
        1, 2, left=0.196, right=0.974, top=0.801, bottom=0.159, wspace=0.174
    )
    left, right = [fig.add_subplot(slot) for slot in grid]
    for ax, title in zip(
        [left, right],
        [
            "(a)  Net change by traffic model",
            "(b)  Overlap of corrected scenes",
        ],
        strict=True,
    ):
        ax.set(ylim=(y[-1] + 0.49, -0.49))
        style.style_axes(ax, grid=False)
        ax.spines["left"].set_visible(False)
        for k in y[:-1]:
            ax.axhline(k + 0.50, c=style.PAPER_GRID, lw=0.65)
        box = ax.get_position()
        fig.text(
            (box.x0 + box.x1) / 2,
            0.942,
            title,
            fontsize=11,
            ha="center",
            va="center",
            weight="bold",
        )
    rates(left, data, y)
    overlap(right, data, y)
    for ax in (left, right):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.022),
            ncols=3,
            fontsize=9.8,
            columnspacing=0.82,
            handlelength=1.10,
            borderaxespad=0,
        )
    fig.text(
        0.091,
        0.850,
        "Common scenes",
        ha="center",
        va="center",
        fontsize=10.7,
        weight="bold",
    )
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
