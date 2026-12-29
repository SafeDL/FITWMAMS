"""Count-preserving handback and selection flows with highD coverage gains."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from ads.comparison.highD import guidance_coverage as study
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_guidance_coverage.png"
BLUE, STEEL, LIGHT = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID, style.PAPER_BLUE_LIGHT
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
ORANGE = style.PAPER_ORANGE_DARK
LINES = {
    "carl": ("CaRL", BLUE, "-"),
    "diffusion_planner": ("Diffusion Planner", ORANGE, (0, (4, 1.65))),
}


def ribbon(ax, x0, x1, y0, y1, height, color):
    """A case contributes the same vertical thickness at both ends."""
    mid = (x0 + x1) / 2
    vertices = [
        (x0, y0),
        (mid, y0),
        (mid, y1),
        (x1, y1),
        (x1, y1 + height),
        (mid, y1 + height),
        (mid, y0 + height),
        (x0, y0 + height),
        (x0, y0),
    ]
    codes = [
        Path.MOVETO,
        *([Path.CURVE4] * 3),
        Path.LINETO,
        *([Path.CURVE4] * 3),
        Path.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Path(vertices, codes), fc=color, lw=0))


def flow(fig, counts):
    fig.text(
        0.017,
        0.964,
        "(a)  From avoidable failures to training demonstrations",
        fontsize=11.7,
        weight="bold",
        va="center",
    )
    fig.text(
        0.984,
        0.964,
        "5 ADS configurations   ·   3 runs each",
        ha="right",
        va="center",
        fontsize=10.4,
    )
    ax = fig.add_axes([0.008, 0.547, 0.984, 0.374], xlim=(0, 500), ylim=(0, 145))
    ax.set_axis_off()
    total = counts.to_numpy().sum()
    keep, zero, failed = counts[[study.KEEP, study.ZERO, study.FAILED]].sum().to_numpy()
    passed = keep + zero
    # All links share a scale; the two exits stop at their actual stage.
    factor = 105 / total
    kept_h, zero_h, failed_h = keep * factor, zero * factor, failed * factor
    pass_h = kept_h + zero_h
    ribbon(ax, 102, 249, 29 + failed_h, 45, pass_h, GRID)
    ribbon(ax, 102, 249, 29, 7, failed_h, style.PAPER_ORANGE_LIGHT)
    ribbon(ax, 255, 390, 45 + zero_h, 102, kept_h, LIGHT)
    ribbon(ax, 255, 390, 45, 28, zero_h, style.PAPER_ORANGE_LIGHT)
    for x, y, h, c in [
        (96, 29, 105, INK),
        (249, 45, pass_h, STEEL),
        (249, 7, failed_h, ORANGE),
        (390, 102, kept_h, BLUE),
        (390, 28, zero_h, ORANGE),
    ]:
        ax.add_patch(Rectangle((x, y), 6, h, lw=0, fc=c))
    for x, y, n, label, color in [
        (49, 82, total, "Avoidable\nfailures", INK),
        (175, 90, passed, "Verified after\nhandback", BLUE),
        (447, 126, keep, "Retained for\ntraining", BLUE),
        (447, 58, zero, "No additional\ncoverage", ORANGE),
    ]:
        ax.text(
            x,
            y + 12,
            f"{n:,}",
            fontsize=15,
            color=color,
            ha="center",
            va="center",
            weight="bold",
        )
        ax.text(x, y - 13, label, ha="center", va="center", fontsize=11.3)
    ax.text(
        263,
        7 + failed_h / 2,
        f"{failed:,}",
        ha="left",
        va="center",
        fontsize=12.5,
        weight="bold",
        color=ORANGE,
    )
    ax.text(
        291,
        7 + failed_h / 2,
        "No verified handback",
        ha="left",
        va="center",
        fontsize=10.8,
    )


def curves(fig, gains):
    fig.text(0.017, 0.5, "highD", weight="bold", va="center", fontsize=11.5)
    handles = [
        Line2D(
            [],
            [],
            color=color,
            ls=ls,
            lw=1.95,
            label=f"{label}   ({len(gains[key])} retained)",
        )
        for key, (label, color, ls) in LINES.items()
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.56, 0.5),
        ncols=2,
        columnspacing=2.6,
        handlelength=2.8,
        fontsize=10.8,
    )
    grid = fig.add_gridspec(
        1, 2, left=0.083, right=0.985, top=0.412, bottom=0.135, wspace=0.314
    )
    cumulative, marginal = [fig.add_subplot(cell) for cell in grid]
    for ax, title in [
        (cumulative, "(b)  Cumulative coverage utility (%)"),
        (marginal, "(c)  Gain in coverage utility (log scale)"),
    ]:
        style.style_axes(ax, grid=False)
        ax.set(xlim=(0, 360), xticks=[0, 100, 200, 300])
        ax.set_title(title, loc="center", weight="bold", fontsize=10.9, pad=7)
    cumulative.set(ylim=(0, 107), yticks=[0, 25, 50, 75, 100])
    cumulative.axhline(90, c=GRAY, ls=(0, (1.5, 2.0)), lw=0.85, zorder=0)
    for key in LINES:
        if np.any(gains[key] <= 0) or not np.isfinite(gains[key]).all():
            raise ValueError(f"Expected positive gains for all retained cases in {key}")
    marginal.set_yscale("log")
    marginal.set(
        ylim=(0.00052, 3.6),
        yticks=[0.001, 0.01, 0.1, 1],
        yticklabels=["0.001", "0.01", "0.1", "1"],
    )
    marginal.minorticks_off()
    marginal.grid(axis="y", lw=0.55, color=GRID)
    for key, (_, color, ls) in LINES.items():
        inc = gains[key]
        rank = np.arange(1, len(inc) + 1)
        percent = 100 * np.cumsum(inc) / inc.sum()
        first = np.searchsorted(percent, 90) + 1
        kw = {"color": color, "ls": ls, "lw": 1.7}
        cumulative.step(np.r_[0, rank], np.r_[0, percent], where="post", **kw)
        marginal.step(rank, inc, where="post", **kw)
        for ax, y in [(cumulative, percent), (marginal, inc)]:
            ax.plot(rank[-1], y[-1], "o", ms=5, mew=1.35, c=color, mfc="white")
        cumulative.plot(first, percent[first - 1], "o", ms=4.2, color=color)
        cumulative.annotate(
            f"{first} cases",
            xy=(first, percent[first - 1]),
            xytext=((208, 63) if key == "carl" else (126, 37)),
            color=color,
            ha="center",
            va="center",
            weight="bold",
            fontsize=10.6,
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": color, "shrinkB": 3},
        )
    cumulative.text(
        351, 80.4, "90%", ha="right", va="center", fontsize=10.5, color=GRAY
    )
    fig.text(
        0.529,
        0.046,
        "Demonstrations retained in selection order",
        fontsize=10.9,
        ha="center",
        va="center",
    )


def draw():
    counts, gains = study.read()
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 4.92), dpi=300)
    flow(fig, counts)
    curves(fig, gains)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
