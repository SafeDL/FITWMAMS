"""Compare local search choices, costs and verified outcomes in highD run 0."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ads.comparison.highD import search_allocation as study
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_search_allocation.png"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
GRAY, GRID = style.PAPER_MUTED, style.PAPER_GRID
LEFT, RIGHT = 0.166, 0.976
LIMIT = study.BUDGET / 1000
NAMES = {
    "scenario_uniform": "Scene layout",
    "c0_base_latent": "Initial state",
    "k_base_latent": "Future knots",
    "diffusion_noise": "Diffusion noise",
    "driver_latent": "Driver style",
    "maneuver_latent": "Maneuver",
    "policy_response_innovations": "Response noise",
    "policy_calibration_innovations": "Calibration noise",
    "joint": "Joint",
}
SCALE = LinearSegmentedColormap.from_list(
    "choice",
    [
        (0, BLUE),
        (0.28, style.PAPER_BLUE_LIGHT),
        (0.4, style.PAPER_BG_NEUTRAL),
        (0.52, style.PAPER_ORANGE_LIGHT),
        (0.74, style.PAPER_ORANGE_MID),
        (1, ORANGE),
    ],
)
NORM = Normalize(0, 25)
MISSING = {"facecolor": GRAY, "edgecolor": "none"}
REPEAT = {"facecolor": style.PAPER_BLUE_LIGHT, "edgecolor": "none"}
LINES = [(BLUE, "-", "CaRL"), (ORANGE, (0, (4, 1.5)), "Diffusion Planner (DP)")]


def key(fig, image):
    fig.text(0.015, 0.978, "Selection (%)", va="center", weight="bold", fontsize=10.5)
    scale = fig.add_axes([0.164, 0.972, 0.316, 0.013], label="<colorbar>")
    bar = fig.colorbar(
        image, cax=scale, orientation="horizontal", ticks=np.arange(0, 26, 5)
    )
    bar.outline.set_visible(False)
    scale.tick_params(length=2, pad=1.5)
    fig.legend(
        handles=[
            Patch(**MISSING, label="No draw"),
            Patch(color=BLUE, label="New avoidable failures"),
            Patch(**REPEAT, label="Repeats"),
        ],
        loc="center right",
        bbox_to_anchor=(0.986, 0.975),
        ncol=3,
        borderaxespad=0,
        handlelength=1.25,
        columnspacing=1.05,
        fontsize=10,
    )


def overview(fig, grid, idx, heat, totals):
    """Keep each operator aligned with the three zero-based companion bars."""
    assert tuple(heat.index) == tuple(totals.index) == tuple(NAMES)
    assert heat.max().max() <= NORM.vmax
    axes = [fig.add_subplot(grid[idx, :4])]
    axes.extend(fig.add_subplot(grid[idx, col]) for col in (4, 5, 6))
    ax = axes[0]
    y = np.arange(len(NAMES))
    img = ax.imshow(
        heat,
        extent=(0, LIMIT, len(y) - 0.5, -0.5),
        aspect="auto",
        interpolation="nearest",
        cmap=SCALE,
        norm=NORM,
    )
    for b in heat.columns[heat.isna().all()]:
        width = study.PER / 1000
        ax.axvspan(b * width, (b + 1) * width, **MISSING)
    ax.hlines(y[:-1] + 0.5, 0, LIMIT, lw=0.95, color="white")
    ax.set(yticks=y, yticklabels=list(NAMES.values()), xticks=np.arange(0, 451, 90))
    ax.tick_params(axis="y", length=0, pad=5, labelsize=10.2)
    ax.get_yticklabels()[study.CHOICES.index(study.DRIVER)].set_weight("bold")
    ax.spines["left"].set_visible(False)
    fig.text(
        0.015,
        ax.get_position().y1 + 0.010,
        ["(a)  highD   ·   CaRL", "(b)  highD   ·   DP"][idx],
        va="bottom",
        weight="bold",
        fontsize=11.5,
    )
    cost, count, rate = axes[1:]
    bars = [
        (cost, totals.physical_steps / 1000, GRAY, [0, 30, 60], 65),
        (count, totals.new_failure, BLUE, [0, 50, 100], 100),
        (rate, totals["yield"], ORANGE, [0, 10, 20], 22),
    ]
    count.barh(y, totals.repeat, left=totals.new_failure, height=0.64, **REPEAT)
    for panel, values, color, ticks, limit in bars:
        assert 0 <= values.min() <= values.max() <= limit
        panel.barh(y, values, height=0.64, color=color, linewidth=0)
        panel.set(xlim=(0, limit), xticks=ticks, yticks=[])
        panel.grid(axis="x", color=GRID, linewidth=0.55)
    row = totals.loc[study.DRIVER]
    if row.new_failure == 0:
        rate.text(
            1.6,
            study.CHOICES.index(study.DRIVER),
            "0",
            va="center",
            color=ORANGE,
            weight="bold",
        )
    assert totals.F.max() <= count.get_xlim()[1]
    for panel, title in zip(
        axes,
        ("Budget spent (k steps)", "Cost (k steps)", "Failures", "New / 10k"),
        strict=True,
    ):
        panel.set_ylim(len(y) - 0.5, -0.5)
        panel.set_title(title, pad=7, fontsize=10.2, weight="bold")
        panel.tick_params(axis="x", length=2.5, pad=2.5)
    return img


def trace_panels(fig, traces):
    fig.text(
        0.015,
        0.393,
        "(c)  Driver style near known failures",
        weight="bold",
        fontsize=11.5,
        va="center",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=c,
                ls=ls,
                label=f"{name}   {paid.new.sum()}/{len(paid)} new",
                lw=1.7,
            )
            for (c, ls, name), (_, paid) in zip(LINES, traces, strict=True)
        ],
        loc="center right",
        bbox_to_anchor=(0.986, 0.393),
        borderaxespad=0,
        ncol=2,
        handlelength=2.1,
        fontsize=10,
    )
    grid = fig.add_gridspec(
        3, 1, left=LEFT, right=0.898, top=0.355, bottom=0.068, hspace=0.25
    )
    axes = [fig.add_subplot(cell) for cell in grid]
    settings = [
        ("Smoothed yield\n(new / 10k)", [0, 30, 60], 72),
        ("Selection\nprobability (%)", [0, 6, 12], 14),
        ("Cumulative\ncost (k steps)", [0, 20, 40], 48),
    ]
    for i, (ax, (label, ticks, maximum)) in enumerate(zip(axes, settings, strict=True)):
        ax.set(
            xticks=np.arange(0, 451, 50),
            xlim=(0, LIMIT),
            yticks=ticks,
            ylim=(-maximum * 0.05, maximum),
        )
        ax.text(
            -0.125,
            0.5,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.2,
        )
        ax.grid(color=GRID, linewidth=0.5)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=3, labelbottom=i == 2)
        ax.tick_params(axis="y", length=2, pad=3)
    for (trace, paid), (color, ls, _) in zip(traces, LINES, strict=True):
        times = trace.intake_at / 1000
        series = [
            (times, trace.smoothed, "{:.1f}"),
            (times, trace.probability, "{:.2f}%"),
            (
                np.r_[times.iloc[0], paid.finished / 1000],
                np.r_[0, paid.cumulative / 1000],
                "{:.1f}k",
            ),
        ]
        for ax, (x, values, fmt) in zip(axes, series, strict=True):
            end = np.asarray(values)[-1]
            assert max(values) < ax.get_ylim()[1]
            ax.step(
                np.r_[x, LIMIT],
                np.r_[values, end],
                where="post",
                color=color,
                ls=ls,
                lw=1.45,
            )
            ax.annotate(
                fmt.format(end),
                (LIMIT, end),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=color,
                weight="bold",
            )
    axes[-1].set_xlabel(
        "Total simulation budget spent (thousands of steps)", labelpad=4
    )


def draw():
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 8.02), dpi=300)
    grid = fig.add_gridspec(
        2, 7, left=LEFT, right=RIGHT, top=0.898, bottom=0.451, wspace=0.28, hspace=0.36
    )
    table = pd.read_csv(study.CSV)
    traces = []
    for idx, planner in enumerate(study.PLANNERS):
        rows = table[table.planner.eq(planner)]
        data = study.attempts(planner)
        heat, totals = study.summarize(rows, data)
        image = overview(fig, grid, idx, heat, totals)
        traces.append(study.terminal_feedback(rows, data))
    key(fig, image)
    trace_panels(fig, traces)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
