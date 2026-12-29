"""Show paired highD traffic, the trajectories of both vehicles and replay yields."""

import numpy as np
import pandas as pd
import shapely
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from ads.comparison.highD import search_avoidability as study
from ads.comparison.highD.search_lineage import HZ
from ads.comparison.search_diversity import GROUPS, METHODS
from hierarchical_world_model.comparison.cascade_response import boxes
from process_dataset.comparison.road_views import draw_path, vehicle
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_search_avoidability.png"
BLUE, STEEL = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
ORANGE = style.PAPER_ORANGE_DARK
DASHED = (0, (3.3, 1.9))
COLORS = (GRAY, STEEL, ORANGE, BLUE)
LABELS = ("Natural gap filter", "Tail sampling", "CEM", "Ours")
HEIGHT = 7.58
LEFT, RIGHT = 0.085, 0.986


def road(ax, branch, dims, frame, limits):
    """Translate neither branch. Each row uses the same fixed world-coordinate extent."""
    ax.set(xlim=limits, ylim=(-6, 6), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(-6, 6, fc=GRID, lw=0)
    for y in (-2, 2):
        ax.axhline(y, ls=(0, (5, 4)), color="white", lw=1)
    for slot, color in [(0, BLUE), (3, ORANGE)]:
        trail = branch.pose[frame - 15 : frame + 1, slot, :2]
        draw_path(ax, trail, color=color, lw=1.45)
        ticks = trail[::5]
        ax.plot(*ticks[ticks[:, 0] > limits[0] + 0.3].T, "o", c=color, ms=3.4)
    for pos, size, color in zip(
        branch.pose[frame], dims, (BLUE, GRAY, GRAY, ORANGE), strict=True
    ):
        vehicle(ax, pos, size, color)
    start = limits[0] + 1.6
    ax.plot([start, start, start + 5, start + 5], [4.85, 4, 4, 4.85], lw=0.95, c=INK)
    ax.text(start + 5.72, 4.22, "5 m", va="center", fontsize=9.5)


def endpoint(ax, branch, dims, frame, *, impact):
    pair = [0, 3]
    bodies = boxes(branch.pose[frame, pair], dims[pair])
    segment = shapely.shortest_line(*bodies)
    if impact:
        ax.add_patch(
            Circle(
                segment.centroid.coords[0],
                1.76,
                ec=ORANGE,
                fc="none",
                lw=1.45,
                zorder=5,
            )
        )
        text, color = "Collision", ORANGE
    else:
        ax.plot(*segment.xy, c=INK, lw=1.2, zorder=5, ls=(0, (2.4, 1.3)))
        text, color = f"{branch.gap[frame]:.2f} m apart", BLUE
    ax.text(
        0.95,
        0.84,
        text,
        transform=ax.transAxes,
        ha="right",
        va="center",
        color=color,
        weight="bold",
        fontsize=11,
    )


def paths(fig, index, speed, dims, branches):
    fig.text(
        0.014,
        0.978,
        f"highD #{index}   ·   Same initial state",
        fontsize=11.5,
        va="center",
        weight="bold",
    )
    fig.legend(
        handles=[
            Patch(fc=BLUE, label="Ego"),
            Patch(fc=ORANGE, label="Right-lane neighbor"),
            Patch(fc=GRAY, label="Other car"),
            Line2D([], [], c=INK, marker="o", ms=3.4, label="0.2 s intervals"),
        ],
        ncols=4,
        loc="center right",
        bbox_to_anchor=(0.995, 0.978),
        fontsize=10.3,
        columnspacing=1.21,
    )
    contact = len(branches[0].time) - 1
    titles = [
        "(a)   CaRL moves into the right lane",
        f"(b)   Alternative holds lane   ·   Target {speed:.2f} m/s",
    ]
    for r, (frame, limits, top) in enumerate(
        [(60, (54, 96), 0.922), (contact, (129, 165), 0.795)]
    ):
        width = (RIGHT - LEFT) / (2 + 0.058)
        height = width * style.IEEE_DOUBLE_WIDTH / HEIGHT * 12 / (limits[1] - limits[0])
        grid = fig.add_gridspec(
            1, 2, left=LEFT, right=RIGHT, top=top, bottom=top - height, wspace=0.058
        )
        for col, branch in enumerate(branches):
            ax = fig.add_subplot(grid[col])
            road(ax, branch, dims, frame, limits)
            if r == 0:
                ax.set_title(titles[col], fontsize=10.8, weight="bold", pad=6)
            else:
                endpoint(ax, branch, dims, frame, impact=col == 0)
            if not col:
                ax.text(
                    -0.032,
                    0.5,
                    f"{frame / HZ:.2f} s",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10.3,
                    weight="bold",
                )


def motion(fig, handover, branches):
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                c=INK,
                lw=1.6,
                ls=DASHED,
                marker="x",
                ms=6,
                mew=1.4,
                label="CaRL ends at collision",
            ),
            Line2D(
                [],
                [],
                c=INK,
                lw=1.65,
                marker="o",
                ms=5,
                mfc="white",
                mew=1.3,
                label="Alternative completes two safe runs",
            ),
        ],
        ncols=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.624),
        fontsize=10.5,
        handlelength=3.1,
        columnspacing=2.6,
    )
    grid = fig.add_gridspec(
        1, 3, left=0.07, right=RIGHT, top=0.562, bottom=0.381, wspace=0.29
    )
    axes = [fig.add_subplot(cell) for cell in grid]
    specs = (
        ("(c)  Ego speed (m/s)", (21, 34), [22, 25, 28, 31, 34], BLUE),
        ("(d)  Neighbor speed (m/s)", (20.2, 21.9), [20.4, 20.8, 21.2, 21.6], ORANGE),
        ("(e)  Body clearance (m)", (-1, 37), [0, 10, 20, 30], INK),
    )
    for j, (ax, (title, limits, ticks, color)) in enumerate(
        zip(axes, specs, strict=True)
    ):
        style.style_axes(ax, grid=j != 1, axis="y")
        ax.set(xlim=(0, 6), xticks=[0, 2, 4, 6], ylim=limits, yticks=ticks)
        ax.set_title(title, weight="bold", pad=7)
        for i in (1, 0):
            branch = branches[i]
            values = (branch.speed[:, 0], branch.speed[:, -1], branch.gap)[j]
            ax.plot(
                branch.time,
                values,
                color=color if i else GRAY,
                ls="-" if i else DASHED,
                lw=1.75,
                zorder=2,
            )
            ax.plot(
                branch.time[-1],
                values[-1],
                "o" if i else "x",
                ms=5.5 if i else 6,
                color=color if i else GRAY,
                mew=1.4,
                mfc="white",
                clip_on=False,
                zorder=4,
            )
    axes[1].hlines(
        [20.4, 20.8, 21.2, 21.6], [0, 3.2, 0, 0], 6, lw=0.45, color=GRID, zorder=0
    )
    t = handover / HZ
    axes[1].axvline(t, ls=(0, (1, 2)), c=GRAY, lw=1.05, zorder=1)
    axes[1].annotate(
        f"Handover under\nCaRL at {t:.2f} s",
        xy=(t, branches[0].speed[handover, -1]),
        xytext=(1.7, 20.65),
        ha="center",
        va="center",
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.85, "color": GRAY, "shrinkB": 4},
    )
    axes[2].annotate(
        f"Collision\n{branches[0].time[-1]:.2f} s",
        xy=(branches[0].time[-1], 0),
        xytext=(1.55, 5.1),
        ha="center",
        va="center",
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.85, "color": GRAY, "shrinkB": 5},
    )
    axes[1].set_xlabel("Simulation time (s)", labelpad=4)


def verification(fig, rows):
    fig.text(
        0.014,
        0.306,
        "(f)  Verified share of distinct failures",
        va="center",
        weight="bold",
        fontsize=11.5,
    )
    fig.legend(
        handles=[Patch(fc=c, label=l) for c, l in zip(COLORS, LABELS, strict=True)],
        ncols=4,
        loc="center right",
        bbox_to_anchor=(0.999, 0.306),
        fontsize=10.0,
        columnspacing=1.05,
    )
    fig.text(
        0.526,
        0.271,
        f"{rows.Q.sum():,} verified    ·    {rows.no_verified_alternative.sum():,} with no safe alternative found    ·    "
        f"{rows.censored.sum()} interrupted at the budget limit",
        va="center",
        ha="center",
        fontsize=10.25,
    )
    ax = fig.add_subplot(
        fig.add_gridspec(1, 1, left=LEFT, right=RIGHT, top=0.248, bottom=0.087)[0]
    )
    style.style_axes(ax, grid=False)
    ax.set(
        xlim=(-0.5, len(GROUPS) - 0.5),
        ylim=(0, 104),
        yticks=[0, 25, 50, 75, 100],
        ylabel="Verified (%)",
    )
    streams = rows.groupby(level="group").stream.nunique()
    names = [
        label.replace(" ", "\n", 1)
        if streams[key] == 1
        else label.replace(" ", "‡\n", 1)
        for key, label in GROUPS.items()
    ]
    ax.set_xticks(range(len(GROUPS)), names)
    ax.tick_params(axis="x", length=0, pad=4, labelsize=10)
    for y in (25, 50, 75, 100):
        x = -0.5
        for i, height in enumerate(rows.verified_pct):
            if height < y:
                continue
            center = i // 4 + (i % 4 - 1.5) * 0.205
            if center - x > 0.2:
                ax.hlines(y, x, center - 0.095, color=GRID, lw=0.5, zorder=0)
            x = center + 0.095
        ax.hlines(y, x, len(GROUPS) - 0.5, color=GRID, lw=0.5, zorder=0)
    for j, method in enumerate(METHODS):
        data = rows.xs(method, level="method").loc[list(GROUPS)]
        x = np.arange(len(GROUPS)) + (j - 1.5) * 0.205
        bars = ax.bar(x, data.verified_pct, width=0.19, color=COLORS[j])
        ax.bar_label(
            bars,
            labels=data.Q.to_list(),
            label_type="edge",
            padding=-13,
            color="white",
            fontsize=9.5,
            weight="bold",
        )
    fig.text(
        0.5,
        0.017,
        "Bar labels give verified counts      ·      450,000 steps per run      ·      ‡ Different random streams",
        ha="center",
        va="center",
        fontsize=10,
    )


def draw():
    rows = study.outcomes()
    pd.testing.assert_frame_equal(
        rows, pd.read_csv(study.CSV, index_col=["group", "method"])
    )
    index, handover, speed, dims, branches = study.paired_case()
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, HEIGHT), dpi=300)
    paths(fig, index, speed, dims, branches)
    motion(fig, handover, branches)
    verification(fig, rows)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
