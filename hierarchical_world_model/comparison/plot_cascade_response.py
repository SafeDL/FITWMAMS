"""Show spatial propagation, its timing, and paired background collision counts."""

import numpy as np
import pandas as pd
import shapely
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from hierarchical_world_model.comparison.cascade_response import (
    CSV,
    DOMAINS,
    DT,
    MODES,
    boxes,
    matched_counts,
    measure,
)
from hierarchical_world_model.comparison.deepening_figures import FIG_DIR
from process_dataset.comparison.road_views import draw_path, road, road_graph, vehicle
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "round_cascade_response.png"
INK, GRAY, BLUE, ORANGE = (
    style.PAPER_INK,
    style.PAPER_MUTED,
    style.PAPER_BLUE_DARK,
    style.PAPER_ORANGE_DARK,
)
LIGHT = style.PAPER_BLUE_LIGHT
RANGES = ("One hop", "Two hops", "Unbounded")
DETAIL = (98.6, -38.85)
WIDTH, HEIGHT = 16.4, 11.75
LINES = (
    {"color": ORANGE, "lw": 1.45, "ls": "--"},
    {"color": BLUE, "lw": 1.7},
    {
        "color": INK,
        "lw": 0,
        "marker": "o",
        "mfc": "white",
        "ms": 3.8,
        "mew": 0.9,
        "markevery": 12,
    },
)


def spatial(ax, zoom, graph, trace, frame, index):
    state, dims = trace["state"], trace["size"]
    actors = (LIGHT, GRAY, style.PAPER_BLUE_MID, ORANGE if index == 0 else BLUE)
    road(ax, graph, (96.6, -30.42), 32, 29.7)
    for j, c in enumerate(actors):
        draw_path(ax, state[: frame + 1, j, :2], lw=1.45, color=c)
        vehicle(ax, state[frame, j, :3], dims[j], c)
    ax.add_patch(
        Rectangle(
            (DETAIL[0] - WIDTH / 2, DETAIL[1] - HEIGHT / 2),
            WIDTH,
            HEIGHT,
            fc="none",
            ec=INK,
            ls=(0, (4, 2)),
            lw=0.86,
            zorder=5,
        )
    )
    ax.set_title(
        f"({'abc'[index]})  {RANGES[index]}",
        loc="center",
        weight="bold",
        pad=6,
        fontsize=11.5,
    )
    road(zoom, graph, DETAIL, WIDTH, HEIGHT)
    footprints = boxes(state[frame], dims)
    for j in (1, 3):
        vehicle(zoom, state[frame, j, :3], dims[j], actors[j])
        zoom.plot(*footprints[j].exterior.xy, color=INK, lw=0.68, zorder=6)
    a, b = shapely.shortest_line(footprints[1], footprints[3]).coords
    center = np.mean([a, b], axis=0)
    distance = trace["gap"][frame]
    if distance:
        zoom.plot(*zip(a, b), lw=1.6, color=BLUE, zorder=7)
        zoom.plot(*zip(a, b), "o", ms=3, mec=BLUE, mfc="white", zorder=8)
    else:
        zoom.plot(*center, "x", mew=1.6, ms=7, color=ORANGE, zorder=8)
    label = "Contact" if not distance else f"{distance:.2f} m"
    zoom.annotate(
        label,
        center,
        xytext=(90.8, -40.33),
        weight="bold",
        va="center",
        color=actors[3],
        fontsize=10.0,
        arrowprops={"arrowstyle": "-", "lw": 0.95, "color": actors[3]},
        zorder=9,
    )
    zoom.plot(
        [91.5, 91.5, 93.5, 93.5], [-43.45, -43.75, -43.75, -43.45], lw=1, color=INK
    )
    zoom.text(92.5, -43.13, "2 m", ha="center", va="bottom", fontsize=9.5)
    for side in (0, 1):
        zoom.plot(
            [side, side],
            [0, 1],
            transform=zoom.transAxes,
            clip_on=False,
            color=GRAY,
            lw=0.55,
        )
        zoom.plot(
            [0, 1],
            [side, side],
            transform=zoom.transAxes,
            clip_on=False,
            color=GRAY,
            lw=0.55,
        )


def dynamics(ax, j, traces, frame):
    title, units, bounds, ticks = [
        ("Second car speed", "Speed (m/s)", (3.9, 8.45), [4, 5, 6, 7, 8]),
        ("Second car braking", "Deceleration (m/s²)", (-0.15, 3.5), [0, 1, 2, 3]),
        ("Between both cars", "Clearance (m)", (-0.32, 6.15), [0, 2, 4, 6]),
    ][j]
    ax.set_title(
        f"({'def'[j]})  {title}", loc="left", fontsize=10.5, weight="bold", pad=6
    )
    ax.set(
        xlim=(0, 6),
        xticks=[0, 2, 4, 6],
        ylim=bounds,
        yticks=ticks,
        ylabel=units,
        xlabel="Time (s)",
    )
    style.style_axes(ax, axis="y")
    for start in traces["hop2"]["chain"][:, 0]:
        ax.axvline(start * DT, color=GRAY, lw=0.8, ls=":", zorder=1)
    for i, key in enumerate(MODES):
        tr = traces[key]
        # Plot measured speed differences at the end of each physical step.
        speed = tr["state"][:, 3, 3]
        values = (speed, np.maximum(0, -np.diff(speed) / DT), tr["gap"])[j]
        time = (np.arange(len(values)) + int(j == 1)) * DT
        keep = time <= frame * DT if not i else np.ones(len(time), bool)
        ax.plot(time[keep], values[keep], **LINES[i])
    if j == 2:
        ax.plot(frame * DT, 0, "x", color=ORANGE, ms=6, mew=1.6)


def summary(total, changes):
    counts = matched_counts()
    x = np.arange(3)
    total.set_title(
        "(g)  Background collisions", loc="left", weight="bold", fontsize=11, pad=8
    )
    total.set(ylabel="Scenes out of 3,072", ylim=(0, 88), yticks=[0, 20, 40, 60, 80])
    total.set_xticks(x, RANGES)
    bottom = np.zeros(3)
    for domain, color in zip(
        DOMAINS, (BLUE, LIGHT, style.PAPER_ORANGE_MID), strict=True
    ):
        v = counts.loc[domain, list(MODES)].to_numpy()
        total.bar(
            x,
            v,
            width=0.56,
            bottom=bottom,
            color=color,
            edgecolor="white",
            lw=0.65,
            label=domain,
        )
        bottom += v
    for i, t in enumerate(bottom):
        total.text(
            i, t + 2, f"{int(t)}", ha="center", va="bottom", weight="bold", fontsize=11
        )
    total.legend(
        ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), handlelength=1.2
    )
    changes.set_title(
        "(h)  Paired changes from one to two hops",
        loc="left",
        weight="bold",
        fontsize=10.6,
        pad=8,
    )
    changes.set(ylabel="Scenes per 1,024", ylim=(0, 18.5), yticks=[0, 5, 10, 15])
    changes.set_xticks(x, DOMAINS)
    changes.bar(
        x - 0.17, counts.hop2_resolved, width=0.31, color=BLUE, label="Resolved"
    )
    changes.bar(x + 0.17, counts.hop2_added, width=0.31, color=ORANGE, label="New")
    changes.legend(
        ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), handlelength=1.2
    )
    for ax in (total, changes):
        style.style_axes(ax, grid=False)


def draw():
    traces, frame = measure(pd.read_csv(CSV))
    graph = road_graph("rounD")
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, 8.64), dpi=style.PAPER_FIGURE_DPI
    )
    fig.text(
        0.015,
        0.977,
        f"rounD    ·    {frame * DT:.2f} s",
        va="center",
        fontsize=11.5,
        weight="bold",
    )
    fig.legend(
        handles=[
            Patch(fc=LIGHT, ec=INK, label="Ego"),
            Patch(fc=GRAY, label="First car"),
            Patch(fc=style.PAPER_BLUE_MID, label="Other"),
            Patch(fc=ORANGE, label="Second car tracking"),
            Patch(fc=BLUE, label="Second car responding"),
        ],
        ncols=5,
        loc="center right",
        bbox_to_anchor=(1, 0.977),
        handlelength=1.1,
        columnspacing=0.8,
        fontsize=10,
    )
    maps = fig.add_gridspec(
        1, 3, left=0.02, right=0.98, wspace=0.065, top=0.922, bottom=0.684
    )
    zooms = fig.add_gridspec(
        1, 3, left=0.02, right=0.98, wspace=0.065, top=0.676, bottom=0.492
    )
    for j, key in enumerate(MODES):
        spatial(
            fig.add_subplot(maps[j]),
            fig.add_subplot(zooms[j]),
            graph,
            traces[key],
            frame,
            j,
        )
    fig.legend(
        handles=[
            Line2D([], [], label=n, **s) for n, s in zip(RANGES, LINES, strict=True)
        ],
        loc="center left",
        bbox_to_anchor=(0.025, 0.464),
        ncols=3,
        fontsize=10,
        columnspacing=0.8,
    )
    first, second = traces["hop2"]["chain"][:, 0] * DT
    fig.text(
        0.99,
        0.464,
        f"Handovers at {first:.2f} s and {second:.2f} s (if enabled)",
        ha="right",
        va="center",
        fontsize=10,
    )
    curves = fig.add_gridspec(
        1, 3, left=0.085, right=0.98, top=0.416, bottom=0.282, wspace=0.44
    )
    for j in range(3):
        dynamics(fig.add_subplot(curves[j]), j, traces, frame)
    stats = fig.add_gridspec(
        1, 2, left=0.085, right=0.98, top=0.18, bottom=0.068, wspace=0.32
    )
    summary(fig.add_subplot(stats[0]), fig.add_subplot(stats[1]))
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
