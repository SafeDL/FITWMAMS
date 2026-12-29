"""Compare the four archived braking weights at the chosen CaRL decision."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ads.comparison.highD import guidance_replay as study
from process_dataset.comparison.road_views import draw_path, vehicle
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_guidance_replay.png"
BLUE, STEEL = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
ORANGE = style.PAPER_ORANGE_DARK
LINES = {
    0.0: ("CaRL alone", INK, (0, (3, 1.6))),
    0.25: ("0.25", ORANGE, (0, (5, 1.3, 1, 1.3))),
    0.50: ("0.50 selected", BLUE, "-"),
    1.0: ("1.00", STEEL, (0, (1.2, 1.1))),
}
HEIGHT = 5.76
LEFT, RIGHT = 0.018, 0.982


def heading(fig, x, y, label):
    fig.text(x, y, label, weight="bold", va="center", fontsize=11.3)


def control(fig, start, end, finish):
    heading(fig, LEFT, 0.969, "(a)  highD #291")
    fig.text(
        LEFT + (RIGHT - LEFT) * (start + end) / (2 * finish),
        0.969,
        f"One brake correction   ·   {end - start:.2f} s",
        ha="center",
        va="center",
        color=ORANGE,
        weight="bold",
        fontsize=11,
    )
    ax = fig.add_axes([LEFT, 0.869, RIGHT - LEFT, 0.084], xlim=(0, finish), ylim=(0, 1))
    ax.set_axis_off()
    for x, y, c in ((0, start, BLUE), (start, end, ORANGE), (end, finish, BLUE)):
        ax.axvspan(x, y, ymin=0.405, ymax=0.992, fc=c, lw=0)
    for x, label in (
        (start / 2, "CaRL"),
        ((finish + end) / 2, f"CaRL resumes   ·   {finish - end:.2f} s"),
    ):
        ax.text(
            x,
            0.69,
            label,
            fontsize=10.7,
            ha="center",
            va="center",
            color="white",
            weight="bold",
        )
    for x, label, align in (
        (0, "0 s", "left"),
        (start, f"{start:.2f} s", "right"),
        (end, f"{end:.2f} s", "left"),
        (finish, f"{finish:.2f} s", "right"),
    ):
        ax.text(x, 0.12, label, ha=align, va="center", fontsize=10.2)


def xy(data, name):
    return data[[f"{name}_x_m", f"{name}_y_m", f"{name}_yaw_rad"]].to_numpy()


def paths(fig, trials, dims):
    heading(fig, LEFT, 0.817, "(b)  Ego paths after handback")
    fig.text(0.336, 0.817, "Braking weight", ha="left", va="center", fontsize=10)
    fig.legend(
        handles=[
            Line2D([], [], label=name, c=color, ls=ls, lw=1.8)
            for name, color, ls in LINES.values()
        ],
        loc="center right",
        bbox_to_anchor=(0.995, 0.817),
        ncols=4,
        fontsize=10,
        handlelength=1.9,
        columnspacing=1.05,
    )
    xmin, xmax = 140, 170
    height = style.IEEE_DOUBLE_WIDTH * (RIGHT - LEFT) / HEIGHT * 8 / (xmax - xmin)
    ax = fig.add_axes(
        [LEFT, 0.782 - height, RIGHT - LEFT, height],
        xlim=(xmin, xmax),
        ylim=(-6, 2),
        aspect="equal",
    )
    ax.set_axis_off()
    ax.axhspan(-6, 2, fc=GRID, lw=0)
    ax.axhline(-2, c="white", lw=1.2, ls=(0, (6, 4)), zorder=1.1)
    ax.plot([141, 141, 143, 143], [1.05, 0.68, 0.68, 1.05], lw=1, c=INK)
    ax.text(143.4, 0.83, "2 m", va="center")
    for strength, part in trials.items():
        _, color, ls = LINES[strength]
        track = xy(part, "ego")
        draw_path(
            ax,
            track[:, :2],
            color=color,
            lw=2.1 if strength == 0.5 else 1.7,
            ls=ls,
            zorder=2,
        )
        x, y = track[-1, :2]
        if part.outcome.iloc[-1] == "collision":
            ax.plot(x, y, marker="x", ms=7.4, mew=1.7, color=color, zorder=6)
            ax.annotate(
                f"{part.time_s.iloc[-1]:.2f} s",
                xy=(x, y),
                xytext=(x + (-1.5 if strength == 0 else 1.45), -5.28),
                ha="center",
                va="center",
                color=color,
                weight="bold",
                fontsize=10.7,
                arrowprops={
                    "arrowstyle": "-",
                    "color": color,
                    "lw": 0.95,
                    "shrinkB": 5,
                },
            )
        else:
            ax.plot(
                x, y, marker="o", ms=4.7, mfc="white", mew=1.5, color=color, zorder=3
            )
    selected = trials[0.5]
    for name, size, color in zip(("ego", "right"), dims, (BLUE, GRAY), strict=True):
        vehicle(ax, xy(selected, name)[-1], size, color)
    ax.text(
        168.9,
        0.82,
        f"Vehicles at {selected.time_s.iloc[-1]:.2f} s   ·   Selected run",
        ha="right",
        va="center",
        color=BLUE,
        weight="bold",
        fontsize=10.8,
    )
    ax.text(
        143.0,
        -5.27,
        "Collisions",
        ha="center",
        va="center",
        weight="bold",
        fontsize=10.6,
    )


def curves(fig, trials, start, end):
    grid = fig.add_gridspec(
        1, 2, left=0.091, right=0.982, top=0.378, bottom=0.140, wspace=0.285
    )
    command, gap = [fig.add_subplot(cell) for cell in grid]
    for ax, title in (
        (command, "(c)  Braking command (m/s²)"),
        (gap, "(d)  Clearance to the right car (m)"),
    ):
        ax.set_title(title, weight="bold", pad=7)
        style.style_axes(ax, grid=False)
    command.set(
        xlim=(2.4, 3.4),
        xticks=np.arange(2.4, 3.41, 0.2),
        ylim=(1.6, 2.96),
        yticks=[1.6, 2, 2.4, 2.8],
    )
    command.axvspan(
        start, end, color=style.PAPER_ORANGE_LIGHT, alpha=0.58, lw=0, zorder=0
    )
    command.text(
        (start + end) / 2,
        2.84,
        "Guided",
        ha="center",
        va="center",
        fontsize=10,
        weight="bold",
    )
    command.text(
        3.1,
        2.84,
        "CaRL resumes",
        ha="center",
        va="center",
        fontsize=10.2,
        weight="bold",
        color=BLUE,
    )
    gap.set(
        xlim=(5, 6),
        xticks=np.arange(5, 6.01, 0.2),
        ylim=(-0.045, 1.5),
        yticks=[0, 0.4, 0.8, 1.2],
    )
    for strength, part in trials.items():
        _, color, ls = LINES[strength]
        kw = {"color": color, "ls": ls, "lw": 1.8 if strength == 0.5 else 1.55}
        during = part[part.time_s.between(2.4, 3.4)]
        command.step(during.time_s, -during.command_mps2, where="post", **kw)
        close = part[part.time_s.ge(5)]
        gap.plot(close.time_s, close.clearance_m, **kw)
        gap.plot(
            part.time_s.iloc[-1],
            part.clearance_m.iloc[-1],
            "x" if part.outcome.iloc[-1] == "collision" else "o",
            ms=6,
            mfc="white",
            mew=1.5,
            c=color,
            clip_on=False,
        )
    selected = trials[0.5]
    best = selected.loc[selected.clearance_m.idxmin()]
    gap.annotate(
        f"Weight 0.50\nMinimum {best.clearance_m:.2f} m",
        xy=(best.time_s, best.clearance_m),
        xytext=(5.69, 1.22),
        ha="center",
        va="center",
        color=BLUE,
        weight="bold",
        fontsize=10.5,
        arrowprops={"arrowstyle": "-", "lw": 0.95, "color": BLUE, "shrinkB": 3},
    )
    strongest = trials[1.0].iloc[-1]
    gap.annotate(
        f"{strongest.clearance_m:.3f} m",
        xy=(strongest.time_s, strongest.clearance_m),
        xytext=(5.976, 0.342),
        arrowprops={"arrowstyle": "-", "lw": 0.85, "shrinkB": 4, "color": STEEL},
        ha="right",
        va="center",
        fontsize=9.5,
        color=INK,
    )
    for ax in (command, gap):
        ax.set_xlabel("Simulation time (s)", labelpad=4)
    fig.text(
        0.5,
        0.021,
        "A weight of 0.50 blends CaRL’s longitudinal action and the full brake request in equal parts.",
        va="center",
        ha="center",
        fontsize=10.2,
    )


def draw():
    data = pd.read_csv(study.CSV)
    dims = study.validate(data)
    trials = {strength: part for strength, part in data.groupby("strength")}
    chosen = data[data.selected]
    start = chosen[chosen.guided].time_s.min()
    end = chosen[chosen.guided.shift(fill_value=False) & ~chosen.guided].time_s.item()
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, HEIGHT), dpi=300)
    control(fig, start, end, chosen.time_s.iloc[-1])
    paths(fig, trials, dims)
    curves(fig, trials, start, end)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
