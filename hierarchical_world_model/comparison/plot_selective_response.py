"""Matched highD snapshots, vehicle-level handovers and independent control probes."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from hierarchical_world_model.comparison.selective_response import (
    ACTIONS,
    CSV,
    controls,
    measure,
)
from process_dataset.comparison.road_views import vehicle
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = (
    FIGURES / "hierarchical_world_model/conformal_handover/highd_selective_response.png"
)
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
LIGHT = style.PAPER_BLUE_LIGHT
TRIGGERS = {"release": "Gap opens", "conflict": "Conflict", "following": "Following"}
COLUMNS = ("Baseline", "Hard braking", "Right cut-in", "Acceleration")
# Elapsed ticks from onset, at the same physical times for all four interventions.
FRAMES = (8, 25, 50)
LEFT, RIGHT = 0.086, 0.985


def road(ax, poses, ref_x, sizes, lanes, admitted, *, initial=False):
    """Center the moving camera on the baseline ego, including in the other columns."""
    lower, upper = lanes[0, 0] - lanes[0, 1] / 2, lanes[-1, 0] + lanes[-1, 1] / 2
    ax.set(xlim=(-27, 26), ylim=(lower, upper), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(lower, upper, fc=GRID, lw=0)
    for y, w in lanes[:-1]:
        ax.axhline(y + w / 2, ls=(0, (6, 4)), color="white", lw=1 if initial else 0.7)
    for i, (point, size) in enumerate(zip(poses, sizes, strict=True)):
        x, y, yaw = point[:3]
        x -= ref_x
        assert -27 + size[0] / 2 < x < 26 - size[0] / 2
        if i in admitted:
            ax.add_patch(
                Rectangle(
                    (x - size[0] / 2 - 0.55, y - size[1] / 2 - 0.42),
                    size[0] + 1.1,
                    size[1] + 0.84,
                    fc="white",
                    ec=ORANGE,
                    lw=0.82,
                    zorder=2,
                )
            )
        color = LIGHT if not i else ORANGE if i in admitted else BLUE
        vehicle(ax, (x, y, yaw), size, color)
    if not initial:
        return
    for i, name in enumerate(("Ego", "Front", "Rear", "Right front", "Right rear")):
        x = poses[i, 0] - ref_x
        y = upper + 1.3 if i <= 2 else lanes[0, 0]
        ax.text(x, y, name, ha="center", va="center", fontsize=10.5, weight="bold")
    y = lanes[0, 0]
    ax.plot([-24, -24, -14, -14], [y + 0.48, y, y, y + 0.48], color=INK, lw=1)
    ax.text(-19, y - 0.95, "10 m", ha="center", va="center")
    ax.annotate(
        "",
        xy=(11, y),
        xytext=(3, y),
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.2},
    )


def trajectories(ax, col, t, state, starts, contact):
    offset = state[:, 1:, 0] - state[:, 0, None, 0]
    ax.set(
        xlim=(-0.045, 3.04),
        ylim=(-38, 46),
        xticks=[0, 1, 2, 3],
        yticks=[-30, -15, 0, 15, 30, 45],
    )
    if col == 0:
        ax.set_ylabel("Longitudinal offset (m)")
    else:
        ax.tick_params(labelleft=False)
    style.style_axes(ax, grid=False)
    for level in (-15, 15, 45):
        ax.axhline(level, color=GRID, lw=0.45, zorder=0)
    ax.axhline(0, color=GRAY, lw=0.85, ls=":")
    for j, y in enumerate(offset.T, 1):
        onset, reason = starts.get(j, (len(t), None))
        ax.plot(
            t[: onset + 1],
            y[: onset + 1],
            lw=1.48,
            ls="-" if j < 3 else (0, (3, 2)),
            color=BLUE if j < 3 else GRAY,
        )
        if j in starts:
            ax.plot(t[onset:], y[onset:], color=ORANGE, lw=1.95)
            ax.plot(
                t[onset],
                y[onset],
                "o",
                ms=4.6,
                mec=ORANGE,
                mew=1.25,
                mfc="white",
                zorder=5,
            )
            ax.annotate(
                f"{t[onset]:.2f} s\n{TRIGGERS[reason]}",
                (t[onset], y[onset]),
                xytext=(-2, 6 if j == 1 else -6),
                textcoords="offset points",
                va="bottom" if j == 1 else "top",
                color=ORANGE,
                weight="bold",
                fontsize=10,
            )
    if contact:
        ax.plot(t[-1], offset[-1, 0], "x", ms=6, mew=1.6, color=INK, clip_on=False)
        ax.annotate(
            f"Contact\n{t[-1]:.2f} s",
            (t[-1], offset[-1, 0]),
            xytext=(-1, 25),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.75},
        )


def negatives(ax, other):
    pairs, windows = controls()
    for panel, label in [
        (ax, "(f)  Adjacent-lane margin alerts"),
        (other, "(g)  Extra handovers in spatial controls"),
    ]:
        panel.set_title(label, loc="left", weight="bold", pad=8, fontsize=10.8)
        style.style_axes(panel, grid=False)
    x = np.arange(len(pairs))
    rates = pairs.directional / pairs.parallel * 100
    ax.bar(x, rates, width=0.54, fc=BLUE)
    ax.set_xticks(x, [f"{k}\n{n:,} pairs" for k, n in pairs.parallel.items()])
    ax.set(ylabel="Flagged pairs (%)", ylim=(0, 25), yticks=np.arange(0, 21, 5))
    for i in (0, 1, 2):
        ax.text(
            i,
            rates.iloc[i] + 0.6,
            f"{rates.iloc[i]:.2f}%" if i < 2 else f"{rates.iloc[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            weight="bold",
            color=BLUE,
        )
    x = np.arange(len(windows))
    direct, indirect = (
        windows[key] / windows.windows * 100 for key in ["direct", "indirect"]
    )
    other.bar(x, direct, width=0.52, fc=ORANGE, label="Direct")
    other.bar(
        x,
        indirect,
        width=0.52,
        bottom=direct,
        fc=LIGHT,
        ec=BLUE,
        lw=0.75,
        label="Two-hop",
    )
    other.set_xticks(x, [f"{k}\n{n:,} windows" for k, n in windows.windows.items()])
    other.set(ylabel="Windows affected (%)", ylim=(0, 4.62), yticks=range(5))
    other.legend(
        loc="upper left",
        bbox_to_anchor=(0.003, 1.02),
        borderaxespad=0.25,
        handlelength=1.1,
    )
    other.text(
        1,
        (direct + indirect).iloc[1] + 0.12,
        f"{windows.at['rounD', 'indirect']} of {windows.loc['rounD', ['direct', 'indirect']].sum()} two-hop",
        ha="center",
        va="bottom",
        fontsize=9.5,
        weight="bold",
    )


def draw():
    table = pd.read_csv(CSV)
    t, states, starts, sizes, lanes = measure(table)
    collision = set(
        table.action[table.scene_first_contact & table.time_from_onset_s.eq(t[-1])]
    )
    assert collision == {"acceleration"}
    # The cross marks the front vehicle, so verify its identity independently.
    accel = states["acceleration"]
    gap = oriented_box_gap(accel[:, 0, :3], sizes[0], accel[:, 1, :3], sizes[1])
    assert np.all(gap[:-1] > 0) and abs(gap[-1]) < 1e-4
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, 8.55), dpi=style.PAPER_FIGURE_DPI
    )
    fig.text(
        0.014,
        0.976,
        "(a)  highD   ·   Ours at action onset (0 s)",
        weight="bold",
        fontsize=11.5,
        va="center",
    )
    fig.legend(
        handles=[
            Patch(fc=LIGHT, ec=INK, label="Ego"),
            Patch(fc=BLUE, ec=INK, label="Tracking"),
            Patch(fc=ORANGE, ec=INK, label="Autonomous"),
        ],
        ncols=3,
        loc="center right",
        bbox_to_anchor=(0.998, 0.976),
        fontsize=10.5,
    )
    hero = fig.add_gridspec(1, 1, left=0.024, right=0.976, bottom=0.765, top=0.929)
    base = states["neutral"]
    road(
        fig.add_subplot(hero[0]), base[0], base[0, 0, 0], sizes, lanes, [], initial=True
    )
    frames = fig.add_gridspec(
        3, 4, left=LEFT, right=RIGHT, top=0.708, bottom=0.572, wspace=0.12, hspace=0.15
    )
    for a, frame in enumerate(FRAMES):
        for b, key in enumerate(ACTIONS):
            ax = fig.add_subplot(frames[a, b])
            road(
                ax,
                states[key][frame],
                base[frame, 0, 0],
                sizes,
                lanes,
                [i for i, (f, _) in starts[key].items() if f <= frame],
            )
            if a == 0:
                ax.set_title(
                    f"({'bcde'[b]})  {COLUMNS[b]}", weight="bold", fontsize=10.8, pad=6
                )
            if b == 0:
                ax.text(
                    -0.056,
                    0.5,
                    f"{t[frame]:.2f} s",
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=10,
                )
    fig.legend(
        handles=[
            Line2D([], [], lw=1.5, color=BLUE, label="Original ego lane"),
            Line2D([], [], lw=1.5, color=GRAY, ls="--", label="Right lane"),
            Line2D(
                [],
                [],
                lw=1.9,
                marker="o",
                mfc="white",
                ms=5,
                color=ORANGE,
                label="Handover to autonomy",
            ),
            Line2D([], [], lw=1, ls=":", color=GRAY, label="Ego"),
        ],
        ncols=4,
        loc="center",
        bbox_to_anchor=(0.53, 0.544),
        fontsize=10.0,
    )
    grid = fig.add_gridspec(
        1, 4, left=LEFT, right=RIGHT, top=0.514, bottom=0.277, wspace=0.12
    )
    for col, key in enumerate(ACTIONS):
        trajectories(
            fig.add_subplot(grid[col]),
            col,
            t,
            states[key],
            starts[key],
            key in collision,
        )
    fig.text(
        0.533,
        0.234,
        "Time since action onset (s)",
        va="center",
        ha="center",
        fontsize=10.5,
    )
    pair = fig.add_gridspec(
        1, 2, left=LEFT, right=RIGHT, bottom=0.064, top=0.17, wspace=0.28
    )
    negatives(fig.add_subplot(pair[0]), fig.add_subplot(pair[1]))
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
