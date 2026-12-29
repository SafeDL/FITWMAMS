"""Show the search tree, matched physical snapshots and full-run risk marginals."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from ads.comparison.highD.search_lineage import (
    BUDGET,
    HZ,
    TRACKS,
    attempts,
    first_collision,
    measure,
)
from process_dataset.comparison.road_views import draw_path, vehicle
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIGURES / "ads/highD/highd_search_lineage.png"
BLUE, STEEL, LIGHT = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID, style.PAPER_BLUE_LIGHT
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
ORANGE = style.PAPER_ORANGE_DARK
LEFT, RIGHT = 0.088, 0.983
LINES = [(GRAY, (0, (1, 1.3))), (STEEL, (0, (5, 2))), (BLUE, "-"), (ORANGE, "-")]
ROLES = {0: BLUE, 1: GRAY, 3: GRAY, 5: ORANGE}


def heading(fig, x, y, text):
    fig.text(x, y, text, weight="bold", va="center", fontsize=11.5)


def tree(fig, family, chain, centers):
    """Use explicit routing for this seed, reading every edge from the parent log."""
    heading(fig, 0.016, 0.979, "(a)  highD CaRL    First collision from seed #25")
    assert len(family) == 14 and family.eligible.sum() == 13 and family.F.sum() == 1
    fig.text(
        0.984, 0.979, "12 safe runs, 1 rejection, 1 collision", ha="right", va="center"
    )
    ax = fig.add_axes([0, 0.819, 1, 0.14], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    positions = {
        98: (0.138, 0.66),
        114: (0.228, 0.66),
        130: (0.31, 0.85),
        139: (0.389, 0.85),
        155: (0.468, 0.85),
        171: (0.553, 0.85),
        141: (0.31, 0.48),
        157: (0.389, 0.48),
        173: (0.468, 0.48),
        180: (centers[2], 0.63),
    }
    positions.update({i: (x, 0.135) for x, i in zip(centers, chain, strict=True)})
    assert set(positions) == set(family.index)
    assert family.index[~family.eligible].tolist() == [173]
    assert family.at[chain[-1], "Q"] and family.at[chain[-1], "score"] == 1
    for i, parent in family.loc[
        family.parent_attempt.notna(), "parent_attempt"
    ].items():
        main = i in chain
        ax.annotate(
            "",
            xy=positions[i],
            xytext=positions[parent],
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.65 if main else 0.88,
                "color": BLUE if main else GRAY,
                "shrinkA": 36 if main else 11,
                "shrinkB": 36 if main else 11,
                "mutation_scale": 11 if main else 7,
            },
        )
    for i, (x, y) in positions.items():
        if i in chain:
            shade = ORANGE if family.at[i, "collision"] else BLUE
            ax.text(
                x,
                y,
                f"#{i}   ·   {family.at[i, 'score']:.3f}",
                color="white",
                ha="center",
                va="center",
                weight="bold",
                fontsize=10.8,
                bbox={"boxstyle": "round,pad=0.31", "fc": shade, "ec": "none"},
            )
        else:
            ax.text(x, y, str(i), color=GRAY, va="center", ha="center", fontsize=9.5)
            if not family.at[i, "eligible"]:
                ax.text(x + 0.026, y, "rejected", va="center", color=GRAY, fontsize=9.5)
    ax.text(
        0.98,
        0.82,
        "Main path     #attempt  ·  search score",
        ha="right",
        va="center",
        color=GRAY,
    )
    ax.text(0.98, 0.52, "1.000 = verified avoidable failure", ha="right", va="center")


def road(ax, case, frame, xmin, xmax):
    """The trailing paths use a fixed frame, translated once at the snapshot."""
    ax.set(xlim=(xmin, xmax), ylim=(-6, 6), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(-6, 6, fc=GRID, lw=0)
    for y in (-2, 2):
        ax.axhline(
            y,
            xmin=0.46
            if not frame and y == 2 and ax.get_subplotspec().colspan.start == 0
            else 0,
            ls=(0, (5, 4)),
            color="white",
            lw=0.85,
        )
    origin = case["pose"][0][frame, 0]
    for slot, pose in case["pose"].items():
        x, y, yaw = pose[frame]
        x -= origin
        if x > xmax:
            assert slot == 3 and frame > 0
            ax.text(
                15.8, 4.0, f"Left car  +{x:.1f} m", va="center", ha="right", color=GRAY
            )
            continue
        if frame:
            trail = pose[frame - 20 : frame + 1, :2] - [origin, 0]
            draw_path(ax, trail, lw=1.25, c=ROLES[slot])
            marks = trail[::5]
            ax.plot(*marks[marks[:, 0] > xmin].T, "o", ms=2.45, color=ROLES[slot])
        vehicle(ax, (x, y, yaw), case["size"][slot], ROLES[slot])
    if frame and 3 in case["pose"]:
        point = (case["pose"][0][frame, :2] + case["pose"][5][frame, :2]) / 2
        ax.add_patch(
            Circle(point - [origin, 0], 1.9, lw=1.15, fc="none", ec=ORANGE, zorder=6)
        )


def snapshots(fig, data, cases, grids):
    names = {
        "shared": "Seed scene",
        "scenario_uniform": "Vehicle sizes",
        "c0_base_latent": "Initial state",
        "joint": "Joint perturbation",
    }
    frame = int(data.at[list(cases)[-1], "ads_steps"])
    for r, (grid, tick, lo, hi) in enumerate(
        zip(grids, (0, frame), (-5, -10), (46, 17), strict=True)
    ):
        for col, (idx, case) in enumerate(cases.items()):
            ax = fig.add_subplot(grid[col])
            road(ax, case, tick, lo, hi)
            if not r:
                ax.set_title(
                    names[data.at[idx, "operator"]], fontsize=10.8, weight="bold", pad=5
                )
            if col == 0:
                ax.text(
                    -0.055,
                    0.5,
                    f"{tick / HZ:g} s",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10,
                )
                x = lo + 1.5
                scale = 5 if r else 10
                ax.plot([x, x, x + scale, x + scale], [5, 4, 4, 5], lw=0.85, c=INK)
                ax.text(
                    x + scale + 1.1,
                    4 if r else 3.35,
                    f"{scale} m",
                    va="center",
                    fontsize=9.5,
                )
            if r:
                ax.text(
                    0.5,
                    -0.207,
                    f"Input risk {data.at[idx, 'risk']:.3f}",
                    va="center",
                    ha="center",
                    transform=ax.transAxes,
                    fontsize=10.5,
                )
    heading(fig, 0.016, 0.795, "(b)  Closed-loop replays")
    fig.legend(
        handles=[
            Patch(fc=BLUE, label="Ego"),
            Patch(fc=ORANGE, label="Initially ahead on right"),
            Patch(fc=GRAY, label="Other vehicles"),
            Line2D([], [], c=INK, marker="o", ms=3, label="0.2 s intervals"),
        ],
        ncols=4,
        loc="center right",
        bbox_to_anchor=(0.999, 0.795),
        columnspacing=1.0,
    )


def motion(fig, cases):
    grid = fig.add_gridspec(
        1, 2, left=LEFT, right=RIGHT, top=0.481, bottom=0.324, wspace=0.28
    )
    lat, gap = [fig.add_subplot(cell) for cell in grid]
    lat.set(ylim=(-5.3, 2.1), yticks=[-4, -2, 0, 2], ylabel="Lateral position (m)")
    gap.set(ylim=(-1, 37), yticks=[0, 10, 20, 30], ylabel="Body clearance (m)")
    lat.axhspan(-5.3, -2, fc=style.PAPER_BG_NEUTRAL, lw=0)
    lat.axhline(-2, c=GRAY, ls=(0, (5, 3)), lw=0.78)
    lat.text(0.13, -3.31, "Right lane", color=GRAY, va="center")
    for axis, name in zip(
        (lat, gap),
        ("(c)  Ego path across lanes", "(d)  Clearance to right-side vehicle"),
        strict=True,
    ):
        style.style_axes(axis, grid=axis is lat, axis="y")
        if axis is gap:
            axis.hlines([0, 10, 30], 0, 6, lw=0.45, color=GRID, zorder=0)
        axis.set(xlim=(0, 6), xticks=np.arange(7))
        axis.set_title(name, loc="left", weight="bold", pad=7)
    for j, (idx, case) in enumerate(cases.items()):
        color, ls = LINES[j]
        for axis, y in [(lat, case["pose"][0][:, 1]), (gap, case["gap"])]:
            axis.plot(
                case["time"],
                y,
                c=color,
                ls=ls,
                lw=1.85 if j == 3 else 1.35,
                label=f"#{idx}",
            )
            if j == 3:
                axis.plot(
                    case["time"][-1],
                    y[-1],
                    "x",
                    ms=6.5,
                    mew=1.5,
                    c=ORANGE,
                    clip_on=False,
                )
    gap.annotate(
        "Collision\n5.36 s",
        xy=(5.36, 0),
        xytext=(4.72, 19),
        ha="center",
        color=ORANGE,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.85, "shrinkB": 5},
    )
    fig.legend(
        *lat.get_legend_handles_labels(),
        ncols=4,
        loc="center",
        bbox_to_anchor=(0.53, 0.538),
        fontsize=10.5,
    )
    fig.text(
        0.535, 0.278, "Simulation time (s)", ha="center", va="center", fontsize=10.5
    )


def budget_windows(data):
    """Assign each completed rollout to its ADS end step, before witness costs."""
    executed = data[data.eligible].copy()
    assert executed.world_valid_prefix.all() and executed.violation.eq(executed.F).all()
    end = executed.before + executed.ads_steps
    assert (
        end.between(1, BUDGET).all()
        and end[executed.F].eq(executed.loc[executed.F, "f_at"]).all()
    )
    return [group for _, group in executed.groupby((end - 1) // (BUDGET // 3))]


def distributions(fig, data):
    heading(fig, 0.016, 0.237, "(e)  All completed tests by simulation budget")
    fig.legend(
        handles=[
            Patch(fc=LIGHT, label="Safe"),
            Patch(fc=ORANGE, label="Collision or road departure"),
        ],
        loc="center right",
        bbox_to_anchor=(0.995, 0.237),
        ncols=2,
        fontsize=10.0,
    )
    grid = fig.add_gridspec(
        1, 3, left=LEFT, right=RIGHT, top=0.176, bottom=0.065, wspace=0.178
    )
    edges = np.linspace(0, 1.6, 17)
    for col, (cell, part) in enumerate(zip(grid, budget_windows(data), strict=True)):
        ax = fig.add_subplot(cell)
        style.style_axes(ax, axis="y")
        assert part.risk.between(edges[0], edges[-1]).all()
        base = np.zeros(len(edges) - 1)
        for flag, color in [(True, ORANGE), (False, LIGHT)]:
            share = (
                np.histogram(part.loc[part.F == flag, "risk"], edges)[0]
                * 100
                / len(part)
            )
            ax.bar(
                edges[:-1],
                share,
                np.diff(edges),
                bottom=base,
                align="edge",
                color=color,
                ec="white",
                lw=0.35,
            )
            base += share
        assert np.isclose(base.sum(), 100) and base.max() <= 30
        ax.set(
            xlim=(0, 1.6),
            xticks=[0, 0.4, 0.8, 1.2, 1.6],
            xticklabels=["0", "0.4", "0.8", "1.2", "1.6"],
            ylim=(0, 30),
            yticks=[0, 10, 20, 30],
        )
        start = col * 150
        ax.set_title(
            f"{start}–{start + 150}k steps   (n = {len(part)})",
            fontsize=10.2,
            weight="bold",
        )
        if col == 0:
            ax.set_ylabel("Tests (%)", labelpad=4)
        else:
            ax.tick_params(labelleft=False)
    fig.text(
        0.535,
        0.016,
        "Input risk before ADS execution",
        ha="center",
        va="center",
        fontsize=10.5,
    )


def draw():
    data = attempts()
    chain, family = first_collision(data)
    cases = measure(pd.read_csv(TRACKS), data)
    assert chain == [25, 148, 164, 291] and data.at[291, "ads_steps"] == 134
    assert np.isclose(cases[291]["gap"][-1], 0, atol=1e-5)
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 7.56), dpi=300)
    grids = [
        fig.add_gridspec(
            1, 4, left=LEFT, right=RIGHT, top=top, bottom=bottom, wspace=0.075
        )
        for top, bottom in [(0.738, 0.688), (0.680, 0.590)]
    ]
    centers = [
        cell.get_position(fig).x0 + cell.get_position(fig).width / 2
        for cell in grids[0]
    ]
    tree(fig, family, chain, centers)
    snapshots(fig, data, cases, grids)
    motion(fig, cases)
    distributions(fig, data)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
