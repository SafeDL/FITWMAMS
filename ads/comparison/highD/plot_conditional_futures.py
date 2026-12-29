"""Compare three highD futures from one start and coverage across all frozen starts."""

import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ads.comparison.highD.conditional_futures import DT, TRACKS, median_draws
from ads.comparison.quota_figures import _band_coverage
from ads.comparison.quota_knots import DRAWS, STARTS
from ads.comparison.quota_scale import OUTPUT, scales
from normalizing_flow.highD.constraints import KNOT_INDICES
from process_dataset.highD.plot_natural_tail import RISK_NAMES, SCORE, car
from process_dataset.shared.risk_bands import BANDS
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

DEST = FIGURES / "normalizing_flow/highD/highd_conditional_futures.png"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
GRAY, INK, ROAD = style.PAPER_MUTED, style.PAPER_INK, style.PAPER_GRID
TIMES = np.arange(KNOT_INDICES[-1] + 1) * DT
COLORS = (BLUE, ORANGE, ORANGE, GRAY, GRAY)
STYLES = ((BLUE, "-"), (INK, (0, (4, 2))), (ORANGE, "-"))


def load_cases():
    """Read the three archived examples in band order and check their physical identity."""
    data = pd.read_csv(TRACKS).sort_values(["slot", "time_s"])
    (origin,) = data.origin.unique()
    records = pd.read_csv(OUTPUT / f"highD_conditional_knots/{origin:03d}.csv").set_index("draw")
    cases = []
    assert len(data) == 3 * 5 * len(TIMES)
    for band, draw in zip(BANDS[:3], median_draws(records), strict=True):
        subset = data[data.draw == draw]
        assert (subset.evt == band).all()
        np.testing.assert_array_equal(subset.slot, np.repeat([0, 1, 2, 5, 6], len(TIMES)))
        np.testing.assert_allclose(subset.time_s, np.tile(TIMES, 5))
        size = subset.loc[subset.time_s.eq(0), ["length_m", "width_m"]].to_numpy()
        states = subset[["x_m", "y_m", "vx_mps", "vy_mps"]].to_numpy().reshape(5, -1, 4)
        score = subset.loc[subset.slot.eq(0), "running_score"].to_numpy()
        np.testing.assert_allclose(score[-1], records.at[draw, "risk"], rtol=0, atol=1e-6)
        targets = subset[["knot_dx_m", "knot_dy_m"]].to_numpy().reshape(5, -1, 2)
        np.testing.assert_allclose(
            states[1:, KNOT_INDICES, :2] - states[1:, :1, :2],
            targets[1:, KNOT_INDICES],
            rtol=0,
            atol=2e-5,
        )
        np.testing.assert_allclose(states[0, :, 0], TIMES * states[0, 0, 2], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(states[0, :, 1], 0)
        if cases:
            np.testing.assert_array_equal(size, cases[0][0])
            np.testing.assert_array_equal(states[:, 0], cases[0][1][:, 0])
        # Translate without turning or rescaling the road. The probe has fixed lateral position.
        states[:, :, :2] -= states[:1, :, :2].copy()
        cases.append((size, states, score))
    return cases


def _gap(ax, left, right):
    for x in (left, right):
        ax.plot([x, x], [1.1, 3.16], color=GRAY, lw=0.6, ls=(0, (2, 1.5)))
    ax.annotate(
        "",
        xy=(right, 2.94),
        xytext=(left, 2.94),
        arrowprops={
            "arrowstyle": "<->",
            "shrinkA": 0,
            "shrinkB": 0,
            "color": INK,
            "lw": 0.78,
            "mutation_scale": 7,
        },
    )
    ax.text(
        (left + right) / 2, 4.65, f"{right - left:.1f} m", ha="center", va="center", fontsize=10.5
    )


def _road(ax, case, index):
    sizes, states, score = case
    frame = -1 if index else 0
    ends = states[:, frame, :2]
    ax.set(xlim=(-28, 47), ylim=(-6.18, 6.18), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(-6, 6, color=ROAD, lw=0)
    for y in (-2, 2):
        ax.axhline(y, color="white", ls=(0, (8, 6)), lw=1.05)
    for j, (pos, size, fill) in enumerate(zip(ends, sizes, COLORS, strict=True)):
        if index and j:
            x, y = states[j, :, :2].T
            ax.plot(x, y, color=fill, lw=1.45)
            # Keep the complete path under the body. Draw symbols only where the
            # final car and the preceding symbol leave room. Panels e–g mark all knots.
            last = None
            for k in (0, *KNOT_INDICES[:-1]):
                point = states[j, k, :2]
                if (np.abs(point - pos) < size / 2 + 0.5).all():
                    continue
                if last is not None and np.linalg.norm(point - last) < 1:
                    continue
                ax.plot(
                    *point,
                    "s" if k and j > 2 else "o",
                    ms=4,
                    mew=0.55 if k else 1,
                    mfc=fill if k else "white",
                    mec="white" if k else fill,
                )
                last = point
        car(ax, pos, size, fill)
        if not index:
            side = -1 if j == 3 else 1
            ax.text(
                pos[0] + side * (size[0] / 2 + 0.85),
                pos[1],
                f"{states[j, 0, 2]:.1f}",
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=10.0,
            )
    _gap(ax, ends[2, 0] + sizes[2, 0] / 2, -sizes[0, 0] / 2)
    _gap(ax, sizes[0, 0] / 2, ends[1, 0] - sizes[1, 0] / 2)
    ax.text(45.6, 4, f"{TIMES[frame]:g} s", ha="right", va="center")
    if index:
        title = RISK_NAMES[index - 1]
        detail = f"{SCORE} = {score[-1]:.3f}"
    else:
        title, detail = "Shared start", "Speed (m/s)"
        ax.plot([23, 23, 33, 33], [3.35, 2.9, 2.9, 3.35], color=INK, lw=1)
        ax.text(28, 4.65, "10 m", ha="center", va="center")
        ax.annotate(
            "Driving direction",
            xy=(44, 0),
            xytext=(22, 0),
            va="center",
            arrowprops={"arrowstyle": "->", "lw": 1.0, "color": INK},
        )
    ax.text(
        -0.226,
        0.63,
        f"({'abcd'[index]})  {title}",
        transform=ax.transAxes,
        va="center",
        weight="bold",
        fontsize=10.8,
    )
    ax.text(-0.226, 0.34, detail, transform=ax.transAxes, va="center", fontsize=10.5)


def _motion(ax, case, index):
    _, states, _ = case
    ax.set(xlim=(0, 6), ylim=(-27, 46), xticks=[0, 2, 4, 6], yticks=[-20, 0, 20, 40])
    style.style_axes(ax, axis="y")
    title = ("Front gap widens", "Front gap narrows", "Both gaps narrow")[index]
    ax.set_title(f"({'efg'[index]})  {title}", weight="bold", loc="left", pad=6)
    ax.axhline(0, color=BLUE, lw=1.25)
    for j in (3, 4, 1, 2):
        y = states[j, :, 0]
        ax.plot(TIMES, y, color=COLORS[j], ls=(0, (3, 2)) if j > 2 else "-", lw=1.4)
        ax.plot(
            TIMES[list(KNOT_INDICES)],
            y[list(KNOT_INDICES)],
            "s" if j > 2 else "o",
            color=COLORS[j],
            mec="white",
            ms=5.3 if j > 2 else 4.2,
            mew=0.55,
            clip_on=False,
        )
    if index == 0:
        ax.set_ylabel("Offset from ego (m)")
    else:
        ax.tick_params(labelleft=False)
    if index == 1:
        ax.set_xlabel("Time (s)")


def _risk(ax, cases):
    cuts = scales("highD")["evt"][:2]
    ax.set_title("(h)  Risk across the three futures", loc="left", weight="bold", pad=7)
    ax.set(
        xlim=(0, 6),
        ylim=(0, 1.4),
        xlabel="Time (s)",
        ylabel="Running score",
        xticks=[0, 2, 4, 6],
        yticks=[0, 0.4, *cuts],
        yticklabels=["0", "0.4", *(f"{v:.3f}" for v in cuts)],
    )
    style.style_axes(ax, grid=False)
    for edge in cuts:
        ax.axhline(edge, lw=0.78, color=GRAY, ls=(0, (2, 2)))
    for (_, _, trace), (col, ls), name in zip(
        cases, STYLES, ("Lower", "Elevated", "Extreme"), strict=True
    ):
        ax.plot(TIMES, trace, color=col, lw=1.65, ls=ls)
        ax.text(6.13, trace[-1], name, color=col, va="center", fontsize=10.0)


def _coverage(ax, counts):
    ax.set_title("(i)  Coverage across 64 starts", loc="left", weight="bold", pad=7)
    ax.set(
        xlim=(1, DRAWS),
        ylim=(0, STARTS),
        xticks=[1, 8, 16, 24, 32],
        yticks=np.arange(0, STARTS + 1, 16),
        ylabel="Initial states",
        xlabel="Draws per initial state",
    )
    style.style_axes(ax, axis="y")
    for values, label, col, marker in zip(
        counts[1:], ["≥2 bands", "All 3 bands"], [BLUE, ORANGE], ["o", "s"], strict=True
    ):
        ax.step(
            np.arange(1, DRAWS + 1),
            values,
            where="post",
            lw=1.7,
            color=col,
            label=label,
            marker=marker,
            ms=4.4,
            mec="white",
            mew=0.6,
            markevery=[3, 7, 15, 31],
            clip_on=False,
        )
        ax.text(
            33,
            values[-1],
            f"{values[-1]}/{STARTS}",
            color=col,
            va="center",
            fontsize=10.5,
            weight="bold",
        )
    ax.legend(loc="upper left", ncols=2, borderaxespad=0.08, fontsize=10, columnspacing=1.2)


def draw():
    plt = style.manuscript_pyplot()
    cases = load_cases()
    summary = pd.read_csv(OUTPUT / "conditional_knots.csv").set_index(["domain", "method"])
    counts = _band_coverage("highD", summary)
    w, h = style.IEEE_DOUBLE_WIDTH, 8.24
    fig = plt.figure(figsize=(w, h), dpi=style.PAPER_FIGURE_DPI)
    roads = fig.add_gridspec(
        4, 1, left=1.36 / w, right=1 - 0.06 / w, bottom=1 - 4.23 / h, top=1 - 0.28 / h, hspace=0.065
    )
    for j, case in enumerate([cases[0], *cases]):
        _road(fig.add_subplot(roads[j, 0]), case, j)
    handles = [
        Patch(fc=BLUE, label="Ego (constant speed)"),
        Patch(fc=ORANGE, label="Same lane"),
        Patch(fc=GRAY, label="Right lane"),
        Line2D([], [], lw=1.3, marker="o", ms=4, mfc="white", color=INK, label="Path start"),
        tuple(Line2D([], [], lw=0, marker=marker, ms=4.2, color=INK) for marker in ("o", "s")),
    ]
    fig.legend(
        handles=handles,
        labels=[obj.get_label() for obj in handles[:-1]] + ["Sampled knots"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)},
        loc="upper center",
        ncols=5,
        bbox_to_anchor=(0.5, 1.005),
        fontsize=10.3,
        columnspacing=1.3,
    )
    middle = fig.add_gridspec(
        1, 3, left=0.51 / w, right=1 - 0.14 / w, top=1 - 4.58 / h, bottom=1 - 5.87 / h, wspace=0.12
    )
    for j, case in enumerate(cases):
        _motion(fig.add_subplot(middle[0, j]), case, j)
    bottom = fig.add_gridspec(
        1, 2, left=0.64 / w, right=1 - 0.5 / w, top=1 - 6.57 / h, bottom=0.46 / h, wspace=0.5
    )
    _risk(fig.add_subplot(bottom[0, 0]), cases)
    _coverage(fig.add_subplot(bottom[0, 1]), counts)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, DEST.stem)
    print(save_research_figure(fig, DEST))
    plt.close(fig)


if __name__ == "__main__":
    draw()
