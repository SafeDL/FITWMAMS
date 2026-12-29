"""Case reconstruction and archived window-level fidelity of highD traffic worlds."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator

from hierarchical_world_model.comparison.factual_preservation import (
    MODES,
    REPLAY,
    TIMES,
    measure,
    paired_windows,
)
from process_dataset.comparison.road_views import vehicle
from process_dataset.highD.plot_natural_tail import SCORE
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = (
    FIGURES
    / "hierarchical_world_model/conformal_handover/highd_factual_preservation.png"
)
INK, GRAY, ROAD = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
PALE = style.PAPER_BLUE_LIGHT
NAMES = ("Recorded", "Tracking", "Autonomous", "Ours")
COLORS = (INK, GRAY, ORANGE, BLUE)
XLIM = (-32, 30)
HEIGHT = 8.68


def gap(ax, left, right, y, *, recorded_edge=None):
    """Measure the longitudinal bumper gap at the displayed frame."""
    mid = (
        (min(right, recorded_edge) + left) / 2
        if recorded_edge is not None
        else (right + left) / 2
    )
    text = f"{right - left:.2f} m"
    half = 2.80 if right - left >= 10 else 2.40
    for tip, start in ((left + 0.12, mid - half), (right - 0.12, mid + half)):
        ax.annotate(
            "",
            xy=(tip, y),
            xytext=(start, y),
            arrowprops={
                "arrowstyle": "->",
                "shrinkA": 0,
                "shrinkB": 0,
                "lw": 0.85,
                "mutation_scale": 6,
                "color": INK,
            },
        )
    ax.text(mid, y, text, ha="center", va="center", fontsize=10.0, zorder=6)


def road(ax, j, observed, current, size, lanes, metrics):
    bottom, top = lanes[0, 0] - lanes[0, 1] / 2, lanes[-1, 0] + lanes[-1, 1] / 2
    ax.set(xlim=XLIM, ylim=(bottom, top), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(bottom, top, color=ROAD, lw=0)
    for center, width in lanes[:-1]:
        ax.axhline(center + width / 2, color="white", lw=1.05, ls=(0, (7, 5)))
    pos = current[:, :3].copy()
    pos[:, 0] -= current[0, 0]
    if j:
        for ref, dims in zip(observed[1:], size[1:], strict=True):
            corner = ref[:2] - [observed[0, 0], 0] - dims / 2
            ax.add_patch(
                Rectangle(
                    corner,
                    *dims,
                    angle=np.degrees(ref[2]),
                    rotation_point="center",
                    fill=False,
                    ec=INK,
                    lw=0.9,
                    ls=(0, (2.5, 1.5)),
                    zorder=2,
                )
            )
    for i, (pose, dims) in enumerate(zip(pos, size, strict=True)):
        vehicle(ax, pose, dims, PALE if not i else (GRAY if not j else COLORS[j]))
    y = lanes[-1, 0]
    gap(ax, pos[2, 0] + size[2, 0] / 2, -size[0, 0] / 2, y)
    recorded_edge = observed[1, 0] - observed[0, 0] - size[1, 0] / 2
    gap(ax, size[0, 0] / 2, pos[1, 0] - size[1, 0] / 2, y, recorded_edge=recorded_edge)
    ax.text(
        -0.245,
        0.73,
        f"({'abcd'[j]})  {NAMES[j]}",
        transform=ax.transAxes,
        weight="bold",
        fontsize=11,
        color=COLORS[j],
        va="center",
    )
    ax.text(
        -0.245,
        0.48,
        f"Window {SCORE} = {metrics.score.iloc[-1]:.3f}",
        transform=ax.transAxes,
        fontsize=10.5,
        va="center",
    )
    ax.text(
        -0.245,
        0.24,
        f"Risk peak at {TIMES[metrics.instant.idxmax()]:.2f} s",
        transform=ax.transAxes,
        va="center",
        fontsize=10.5,
    )
    if j == 0:
        ax.plot(
            [17, 17, 27, 27],
            [bottom + 1.77, bottom + 1.14, bottom + 1.14, bottom + 1.77],
            lw=1,
            color=INK,
        )
        ax.text(22, bottom + 2.67, "10 m", ha="center", va="center", fontsize=10)
        ax.annotate(
            "Driving direction",
            xy=(27, lanes[1, 0]),
            xytext=(9, lanes[1, 0]),
            va="center",
            arrowprops={"arrowstyle": "->", "color": INK, "lw": 1},
        )


def model_lines(ax, x, values, *, dots=13):
    """Draw coincident measured series without offsets or artificial separation."""
    for key, color, ls in [
        ("autonomous", ORANGE, "-"),
        ("neutral", BLUE, "-"),
        ("tracking", GRAY, "--"),
    ]:
        if key not in values:
            continue
        ax.plot(
            x,
            values[key],
            color=color,
            lw=1.65 if key != "tracking" else 1.0,
            ls=ls,
            marker="o" if key == "tracking" else None,
            markevery=(5, dots),
            mfc="white",
            mec=GRAY,
            ms=3.8,
            mew=0.92,
        )


def time_panels(error, risk, series, peak):
    for ax in (error, risk):
        ax.set(xlim=(0, 6), xticks=[0, 1, 2, 3, 4, 5, 6], xlabel="Time (s)")
        ax.axvline(TIMES[peak], lw=0.85, ls=":", color=GRAY)
        style.style_axes(ax, grid=ax is risk, axis="y")
    error.set(ylim=(-0.18, 6.1), yticks=[0, 2, 4, 6], ylabel="Mean error (m)")
    model_lines(error, TIMES, {k: series[k].error_m for k in MODES[1:]})
    zoom = error.inset_axes([0.16, 0.56, 0.34, 0.40])
    zoom.set(xlim=(0, 6), xticks=[0, 3, 6], ylim=(-1, 17), yticks=[0, 8, 16])
    zoom.tick_params(labelsize=9.5, pad=1, length=2)
    zoom.set_ylabel("cm", labelpad=1, fontsize=9.5)
    model_lines(
        zoom,
        TIMES,
        {k: series[k].error_m * 100 for k in ("neutral", "tracking")},
        dots=23,
    )
    risk.set(ylim=(0, 0.53), yticks=[0, 0.2, 0.4], ylabel="Instantaneous risk")
    risk.plot(TIMES, series["recorded"].instant, color=INK, ls=(0, (4, 2)), lw=1.55)
    model_lines(risk, TIMES, {k: series[k].instant for k in MODES[1:]})
    for key, color, marker in [
        ("recorded", INK, "D"),
        ("autonomous", ORANGE, "s"),
        ("neutral", BLUE, "o"),
    ]:
        i = series[key].instant.idxmax()
        risk.plot(
            TIMES[i],
            series[key].instant[i],
            marker=marker,
            ms=5.0,
            color=color,
            mec="white",
            mew=0.6,
            clip_on=False,
        )


def cohort_panels(cdf, cases, frame):
    cdf.set(
        xscale="log",
        xlim=(0.01, 22),
        ylim=(-2, 104),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Window ADE (m, log scale)",
        ylabel="Cumulative (%)",
    )
    cdf.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    cdf.xaxis.set_minor_locator(NullLocator())
    style.style_axes(cdf, grid=False)
    y = np.r_[np.linspace(0, 100, len(frame) + 1), 100]
    for k, color in [("autonomous", ORANGE), ("neutral", BLUE), ("tracking", GRAY)]:
        values = np.sort(frame[k])
        assert values[0] > 0.01 and values[-1] < 22
        cdf.step(
            np.r_[0.01, values, 22],
            y,
            where="post",
            color=color,
            lw=1.6 if k != "tracking" else 0.95,
            ls="--" if k == "tracking" else "-",
            marker="o" if k == "tracking" else None,
            mfc="white",
            ms=4,
            mew=0.95,
            markevery=(550, 1350) if k == "tracking" else None,
        )
    cdf.text(
        0.30, 0.67, "Mean ADE", transform=cdf.transAxes, weight="bold", fontsize=10
    )
    for key, color, y0 in [("neutral", BLUE, 0.54), ("autonomous", ORANGE, 0.37)]:
        cdf.plot(
            [0.28, 0.315, 0.35],
            [y0] * 3,
            color=color,
            lw=1.6,
            marker="o" if key == "neutral" else None,
            markevery=[1],
            ms=3.8,
            mfc="white",
            mec=GRAY,
            transform=cdf.transAxes,
        )
        cdf.text(
            0.37,
            y0,
            f"{frame[key].mean():.3f} m",
            transform=cdf.transAxes,
            va="center",
            weight="bold",
            color=color,
            fontsize=10.5,
        )
    changed = frame[frame.neutral != frame.tracking].sort_index()
    assert len(changed) == 5 and not changed["tail"].any()
    xs = np.arange(len(changed))
    for i, (label, col) in enumerate([("tracking", GRAY), ("neutral", BLUE)]):
        cases.bar(
            xs + (i - 0.5) * 0.35,
            changed[label],
            width=0.32,
            fc=PALE if not i else BLUE,
            ec=col,
            lw=0.75,
        )
    cases.set(
        ylim=(0, 0.41),
        yticks=[0, 0.2, 0.4],
        xlabel="Recording / ego ID",
        ylabel="Window ADE (m)",
    )
    cases.set_xticks(
        xs,
        [
            f"{int(row.recording)}/{int(key.split('_')[2])}"
            for key, row in changed.iterrows()
        ],
    )
    style.style_axes(cases, axis="y")
    cases.legend(
        ["Tracking", "Ours"],
        loc="upper right",
        bbox_to_anchor=(1.02, 1.08),
        fontsize=9.5,
        handlelength=1.2,
    )


def draw():
    frame = paired_windows()
    states, series, size, lanes, peak = measure(frame, pd.read_csv(REPLAY))
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, HEIGHT), dpi=style.PAPER_FIGURE_DPI
    )
    fig.text(
        0.013,
        0.978,
        f"highD   ·   Supplementary replay   ·   Snapshot at {TIMES[peak]:.2f} s",
        fontsize=11.5,
        va="center",
        weight="bold",
    )
    fig.legend(
        handles=[
            Patch(fc=PALE, ec=INK, label="Ego"),
            Patch(fc="none", ec=INK, ls="--", label="Recorded position"),
        ],
        ncols=2,
        loc="center right",
        bbox_to_anchor=(0.998, 0.978),
        fontsize=10.5,
    )
    rows = fig.add_gridspec(
        4, 1, left=0.207, right=0.992, top=0.956, bottom=0.441, hspace=0.055
    )
    for j, mode in enumerate(MODES):
        road(
            fig.add_subplot(rows[j]),
            j,
            states["recorded"][peak],
            states[mode][peak],
            size,
            lanes,
            series[mode],
        )
    fig.legend(
        handles=[
            Line2D([], [], color=INK, lw=1.5, ls="--", label="Recorded"),
            Line2D(
                [],
                [],
                color=GRAY,
                ls="--",
                lw=1,
                marker="o",
                ms=4,
                mfc="white",
                label="Tracking",
            ),
            Line2D([], [], color=ORANGE, lw=1.6, label="Autonomous"),
            Line2D([], [], color=BLUE, lw=1.6, label="Ours"),
            Line2D([], [], color=GRAY, lw=1, ls=":", label="Snapshot"),
        ],
        ncols=5,
        loc="center",
        bbox_to_anchor=(0.5, 0.42),
        fontsize=10.5,
        handlelength=1.65,
    )
    plots = fig.add_gridspec(
        2,
        2,
        left=0.088,
        right=0.976,
        top=0.369,
        bottom=0.059,
        wspace=0.305,
        hspace=0.83,
    )
    axes = [fig.add_subplot(slot) for slot in plots]
    for ax, title in zip(
        axes,
        [
            "(e)  Position error in the replay",
            "(f)  Risk peaks in the replay",
            f"(g)  {len(frame):,} windows, including {frame['tail'].sum()} tail cases",
            "(h)  ADE differs in 5 non-tail windows",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=6)
    time_panels(*axes[:2], series, peak)
    cohort_panels(*axes[2:], frame)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
