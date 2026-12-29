"""Natural highD risk distribution, tail calibration and observed interactions."""

import json

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import StrMethodFormatter

from process_dataset.shared.interaction_retention import straight_intrusion
from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.safety_envelope_risk import (
    smoothmax_axis,
    trajectory_safety_envelope_risk_trace,
)
from tools import plot_style as style
from tools.evt import GPDTailModel, empirical_survival
from tools.figure_paths import FIGURES, ROOT, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

DATA = ROOT / "results/evt/highD"
CACHE = ROOT / "natural_dataset/highD/prepared/sequence_cache"
FRAMES, FPS = 150, 25
OUTPUT = FIGURES / "evt/highD"
BLUE, SKY, PALE = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID, style.PAPER_BLUE_LIGHT
ORANGE, SAND = style.PAPER_ORANGE_DARK, style.PAPER_ORANGE_LIGHT
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
SCORE = r"$R_{\mathrm{SEI}}$"
RISK_NAMES = ("Lower risk", "Elevated risk", "Extreme risk")


def read_population():
    """Use all recordings for the event library, separate from held-out calibration."""
    windows = pd.read_csv(
        DATA / "natural_segments.csv",
        usecols=[
            "segment_id",
            "recording_id",
            "risk_trace_row",
            "peak_instant_risk",
            "event_risk",
            "window_start_frame",
            "window_end_frame",
            "peak_slot_name",
            "peak_instant_offset",
            "same_front_id",
            "peak_neighbor_id",
        ],
        float_precision="round_trip",
    )
    model = GPDTailModel.from_dict(json.loads((DATA / "evt_model.json").read_text()))
    scores = windows.event_risk.to_numpy()
    assert windows.segment_id.is_unique and windows.recording_id.nunique() == 60
    assert (windows.window_end_frame - windows.window_start_frame == FRAMES - 1).all()
    assert np.isfinite(scores).all() and (scores >= 0).all()
    np.testing.assert_allclose(np.sort(scores), model.calibration_values, rtol=0, atol=1e-14)
    tail = scores > model.u
    np.testing.assert_allclose(tail.mean(), model.exceedance_rate)
    ids = pd.read_csv(DATA / "manifests/evt_tail_all.csv", usecols=["event_id"]).event_id
    assert ids.is_unique and set(ids) == set(windows.loc[tail, "segment_id"])
    cuts = np.array([model.return_level(100), model.return_level(1000)])
    assert model.u < cuts[0] < cuts[1] < scores.max() <= 1.4
    np.testing.assert_allclose(model.survival(cuts), [0.01, 0.001])
    return windows, model, cuts


def export(fig, name, directory=OUTPUT):
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, name)
    print(save_research_figure(fig, directory / f"{name}.png"))


def overview(ax, scores, u, domain, recordings, end):
    pos = scores[scores > 0]
    counts = np.array([len(scores) - len(pos), (pos <= u).sum(), (pos > u).sum()])
    ax.set_title(
        f"(a)  Risk distribution in {domain}", loc="left", fontsize=11.5, fontweight="bold", pad=8
    )
    ax.set_title(
        f"{len(scores):,} six-second windows from {recordings} recordings",
        loc="right",
        fontsize=10.5,
    )
    n_bins = 20
    width = u / n_bins
    # Each interval is open on the left and closed on the right, including the one ending at u.
    edges = np.arange(1, int(np.ceil(scores.max() / width)) + 1) * width
    edges[n_bins - 1] = u
    freq = np.diff(np.r_[0, np.searchsorted(np.sort(pos), edges, side="right")])
    assert freq[n_bins:].sum() == counts[-1] and freq.sum() == len(pos)
    colors = np.where(edges > u, ORANGE, BLUE)
    ax.bar(edges - width / 2, freq, width=0.93 * width, color=colors, linewidth=0)
    ax.axvline(u, color=INK, ls=(0, (4, 2)), lw=1.0)
    if domain == "highD":
        ceiling, first, second = 2180, 1770, 1500
        ax.set_yticks([0, 500, 1000, 1500, 2000])
    else:
        ceiling = freq.max() * (1.95 if domain == "rounD" else 1.12)
        first, second = 0.85 * ceiling, 0.70 * ceiling
        ax.locator_params(axis="y", nbins=4)
    ax.text(u - 0.028, first, f"$u = {u:.3f}$", ha="right", va="center", fontsize=11)
    ax.text(u - 0.028, second, "POT threshold", ha="right", va="center")
    ax.set(ylabel="Positive scores per bin", ylim=(0, ceiling))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(False)
    # Composition at true scale, separate from the histogram of positive values.
    colors = [PALE, BLUE, ORANGE]
    x0 = 0.182 if domain == "exiD" else max(0.436, u / end + 0.012)
    circle = ax.inset_axes([x0, 0.309, min(0.158, 0.615 - x0), 0.67])
    circle.pie(
        counts,
        radius=1.20,
        startangle=90,
        counterclock=True,
        colors=colors,
        wedgeprops={"width": 0.45, "linewidth": 0.55, "edgecolor": "white"},
    )
    circle.text(
        0,
        0.0,
        "All\nwindows" if domain == "highD" else "All",
        ha="center",
        va="center",
        fontsize=9.8,
        linespacing=1.22,
    )
    for i, (label, n, color) in enumerate(
        zip(["at zero", "in $(0, u]$", "above $u$"], counts, colors, strict=True)
    ):
        level = 0.82 - i * 0.175
        ax.add_patch(
            Rectangle(
                (0.624, level - 0.04), 0.0178, 0.08, transform=ax.transAxes, fc=color, ec="none"
            )
        )
        ax.text(
            0.657,
            level,
            f"{n:,} {label}  ({n / len(scores):.2%})",
            va="center",
            transform=ax.transAxes,
            fontsize=10.5,
        )
    for samples, shade in ((pos[pos <= u], BLUE), (pos[pos > u], ORANGE)):
        ax.vlines(
            samples,
            -0.088,
            -0.024,
            transform=ax.get_xaxis_transform(),
            color=shade,
            lw=0.35,
            alpha=0.68,
            clip_on=False,
            rasterized=True,
        )
    ax.tick_params(axis="x", labelbottom=False, bottom=False)


def exceedance(ax, scores, model, cuts, end):
    """Plot P(R > x) with the all-window denominator and positive steps only."""
    ax.set_title(
        "(b)  Tail fit and risk bands", loc="left", fontsize=11.5, fontweight="bold", pad=8
    )
    x = np.unique(scores)
    # At the maximum the empirical survival reaches zero, outside the log scale.
    empirical = 100 * empirical_survival(scores, x[:-1])
    ax.stairs(empirical, x, baseline=None, lw=1.9, color=BLUE, label="Observed")
    grid = np.linspace(model.u, x[-1], 601)
    fitted = 100 * model.survival(grid)
    assert (fitted > 0).all() and (np.diff(fitted) < 0).all()
    # A thin white edge separates the near-coincident curves in grayscale.
    visible = fitted > (0.00023 if end == 1.4 else 0.00011)
    ax.plot(
        grid[visible],
        fitted[visible],
        lw=1.65,
        color=ORANGE,
        ls=(0, (4, 2.5)),
        label="POT–GPD fit",
        path_effects=[patheffects.withStroke(linewidth=2.40, foreground="white")],
    )
    ax.set_yscale("log")
    ax.set(
        ylim=(0.00023, 100) if end == 1.4 else (0.0001, 1100),
        xlabel=f"Window risk {SCORE}",
        ylabel="Exceedance probability (%)",
    )
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ticks = np.arange(0, end + 0.01, 0.2)
    ax.set_xticks(ticks, ["0", *(f"{v:.1f}" for v in ticks[1:])])
    ax.grid(False)
    ax.axvline(model.u, ymax=0.87, color=INK, ls=(0, (4, 2)), lw=1.0)
    ax.plot(model.u, model.exceedance_rate * 100, "o", color=INK, mec="white", mew=0.65, ms=5.2)
    ax.text(
        model.u + (0.046 if end > 1.4 else 0.021),
        62 if end > 1.4 else 8.4,
        f"{model.exceedance_rate:.2%} at $u$",
        color=INK,
        va="center",
    )
    for t, p in zip(cuts, (1.0, 0.1), strict=True):
        ax.hlines(p, 0, t, color=GRAY, ls=(0, (2, 2)), lw=0.7)
        ax.vlines(t, 0.00028, p, color=GRAY, ls=(0, (2, 2)), lw=0.7)
        ax.plot(t, p, "o", color=ORANGE, mec="white", mew=0.6, ms=5.7)
        ax.annotate(
            f"$z$({p:g}%) = {t:.3f}",
            xy=(t, p),
            xytext=(6, 5),
            textcoords="offset points",
            color=INK,
            fontsize=10.5,
        )

    ax.legend(loc="lower left", fontsize=10.5, handlelength=2.0, ncol=1)
    ax.set_title(f"Maximum observed score   {scores.max():.3f}", loc="right", fontsize=10.5)
    bands = np.r_[0, cuts, x[-1]]
    freq = np.diff(np.r_[0, np.searchsorted(np.sort(scores), bands[1:], side="right")])
    for i, (left, right, color, nwin) in enumerate(
        zip(bands[:-1], bands[1:], [GRID, PALE, BLUE], freq, strict=True)
    ):
        if end == 1.4:
            ax.axvspan(left, right, fc=color, ec="none", alpha=[0.15, 0.165, 0.11][i], zorder=-1)
        ax.axvspan(left, right, ymin=0.89, ymax=1.0, fc=color, ec="white", lw=0.65, zorder=0)
        ax.text(
            (left + right) / 2,
            0.944,
            (
                f"{RISK_NAMES[i]}  ({nwin:,})"
                if end == 1.4 or not i
                else f"{RISK_NAMES[i].split()[0]} {nwin:,}"
            ),
            ha="center",
            va="center",
            color="white" if i == 2 else INK,
            transform=ax.get_xaxis_transform(),
            fontsize=10.0 if end == 1.4 else 9.5,
        )


def risk_figure(windows, model, cuts, domain="highD"):
    plt = style.manuscript_pyplot()
    scores = windows.event_risk.to_numpy()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(style.IEEE_DOUBLE_WIDTH, 4.90),
        dpi=style.PAPER_FIGURE_DPI,
        sharex=True,
        height_ratios=(1, 1.34),
    )
    fig.subplots_adjust(left=0.107, right=0.977, top=0.933, bottom=0.113, hspace=0.344)
    try:
        end = 1.40 if domain == "highD" else 1.60
        overview(axes[0], scores, model.u, domain, windows.recording_id.nunique(), end)
        exceedance(axes[1], scores, model, cuts, end)
        axes[0].set_xlim(0, end)
        for ax in axes:
            style.style_axes(ax, grid=False)
        export(fig, f"{domain.lower()}_risk_tail", FIGURES / "evt" / domain)
    finally:
        plt.close(fig)


def cache(name):
    return np.load(CACHE / f"{name}.npy", mmap_mode="r")


def interactions(windows, u, cuts):
    """Find the lead vehicle at peak intrusion and select one real pair per tail band."""
    np.testing.assert_array_equal(cache("sequence_id"), windows.segment_id.values)
    high = windows.event_risk > u
    np.testing.assert_array_equal(cache("is_evt_tail"), high)
    front = windows[high & windows.peak_slot_name.eq("same_front")]
    assert (front.peak_neighbor_id == front.same_front_id).all()
    idx = front.index.to_numpy()
    assert (cache("ego_index")[idx] == 0).all()
    k = front.peak_instant_offset.to_numpy()
    assert ((0 <= k) & (k < FRAMES)).all()
    # The first 24 frames in the cache precede the six-second window.
    assert cache("agent_valid")[idx, k - FRAMES, :2].all()
    x = cache("agent_states")[idx, k - FRAMES, :2, 0].astype(float)
    lengths = cache("vehicle_dimensions")[idx, :2, 0].astype(float)
    # highD positions and lengths have centimetre precision. Remove float32 drift
    # before binning and break median-distance ties in original file order.
    gaps_cm = np.rint((x[:, 1] - x[:, 0] - lengths.sum(axis=1) / 2) * 100).astype(int)
    assert (gaps_cm > 0).all()
    band = np.searchsorted(cuts, front.event_risk, side="left")
    for i in range(3):
        select = np.flatnonzero(band == i)
        values = gaps_cm[select]
        j = select[np.argmin(abs(values - np.median(values)))]
        yield values / 100, front.iloc[j]


def risk_series(row, archived):
    """Recompute framewise intrusion and cross-check the entire archived score trace."""
    idx = row.name
    valid = cache("agent_valid")[idx, -FRAMES:]
    assert (valid == valid[0]).all()
    state = cache("agent_states")[idx, -FRAMES:, :, :4]
    # Straight roads use aligned axes. Insert zero yaw before vx and vy.
    pose = np.insert(state, 2, 0, axis=-1)
    size = cache("vehicle_dimensions")[idx]
    pairs = [
        straight_intrusion(pose[:, 0], pose[:, j], size[0], size[j])
        for j in np.flatnonzero(valid[0])[1:]
    ]
    instant = smoothmax_axis(np.stack(pairs), OPTIONS.pair_smooth_beta, axis=0)
    assert instant.argmax() == row.peak_instant_offset
    np.testing.assert_allclose(instant.max(), row.peak_instant_risk, atol=1e-6)
    score = trajectory_safety_envelope_risk_trace(instant, options=OPTIONS, dt_seconds=1 / FPS)
    ref = archived[row.risk_trace_row]
    np.testing.assert_allclose(score, ref, atol=1e-6, rtol=0)
    np.testing.assert_allclose(ref[-1], row.event_risk)
    return instant, ref


def time_course(ax, row, archived):
    instant, score = risk_series(row, archived)
    k = row.peak_instant_offset
    times = np.arange(FRAMES) / FPS
    ax.set(
        xlim=(0, 6),
        ylim=(0, 1.56),
        xticks=[0, 2, 4, 6],
        yticks=[0, 0.5, 1.0, 1.5],
        yticklabels=["0", "0.5", "1.0", "1.5"],
    )
    ax.vlines(times[k], 0, instant[k], color=GRAY, ls=(0, (2, 2)), lw=0.8)
    ax.text(0.34, 1.418, f"{SCORE} = {score[-1]:.3f}", fontsize=10.5, va="center")
    ax.fill_between(times, np.maximum.accumulate(instant), score, color=PALE, alpha=0.5, lw=0)
    ax.plot(times, score, color=BLUE, lw=1.6)
    ax.plot(times, instant, color=ORANGE, lw=1.42, ls=(0, (4, 1.8)))
    ax.plot(times[k], instant[k], "o", ms=5.5, color=ORANGE, mec="white", mew=0.6, clip_on=False)
    style.style_axes(ax, grid=False)


def car(ax, center, size, paint):
    x, y = center
    length, width = size
    body = FancyBboxPatch(
        (x - length / 2, y - width / 2),
        length,
        width,
        boxstyle="round,pad=0,rounding_size=0.43",
        fc=paint,
        ec=INK,
        lw=0.42,
        zorder=3,
    )
    ax.add_patch(body)

    def detail(vertices, color, side):
        coords = center + np.asarray(vertices) * size * [1, side]
        ax.add_patch(Polygon(coords, fc=color, lw=0, zorder=4))

    # Roof, glazing and lights are mirrored about the vehicle centreline.
    for side in (-1, 1):
        detail(
            [(-0.33, 0), (-0.33, 0.37), (-0.21, 0.44), (0.12, 0.44), (0.298, 0.33), (0.298, 0)],
            INK,
            side,
        )
        detail([(-0.23, 0), (-0.23, 0.29), (0.105, 0.29), (0.105, 0)], paint, side)
        detail([(-0.25, 0.30), (0.11, 0.30), (0.22, 0.42), (-0.29, 0.41)], paint, side)
        detail([(-0.19, 0.335), (-0.075, 0.335), (-0.075, 0.431), (-0.26, 0.414)], INK, side)
        detail([(-0.035, 0.335), (0.11, 0.335), (0.21, 0.421), (-0.035, 0.431)], INK, side)
        detail([(-0.469, 0.27), (-0.438, 0.38), (-0.416, 0.40), (-0.425, 0.22)], SAND, side)
        detail([(0.425, 0.22), (0.43, 0.424), (0.483, 0.323), (0.483, 0.22)], "white", side)


def snapshot(ax, row):
    """Draw the recorded pair in road coordinates with the ego front at x = 0."""
    idx = row.name
    state = cache("agent_states")[idx, row.peak_instant_offset - FRAMES, :2]
    size = cache("vehicle_dimensions")[idx, :2]
    lanes = cache("map_polylines")[idx, :, 0][:, [1, 4]]
    lanes = lanes[lanes[:, 1] > 0]
    y, width = lanes[np.argmin(abs(lanes[:, 0] - state[0, 1]))]
    centers = state[:, :2] - [state[0, 0] + size[0, 0] / 2, y]
    assert (abs(centers[:, 1]) < width / 2).all()
    ax.set(xlim=(-6.5, 19), ylim=(-4.55, 3.85), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(-4.55, width / 2 + 0.46, fc=GRID)
    ax.axhline(width / 2, color="white", lw=1.22)
    ax.axhline(-width / 2, color="white", lw=1.2, ls=(0, (8, 6)))
    for c, s, col in zip(centers, size, [BLUE, ORANGE], strict=True):
        car(ax, c, s, col)
    gap = centers[1, 0] - size[1, 0] / 2
    ax.annotate(
        "",
        xy=(0, -0.91),
        xytext=(gap, -0.91),
        arrowprops={
            "arrowstyle": "<->",
            "color": INK,
            "shrinkA": 0.2,
            "shrinkB": 0.2,
            "lw": 0.7,
            "mutation_scale": 8,
        },
    )
    ax.text(gap / 2, 0.61, f"{gap:.2f} m", ha="center", va="center", fontsize=10.0)
    for x, speed in zip(centers[:, 0], state[:, 2], strict=True):
        ax.text(
            np.clip(x, -2.19, 14.69),
            -3.23,
            f"{speed:.2f} m/s",
            va="center",
            ha="center",
            fontsize=9.5,
        )


def distribution(ax, values):
    counts, bins = np.histogram(values, bins=np.arange(33))
    share = 100 * counts / len(values)
    assert counts.sum() == len(values) and share.max() < 30
    ax.bar(bins[:-1] + 0.5, share, width=0.9, fc=SKY, ec="none")
    ax.set(xlim=(0, 32), xticks=[0, 10, 20, 30], ylim=(0, 30), yticks=[0, 10, 20, 30])
    m = np.median(values)
    ax.axvline(
        m,
        c=ORANGE,
        ls=(0, (3, 2)),
        lw=1.25,
        path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")],
    )
    ax.text(m + 3.4, 27.25, "Median", ha="left", va="top", color=INK, fontsize=10.5)
    ax.text(m + 3.4, 22.6, f"{m:.2f} m", ha="left", va="top", color=INK, fontsize=10.5)
    style.style_axes(ax, grid=False)


def gap_figure(windows, u, cuts):
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 5.0), dpi=style.PAPER_FIGURE_DPI)
    grid = fig.add_gridspec(
        5,
        3,
        left=0.089,
        right=0.978,
        top=0.884,
        bottom=0.112,
        wspace=0.245,
        hspace=0,
        height_ratios=[0.60, 0.53, 1.08, 0.53, 1.08],
    )
    axes = [[fig.add_subplot(grid[i, j]) for j in range(3)] for i in (0, 2, 4)]
    try:
        with np.load(DATA / "natural_risk_traces.npz") as bank:
            archived = bank["risk_trace"]
        # Only the above-threshold part of the lower risk band is shown here.
        limits = np.r_[u, cuts, windows.event_risk.max()]
        for i, (values, row) in enumerate(interactions(windows, u, cuts)):
            top, trace, hist = (group[i] for group in axes)
            snapshot(top, row)
            title = f"({'abc'[i]})  {RISK_NAMES[i]}"
            top.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=19)
            top.set_title(f"$n$ = {len(values):,}", loc="right", fontsize=10.5, pad=19)
            top.text(
                0.5,
                1.08,
                rf"{limits[i]:.3f} < {SCORE} $\leq$ {limits[i + 1]:.3f}",
                transform=top.transAxes,
                ha="center",
                va="bottom",
                fontsize=10.5,
            )
            time_course(trace, row, archived)
            distribution(hist, values)
        axes[1][0].set_ylabel("Risk score")
        axes[1][1].set_xlabel("Time in window (s)", labelpad=1.2)
        axes[2][0].set_ylabel("Windows (%)")
        axes[2][1].set_xlabel("Bumper-to-bumper gap at peak instantaneous risk (m)")
        fig.legend(
            handles=[
                Rectangle((0, 0), 1, 1, facecolor=BLUE, label="Ego"),
                Rectangle((0, 0), 1, 1, facecolor=ORANGE, label="Leader"),
                Line2D([0], [1], color=ORANGE, ls="--", label="Instantaneous risk"),
                Line2D([0], [1], color=BLUE, label="Running score"),
                Rectangle((0, 0), 1, 1, fc=PALE, alpha=0.5, label="Exposure"),
            ],
            loc="center",
            ncol=5,
            fontsize=10.5,
            bbox_to_anchor=(0.525, 0.709),
        )
        export(fig, "highd_tail_interactions")
    finally:
        plt.close(fig)


def main():
    windows, model, cuts = read_population()
    risk_figure(windows, model, cuts)
    gap_figure(windows, model.u, cuts)


if __name__ == "__main__":
    main()
