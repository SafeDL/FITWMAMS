"""Observed peak interaction within the slots used to fit each non-straight tail prior."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from normalizing_flow.shared.curved_consistency import DOMAINS, populations, recording
from process_dataset.comparison.plot_evt import population
from process_dataset.comparison.road_views import (
    TIMES,
    risk_series,
    road,
    road_graph,
    vehicle,
)
from process_dataset.highD.plot_natural_tail import (
    BLUE,
    GRAY,
    ORANGE,
    PALE,
    RISK_NAMES,
    SCORE,
    export,
)
from tools import plot_style as style
from tools.figure_paths import FIGURES


def interactions(domain):
    rows = populations(domain)
    tail = rows[rows.tail_eligible]
    ring = domain == "rounD"
    for number, group in tail.groupby("recording_id", sort=False):
        with recording(domain, number) as data:
            idx = group.slot_index.to_numpy(int)
            states = data["states" if ring else "state"][idx, :, -150:, :5]
            sizes = data["size"][idx]
            if ring:
                active = data["observed"][idx, :, -150:]
            else:
                interval = data["activity"][idx]
                active = (interval[:, :, :1] <= np.arange(150)) & (
                    np.arange(150) <= interval[:, :, 1:]
                )
        for i, row in enumerate(group.itertuples()):
            n = row.slot_count
            state, size, mask = states[i, :n], sizes[i, :n], active[i, :n]
            # The archived roundabout score includes zero traces for unrepresented neighbors.
            omitted = int(row.visible_neighbors - n + 1) if ring else 0
            instant, score, traces = risk_series(state, size, mask, omitted=omitted)
            np.testing.assert_allclose(score[-1], row.slot_risk, atol=1e-5, rtol=0)
            k = int(instant.argmax())
            j = int(traces[:, k].argmax()) + 1
            separation = np.linalg.norm(state[0, k, :2] - state[j, k, :2])
            yield (
                separation,
                row,
                state[:, k, :3].copy(),
                size.copy(),
                mask[:, k].copy(),
                j,
                instant,
                score,
            )


def draw(domain):
    _, _, cuts = population(domain)
    groups = [[], [], []]
    for item in interactions(domain):
        groups[np.searchsorted(cuts, item[1].slot_risk)].append(item)
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 6.05))
    grid = fig.add_gridspec(
        3,
        3,
        left=0.091,
        right=0.976,
        top=0.90,
        bottom=0.087,
        hspace=0.57,
        wspace=0.24,
        height_ratios=[1.34, 1, 1],
    )
    axes = [[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(3)]
    end = max(10 * np.ceil(max(r[0] for r in group) / 10) for group in groups)
    edges = np.linspace(0, end, 31)
    for i, group in enumerate(groups):
        values = np.asarray([r[0] for r in group])
        median = np.median(values)
        distance, row, pose, size, active, j, instant, score = group[
            np.argmin(abs(values - median))
        ]
        print(domain, i, len(group), median, row.recording_id, row.slot_index, score[-1])
        top, trace, hist = (axes[k][i] for k in range(3))
        graph = road_graph(domain, recording=int(row.recording_id))
        center = (pose[0, :2] + pose[j, :2]) / 2
        bounds = top.get_position()
        road(
            top,
            graph,
            center,
            54,
            54 * bounds.height * fig.get_figheight() / (bounds.width * fig.get_figwidth()),
        )
        top.plot(*pose[[0, j], :2].T, ls=(0, (2, 2)), color=style.PAPER_INK, lw=1.05, zorder=2)
        for k in np.flatnonzero(active):
            vehicle(top, pose[k], size[k], BLUE if k == 0 else ORANGE if k == j else GRAY)
        top.set_title(
            f"({'abc'[i]})  {RISK_NAMES[i]}", loc="left", weight="bold", pad=18, fontsize=10.7
        )
        top.set_title(f"n = {len(group):,}", loc="right", pad=18, fontsize=9.5)
        peak = int(instant.argmax())
        top.text(
            0.5,
            1.033,
            f"Peak at {TIMES[peak]:.2f} s  ·  {distance:.1f} m",
            ha="center",
            transform=top.transAxes,
        )
        trace.set(xlim=(0, 6), ylim=(0, 1.65), xticks=[0, 2, 4, 6], yticks=[0, 0.5, 1, 1.5])
        trace.fill_between(TIMES, np.maximum.accumulate(instant), score, color=PALE, lw=0)
        trace.plot(TIMES, instant, color=ORANGE, ls="--", lw=1.35)
        trace.plot(TIMES, score, color=BLUE, lw=1.55)
        trace.plot(
            TIMES[peak],
            instant[peak],
            "o",
            color=ORANGE,
            mec="white",
            mew=0.55,
            ms=5,
            clip_on=False,
        )
        trace.text(
            0.05, 0.86, f"{SCORE} = {row.slot_risk:.3f}", transform=trace.transAxes, fontsize=10
        )
        freq = np.histogram(values, edges)[0] * (100 / len(values))
        assert np.isclose(freq.sum(), 100)
        hist.bar(edges[:-1], freq, align="edge", width=0.94 * np.diff(edges), color=BLUE, lw=0)
        hist.axvline(median, color=ORANGE, ls="--", lw=1.35)
        hist.set_title(f"Median  {median:.1f} m", fontsize=10.5, color=ORANGE, pad=4)
        hist.set(xlim=(0, end), xticks=np.arange(0, end + 1, 10 if end == 50 else end / 3))
        for ax in (trace, hist):
            style.style_axes(ax, grid=False)
            if i:
                ax.tick_params(labelleft=False)
    upper = max(ax.get_ylim()[1] for ax in axes[2])
    for ax in axes[2]:
        ax.set_ylim(0, upper)
        ax.locator_params(axis="y", nbins=4)
    axes[1][0].set_ylabel("Risk score")
    axes[1][1].set_xlabel("Time in window (s)", labelpad=1.2)
    axes[2][0].set_ylabel("Windows (%)")
    axes[2][1].set_xlabel(f"{domain}   ·   Center distance at peak intrusion (m)")
    fig.legend(
        handles=[
            Patch(fc=BLUE, label="Ego"),
            Patch(fc=ORANGE, label="Peak partner"),
            Patch(fc=GRAY, label="Other"),
            Line2D([], [], color=ORANGE, ls="--", label="Instantaneous"),
            Line2D([], [], color=BLUE, label="Running score"),
            Patch(fc=PALE, label="Exposure"),
        ],
        loc="center",
        ncol=6,
        columnspacing=1.15,
        handlelength=1.45,
        handletextpad=0.42,
        bbox_to_anchor=(0.525, 0.58),
    )
    export(fig, f"{domain.lower()}_tail_interactions", FIGURES / "evt" / domain)
    plt.close(fig)


if __name__ == "__main__":
    for dataset in DOMAINS:
        draw(dataset)
