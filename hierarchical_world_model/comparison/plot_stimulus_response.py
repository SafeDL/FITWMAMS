"""Compare highD interventions and collision proxies on the four frozen rosters."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from hierarchical_world_model.comparison.deepening_figures import (
    CMP,
    DOMAINS,
    FIG_DIR,
    FINAL_H1_ZH,
    FINAL_ZH,
    LITSIM_ZH,
    REPLAY_ZH,
    RESULTS,
)
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "highd_stimulus_response.png"
DATA = CMP / "four_pillars/pillar3_stepped_monotonicity.csv"
STIMULI = {"brake": [0, -1.5, -3, -4.5, -6], "lateral_cutin": [0, 0.4, 0.8, 1.2, 1.6]}
KEYS = ["domain", "stimulus_type", "mode", "level"]
BLUE, ORANGE, GRAY = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK, style.PAPER_MUTED
STYLES = {
    REPLAY_ZH: {
        "color": GRAY,
        "ls": ":",
        "marker": "^",
        "mfc": "white",
        "lw": 1.3,
        "ms": 5.3,
        "label": "Tracking",
    },
    LITSIM_ZH: {
        "color": ORANGE,
        "ls": "--",
        "marker": "s",
        "mfc": "white",
        "lw": 1.45,
        "ms": 5.3,
        "label": "LitSim-style",
    },
    FINAL_ZH: {
        "color": BLUE,
        "ls": "-",
        "marker": "o",
        "mfc": BLUE,
        "lw": 1.8,
        "ms": 4.9,
        "label": "Ours",
    },
}
LABELS = ("Braking command (m/s²)", "Lateral offset command (m)")


def verified_data():
    df = pd.read_csv(DATA).set_index(KEYS, verify_integrity=True)
    parts = [
        pd.read_csv(
            RESULTS / domain / "handover_deepening/four_pillars/pillar3_stepped.csv"
        )
        for domain in DOMAINS
    ]
    raw = pd.concat(parts).set_index(KEYS, verify_integrity=True)
    pd.testing.assert_frame_equal(df.sort_index(), raw.sort_index())
    expected = pd.MultiIndex.from_tuples(
        [
            (d, stim, mode, level)
            for d in DOMAINS
            for stim, levels in STIMULI.items()
            for mode in (*STYLES, FINAL_H1_ZH)
            for level in levels
        ],
        names=KEYS,
    )
    assert df.index.sort_values().equals(expected.sort_values())
    assert df.scenarios.eq(64).all()
    values = df.select_dtypes("number")
    assert np.isfinite(values).all().all()
    rates = values.filter(regex="rate")
    assert rates.ge(0).all().all() and rates.le(1).all().all()
    np.testing.assert_allclose(rates * 64, np.rint(rates * 64))
    zero = values.xs(0, level="level")
    pd.testing.assert_frame_equal(
        zero.xs("brake", level="stimulus_type").sort_index(),
        zero.xs("lateral_cutin", level="stimulus_type").sort_index(),
    )
    return df.sort_index()


def series(data, domain, stim, mode, metric):
    levels = STIMULI[stim]
    x = np.abs(levels)
    y = data.loc[(domain, stim, mode), metric].loc[levels].to_numpy()
    return x, y * 100 if "rate" in metric else y


def focus(ax, data, stim, row, col):
    metrics = ("handover_rate_hop1", "mean_max_decel_mps2", "min_clearance_m")
    titles = ("Direct handovers", "Peak deceleration", "Minimum clearance proxy")
    ylabels = ("Scenes (%)", "Mean peak (m/s²)", "Mean minimum (m)")
    metric = metrics[row]
    names = (LITSIM_ZH, FINAL_ZH) if row < 2 else tuple(STYLES)
    for method in names:
        x, y = series(data, "highD", stim, method, metric)
        ax.plot(x, y, **STYLES[method])
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.set_xlim(-x[-1] * 0.035, x[-1] * 1.035)
    if not col:
        ax.set_ylabel(ylabels[row])
    else:
        ax.tick_params(labelleft=False)
    letter = "abcdef"[2 * row + col]
    ax.set_title(
        f"({letter})  {titles[row]}", loc="left", weight="bold", fontsize=11, pad=6
    )
    style.style_axes(ax, grid=row == 1 or (row == 2 and col == 0), axis="y")
    if row == 0:
        ax.set(ylim=(0, 55), yticks=[0, 10, 20, 30, 40, 50])
        if col == 0:
            # Expand the near-tie using counts out of the same 64 scenarios.
            zoom = ax.inset_axes([0.23, 0.65, 0.51, 0.28])
            zoom.plot(x[:4], y[:4] * 64 / 100, **STYLES[FINAL_ZH])
            zoom.set(xlim=(-0.22, 4.72), ylim=(6.75, 8.25), yticks=[7, 8])
            zoom.set_xticks(x[:4], ["0", "1.5", "3", "4.5"])
            zoom.tick_params(labelsize=9.5, pad=1.5, length=2)
            zoom.set_ylabel("Scenes", fontsize=9.5, labelpad=2)
        for i in [4] if col == 0 else [0, 4]:
            ax.annotate(
                f"{round(y[i] * 64 / 100)}/64",
                (x[i], y[i]),
                xytext=(-1, 7) if i else (5, -2),
                textcoords="offset points",
                ha="right" if i else "left",
                va="bottom" if i else "top",
                fontsize=10.5,
                weight="bold",
                color=BLUE,
            )
    if row == 1:
        ax.set(ylim=(0.39, 1.82), yticks=[0.5, 1, 1.5])
    if row == 2:
        ax.set(ylim=(4.4, 8.26), yticks=[5, 6, 7, 8], xlabel=LABELS[col])
        if col == 1:
            zoom = ax.inset_axes([0.23, 0.52, 0.68, 0.445])
            for method in names:
                zx, zy = series(data, "highD", stim, method, metric)
                zoom.plot(zx, zy, **{**STYLES[method], "ms": 4.2, "lw": 1.25})
            zoom.set(xlim=(-0.06, 1.66), ylim=(4.80, 5.11), yticks=[4.85, 5.05])
            zoom.set_xticks([0, 0.8, 1.6], ["0", "0.8", "1.6"])
            zoom.tick_params(labelsize=9.5, pad=1, length=2)
            zoom.set_ylabel("m", fontsize=9.5, labelpad=1)


def collisions(fig, group, frame, col, stim):
    """Separate per-road series keep the highD zero line and the rounD residual visible."""
    grid = group.subgridspec(1, 4, wspace=0.19)
    for j, domain in enumerate(DOMAINS):
        ax = fig.add_subplot(grid[j])
        for method, line in STYLES.items():
            x, y = series(frame, domain, stim, method, "ghost_collision_rate")
            small = {**line, "lw": 1.05, "ms": 3.1 if method == FINAL_ZH else 5.4}
            ax.plot(x, y, **small)
        ax.set(xlim=(-0.1 * x[-1], x[-1] * 1.1), ylim=(-5, 60), yticks=[0, 25, 50])
        ax.set_xticks([0, x[-1]], ["0", f"{x[-1]:g}"])
        if j or col:
            ax.tick_params(labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Scenes (%)")
        style.style_axes(ax, axis="y")
        ax.set_title(domain, fontsize=10, weight="bold", pad=3)


def draw():
    frame = verified_data()
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, 8.52), dpi=style.PAPER_FIGURE_DPI
    )
    fig.text(
        0.014,
        0.976,
        "highD    ·    64 scenes per level",
        weight="bold",
        fontsize=11.5,
        va="center",
    )
    fig.legend(
        handles=[Line2D([], [], **setting) for setting in reversed(STYLES.values())],
        ncols=3,
        loc="center right",
        bbox_to_anchor=(0.998, 0.976),
        fontsize=10.5,
    )
    left, right, space = 0.092, 0.978, 0.143
    grid = fig.add_gridspec(
        3, 2, left=left, right=right, top=0.885, bottom=0.309, wspace=space, hspace=0.53
    )
    for col, stim in enumerate(STIMULI):
        for row in range(3):
            ax = fig.add_subplot(grid[row, col])
            focus(ax, frame, stim, row, col)
            if row == 0:
                fig.text(
                    ax.get_position().x0 + ax.get_position().width / 2,
                    0.94,
                    LABELS[col],
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=12,
                )
    bottom = fig.add_gridspec(
        1, 2, left=left, right=right, bottom=0.068, top=0.182, wspace=space
    )
    fig.text(
        left,
        0.232,
        "(g)  Collisions with vehicles still tracking   ·   64 scenes per dataset and level",
        fontsize=11,
        weight="bold",
        va="center",
    )
    for col, stim in enumerate(STIMULI):
        collisions(fig, bottom[col], frame, col, stim)
        box = bottom[col].get_position(fig)
        fig.text(
            (box.x0 + box.x1) / 2,
            0.015,
            LABELS[col],
            ha="center",
            va="center",
            fontsize=10.5,
        )
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
