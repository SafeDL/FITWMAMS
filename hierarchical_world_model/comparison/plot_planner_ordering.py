"""Show how the highD Diffusion Planner ordering depends on background traffic."""

from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import kendalltau, spearmanr

from hierarchical_world_model.comparison.deepening_figures import (
    CMP,
    DOMAINS,
    FIG_DIR,
    FINAL_ZH,
    LITSIM_ZH,
    REPLAY_ZH,
    RESULTS,
)
from tools import plot_style as style
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = FIG_DIR / "highd_planner_ordering.png"
DATA = CMP / "four_pillars"
AUTO = "全程自主背景交通"
WORLDS = (REPLAY_ZH, AUTO, LITSIM_ZH, FINAL_ZH)
LABELS = ("Tracking", "Autonomous", "LitSim-style", "Ours")
# Each pair has one fixed orientation, left minus right in the count panel.
VERSIONS = ("Base", "early", "recent", "conservative", "Continuation B")
FOCUS = ("Base", "recent")
INK, GRAY = style.PAPER_INK, style.PAPER_MUTED
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
SYMBOLS = {
    "Reversed": ("D", ORANGE),
    "Preserved": ("o", BLUE),
    "Tied": ("s", GRAY),
}


def verified_counts():
    """Reconcile the four frozen rosters, both endpoints and all pairwise ranks."""
    keys = ["domain", "group", "planner", "checkpoint", "world_mode"]
    outcomes = pd.read_csv(DATA / "pillar4_planner_outcomes.csv")
    raw = []
    for domain in DOMAINS:
        group = "diffusion_planner" if domain == "highD" else domain
        path = RESULTS / domain / "handover_deepening/four_pillars"
        raw.append(pd.read_csv(path / f"{group}_pillar4.csv"))
    pd.testing.assert_frame_equal(
        outcomes.set_index(keys, verify_integrity=True).sort_index(),
        pd.concat(raw).set_index(keys, verify_integrity=True).sort_index(),
    )
    assert outcomes.scenarios.eq(256).all()
    for metric, count in [
        ("violation", "violations"),
        ("collision", "collisions"),
        ("offroad", "offroad"),
    ]:
        assert outcomes[count].between(0, 256).all()
        np.testing.assert_allclose(outcomes[f"{metric}_rate"] * 256, outcomes[count])
    assert outcomes.violations.between(
        outcomes[["collisions", "offroad"]].max(axis=1),
        outcomes.collisions + outcomes.offroad,
    ).all()
    ranks = pd.read_csv(DATA / "pillar4_ranking_consistency.csv").set_index(
        ["domain", "mode_a", "mode_b"], verify_integrity=True
    )
    assert len(ranks) == len(DOMAINS) * 6
    for domain, frame in outcomes.groupby("domain"):
        for metric, column in [
            ("violation", "violations"),
            ("collision", "collisions"),
        ]:
            matrix = frame.pivot(
                index="checkpoint", columns="world_mode", values=column
            )
            assert set(matrix.columns) == set(WORLDS) and matrix.notna().all().all()
            for first, second in combinations(WORLDS, 2):
                row = ranks.loc[(domain, first, second)]
                assert len(matrix) == row.checkpoints
                x, y = matrix[first], matrix[second]
                np.testing.assert_allclose(
                    [kendalltau(x, y).statistic, spearmanr(x, y).statistic],
                    [row[f"kendall_tau_{metric}"], row[f"spearman_rho_{metric}"]],
                )
    high = outcomes.loc[outcomes.domain == "highD"]
    assert high.planner.eq("Diffusion Planner").all() and high.offroad.eq(0).all()
    assert set(high.checkpoint) == set(VERSIONS)
    return high.pivot(
        index="checkpoint", columns="world_mode", values="violations"
    ).loc[list(VERSIONS), list(WORLDS)]


def contrasts(counts):
    pairs = pd.MultiIndex.from_tuples(
        list(combinations(counts.index, 2)), names=["left", "right"]
    )
    delta = np.array([counts.loc[left] - counts.loc[right] for left, right in pairs])
    return pd.DataFrame(delta, index=pairs, columns=counts.columns)


def ordering(x, y):
    """Classify a tie on either axis separately from strict comparisons."""
    return np.select([x * y < 0, x * y > 0], ["Reversed", "Preserved"], default="Tied")


def count_panel(ax, counts):
    centers = np.arange(len(counts))
    colors = (INK, style.PAPER_ORANGE_MID, style.PAPER_BG_NEUTRAL, BLUE)
    for j, (world, label, color) in enumerate(zip(WORLDS, LABELS, colors)):
        bars = ax.bar(
            centers + (j - 1.5) * 0.195,
            counts[world],
            width=0.172,
            label=label,
            color=color,
            linewidth=0.85,
            edgecolor=style.PAPER_BLUE_MID if j == 2 else color,
        )
        ax.bar_label(
            bars,
            labels=[
                str(n) if name in FOCUS else "" for name, n in counts[world].items()
            ],
            fontsize=10,
            padding=2,
            color=INK,
        )
    ax.set(xlim=(-0.5, 4.5), ylim=(0, 100), yticks=np.arange(0, 100, 20))
    ax.set_xticks(centers, counts.index, fontsize=10.5)
    ax.set_ylabel("Violating scenes")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.54, 1.04), fontsize=10.5)
    style.style_axes(ax, grid=False)


def quadrant(ax, counts, delta, col):
    mode = WORLDS[col]
    x, y = delta[REPLAY_ZH], delta[mode]
    state = ordering(x, y)
    for lo, hi, low, high in [(-68, 0, 0.5, 1), (0, 68, 0, 0.5)]:
        ax.axvspan(
            lo,
            hi,
            ymin=low,
            ymax=high,
            color=style.PAPER_ORANGE_LIGHT,
            alpha=0.32,
            lw=0,
        )
    ax.axhline(0, lw=0.85, color=GRAY)
    ax.axvline(0, lw=0.85, color=GRAY)
    for outcome, (marker, color) in SYMBOLS.items():
        take = state == outcome
        ax.scatter(
            x[take],
            y[take],
            s=29 if outcome == "Reversed" else 36,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
    ax.scatter(
        x.loc[FOCUS],
        y.loc[FOCUS],
        s=135,
        facecolor="none",
        edgecolor=INK,
        linewidth=1.0,
        zorder=4,
    )
    dx, dy = x.loc[FOCUS], y.loc[FOCUS]
    pair_label = ", ".join(f"{n:+d}" if n else "0" for n in (dx, dy))
    ax.annotate(
        f"({pair_label})".replace("-", "−"),
        xy=(dx, dy),
        xytext=(-8, {AUTO: 0, LITSIM_ZH: 3.5, FINAL_ZH: 9}[mode]),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9.5,
        weight="bold",
    )
    ax.set(
        xlim=(-68, 68),
        ylim=(-40, 40),
        xticks=[-60, -30, 0, 30, 60],
        yticks=[-30, -15, 0, 15, 30],
    )
    if col == 1:
        ax.set_ylabel("Difference in violations")
    else:
        ax.tick_params(left=False, labelleft=False)
    style.style_axes(ax, grid=False)
    tau = kendalltau(counts[REPLAY_ZH], counts[mode]).statistic
    ax.set_title(
        f"({'bcd'[col - 1]})  {LABELS[col]}", weight="bold", fontsize=11.5, pad=21
    )
    ax.text(
        0.5,
        1.045,
        f"{np.sum(state == 'Reversed')}/{len(x)} reversed  ·  Kendall τ = {tau:+.2f}".replace(
            "-", "−"
        ),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
    )


def draw():
    counts = verified_counts()
    delta = contrasts(counts)
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, 5.55), dpi=style.PAPER_FIGURE_DPI
    )
    left, right = 0.09, 0.976
    grid = fig.add_gridspec(
        2,
        3,
        left=left,
        right=right,
        top=0.917,
        bottom=0.121,
        hspace=0.68,
        wspace=0.085,
        height_ratios=(1, 1.15),
    )
    fig.text(
        left,
        0.962,
        "(a)  highD   ·   Diffusion Planner",
        weight="bold",
        va="center",
        fontsize=11.5,
    )
    fig.text(
        right,
        0.962,
        "256 matched scenes   ·   All violations were collisions",
        ha="right",
        va="center",
        fontsize=10.5,
    )
    count_panel(fig.add_subplot(grid[0, :]), counts)
    handles = [
        Line2D([], [], ls="none", marker=m, color=c, label=k, ms=6)
        for k, (m, c) in SYMBOLS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="none",
            color=INK,
            ms=10,
            label="Base − recent",
        )
    )
    fig.legend(
        handles=handles,
        loc="center",
        ncols=4,
        bbox_to_anchor=(0.53, 0.555),
        fontsize=10.5,
    )
    for col in range(1, 4):
        quadrant(fig.add_subplot(grid[1, col - 1]), counts, delta, col)
    fig.text(
        0.53,
        0.034,
        "Difference in violations under tracking   (left version minus right in panel a)",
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
