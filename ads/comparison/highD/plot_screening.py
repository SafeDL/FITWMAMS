"""Continuous highD risk distributions from proposal through quota delivery."""

from itertools import pairwise

import numpy as np

from ads.comparison.highD.screening import PROFILES, deliveries, limits, read_proposals
from process_dataset.highD.plot_natural_tail import RISK_NAMES, SCORE
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

DEST = FIGURES / "ads/highD/highd_screening_quota.png"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
INK, GRAY = style.PAPER_INK, style.PAPER_MUTED
PALE = style.PAPER_BLUE_LIGHT
STYLES = ((ORANGE, (0, (5, 2))), (INK, (0, (1.4, 1.5))), (BLUE, "-"))
SIZE = 1200


def exceedance(sample, x):
    """Percentage with score strictly greater than x, including mass at zero."""
    scores = np.sort(np.asarray(sample))
    return (len(scores) - np.searchsorted(scores, x, side="right")) * (100.0 / len(scores))


def _risk_axis(ax, cuts, end):
    ticks = [0, 0.2, 0.4, 0.6, *cuts[:3], 1.6, end]
    labels = ["0", "0.2", "0.4", "0.6", *(f"{x:.3f}" for x in cuts[:3]), "1.6", f"{end:g}"]
    if cuts[2] > 1.42:
        del ticks[-2], labels[-2]
    ax.set(xlim=(0, end), xticks=ticks, xticklabels=labels)
    style.style_axes(ax, grid=False)
    ax.axvspan(cuts[2], end, color=style.PAPER_BG_NEUTRAL, lw=0, zorder=0)
    for edge in cuts[:3]:
        ax.axvline(edge, lw=0.8, color=GRAY, ls=(0, (3, 2)), zorder=2.5)


def _screen(ax, scored, cuts, end, domain="highD"):
    edges = np.linspace(0, end, round(end / 0.05) + 1)
    passed = scored[scored.admitted]
    rejected = scored[~scored.admitted]
    kept = np.histogram(passed.risk, edges)[0]
    lost = np.histogram(rejected.risk, edges)[0]
    assert kept.sum() == len(passed) and lost.sum() == len(rejected)
    ax.set_title(
        (
            f"(a)  Screening {len(scored):,} highD proposals"
            if domain == "highD"
            else f"(a)  {domain}   ·   Rejection (64 × 32 draws)"
        ),
        loc="left",
        weight="bold",
        pad=9,
    )
    ax.bar(
        edges[:-1],
        kept,
        width=0.05,
        align="edge",
        color=BLUE,
        ec="white",
        lw=0.4,
        label=f"Passed ({len(passed):,})",
    )
    ax.bar(
        edges[:-1],
        lost,
        width=0.05,
        align="edge",
        bottom=kept,
        color=style.PAPER_ORANGE_MID,
        ec="white",
        lw=0.4,
        label=f"Rejected ({len(rejected):,})",
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), borderaxespad=0, ncols=2, fontsize=10.3)
    ytop = np.ceil((kept + lost).max() / 100) * 100
    if domain == "highD":
        ax.set(ylim=(0, ytop), ylabel="Proposals per bin", yticks=np.arange(0, ytop + 1, 200))
    else:
        ax.set(ylim=(0, (kept + lost).max() * 1.52), ylabel="Draws per bin")
        ax.locator_params(axis="y", nbins=4)
    bands = np.searchsorted(cuts[:3], scored.risk, side="left")
    pts = [0, *cuts[:3], end]
    for i, name in enumerate((*RISK_NAMES, "Above observed max.")):
        frac = (~scored.admitted[bands == i]).mean()
        if domain != "highD":
            name = ["Lower", "Elevated", "Extreme", "Above max."][i]
        x = (pts[i] + pts[i + 1]) / 2
        ax.text(
            x,
            0.90,
            name,
            ha="center",
            va="center",
            fontsize=10.5,
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )
        ax.text(
            x,
            0.75,
            f"{frac:.1%} rejected" if domain == "highD" else f"{frac:.1%}",
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.get_xaxis_transform(),
        )


def _shift(ax, scored, cuts, end):
    passed = scored.loc[scored.admitted, "risk"]
    x = np.unique(np.r_[0, scored.risk, cuts[:3], end])
    delta = exceedance(passed, x) - exceedance(scored.risk, x)
    ax.set_title(
        "(b)  Change in exceedance probability after screening", loc="left", weight="bold", pad=8
    )
    ax.set_title(
        f"Mean risk  {scored.risk.mean():.3f} → {passed.mean():.3f}",
        loc="right",
        pad=8,
        fontsize=10.5,
    )
    ax.fill_between(x, 0, delta, step="post", color=PALE, lw=0)
    ax.step(x, delta, where="post", color=BLUE, lw=1.1)
    ax.set(
        ylabel="Change (pp)",
        ylim=(min(0, delta.min()), max(1.95, delta.max())),
        yticks=[0, 0.5, 1, 1.5],
    )
    for edge, pos in zip(cuts[:2], [(0.45, 1.65), (1.241, 1.65)], strict=True):
        before = exceedance(scored.risk, edge)
        after = exceedance(passed, edge)
        ax.plot(edge, after - before, "o", color=BLUE, mec="white", ms=5.6, mew=0.7, zorder=4)
        ax.annotate(
            f"{before:.1f}% → {after:.1f}%",
            xy=(edge, after - before),
            xytext=pos,
            fontsize=9.7,
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8, "shrinkA": 3, "shrinkB": 3},
        )


def _delivery(ax, groups, passed, cuts, end, size=SIZE):
    eligible = passed[passed <= cuts[2]]
    ax.set_title(f"(c)  Delivered risk ({size:,} per quota)", loc="left", weight="bold", pad=8)
    for sample, label, (color, ls) in zip(
        [eligible, *groups],
        [f"Eligible ({len(eligible):,})", *PROFILES],
        [(GRAY, "-"), *STYLES],
        strict=True,
    ):
        x = np.unique(np.r_[0, sample, end])
        ax.step(
            x,
            exceedance(sample, x),
            where="post",
            label=label,
            color=color,
            ls=ls,
            lw=1 if color == GRAY else 1.65,
        )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.01, 1.01),
        ncols=4,
        borderaxespad=0,
        columnspacing=0.95,
        fontsize=10,
    )
    shares = [exceedance(g, cuts[1]) for g in groups]
    for share, (color, _) in zip(shares, STYLES, strict=True):
        ax.plot(cuts[1], share, "o", color=color, mec="white", mew=0.7, ms=5.5, zorder=4)
    ax.text(0.084, 42, "Extreme-risk share", fontsize=10.5, weight="bold", va="center")
    ax.text(0.084, 26, " → ".join(f"{s:.1f}%" for s in shares), fontsize=10.5, va="center")
    ax.text(
        (cuts[2] + end) / 2,
        55,
        f"{len(passed) - len(eligible):,} passed but\nexceeded the\nobserved maximum"
        if size == SIZE
        else f"{len(passed) - len(eligible):,} above\nobserved max.",
        ha="center",
        va="center",
        fontsize=10.3,
        linespacing=1.25,
    )
    ax.set(
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
        ylabel="Exceedance (%)",
        xlabel=f"Input risk {SCORE}",
    )


def _means(left, right, groups, cuts, size=SIZE):
    means = np.array([g.mean() for g in groups])
    bound = (cuts[1] - cuts[0]) / 6
    gains = np.diff(means)
    assert np.all(gains >= bound)
    left.set_title("(d)  Mean risk by quota", loc="left", weight="bold", pad=7)
    right.set_title("(e)  Increases vs. theoretical bound", loc="left", weight="bold", pad=7)
    for ax in (left, right):
        style.style_axes(ax, grid=False)
    bars = left.bar(PROFILES, means, width=0.56, color=[ORANGE, GRAY, BLUE])
    left.bar_label(bars, fmt="%.3f", padding=3, fontsize=10.5)
    left.set(
        ylabel=f"Mean {SCORE}",
        ylim=(0, 1.29 if size == SIZE else 1.42),
        yticks=np.arange(0, 1.21, 0.3),
        xlabel="Quota (lower, elevated, extreme)",
    )
    transitions = [f"{a} → {b}" for a, b in pairwise(PROFILES)]
    bars = right.bar(
        [*transitions, "Lower bound"], [*gains, bound], width=0.56, color=[BLUE, BLUE, ORANGE]
    )
    right.bar_label(bars, fmt="%.3f", padding=3, fontsize=10.5)
    right.set(
        ylim=(0, 0.176 if size == SIZE else 0.15),
        yticks=[0, 0.04, 0.08, 0.12, 0.16],
        ylabel="Mean risk increase",
        xlabel=f"{size // 6} lower-risk cases replaced per step",
    )


def draw():
    plt = style.manuscript_pyplot()
    scored = read_proposals()
    if scored.risk.isna().any():
        raise ValueError("A complete proposal distribution requires scores for all references")
    cuts = limits()
    end = 1.8
    plan = deliveries()
    plan = plan[(plan.domain == "highD") & (plan["size"] == SIZE)]
    groups = [plan.loc[plan.profile == p, "risk"].to_numpy() for p in PROFILES]
    passed = scored.loc[scored.admitted, "risk"]
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 7.32), dpi=style.PAPER_FIGURE_DPI)
    grid = fig.add_gridspec(
        4,
        2,
        left=0.095,
        right=0.975,
        bottom=0.067,
        top=0.945,
        hspace=0.62,
        wspace=0.38,
        height_ratios=[1.31, 0.94, 1.21, 1.00],
    )
    a, b, c = [fig.add_subplot(grid[i, :]) for i in range(3)]
    for ax in (a, b, c):
        _risk_axis(ax, cuts, end)
    _screen(a, scored, cuts, end)
    _shift(b, scored, cuts, end)
    _delivery(c, groups, passed, cuts, end)
    _means(fig.add_subplot(grid[3, 0]), fig.add_subplot(grid[3, 1]), groups, cuts)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, DEST.stem)
    print(save_research_figure(fig, DEST))
    plt.close(fig)


if __name__ == "__main__":
    draw()
