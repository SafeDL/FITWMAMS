"""Screening on all conditional draws and delivery from the separate quota pool."""

import numpy as np
import pandas as pd

from ads.comparison.highD.plot_screening import (
    BLUE,
    GRAY,
    PALE,
    _delivery,
    _means,
    _risk_axis,
    _screen,
    exceedance,
)
from ads.comparison.highD.screening import PROFILES, deliveries, frozen_table
from ads.comparison.quota_knots import DRAWS, STARTS, read_draws
from ads.comparison.quota_scale import OUTPUT, scales
from ads.comparison.risk_exposure import QUOTA_SIZE
from tools import plot_style as style
from tools.dataset_paths import CROSS_DATASETS
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment


def evidence(domain):
    cuts = scales(domain)["evt"]
    draws = read_draws(domain)
    counts = pd.read_csv(OUTPUT / "conditional_knots.csv").set_index(["domain", "method"])
    assert len(draws) == DRAWS * STARTS and np.isfinite(draws.risk).all()
    assert draws.admitted.sum() == counts.at[(domain, "evt"), "admitted"]
    plan = deliveries()
    plan = plan[(plan.domain == domain) & (plan["size"] == QUOTA_SIZE)]
    groups = [plan.loc[plan.profile == p, "risk"].to_numpy() for p in PROFILES]
    pool = frozen_table("quota_pool.csv")
    passed = pool.loc[pool.domain == domain, "risk"]
    ledger = frozen_table("quota_admission.csv")
    assert ledger.loc[ledger.domain == domain, "admitted"].sum() == len(passed) == 7500
    report = pd.read_csv(OUTPUT / "quota_comparison.csv")
    ref = (
        report.loc[
            (report.domain == domain) & (report.method == "evt") & (report["size"] == QUOTA_SIZE)
        ]
        .set_index("profile")
        .loc[list(PROFILES)]
    )
    assert ref.shortfall.eq(0).all() and all(len(g) == QUOTA_SIZE for g in groups)
    np.testing.assert_allclose(ref.mean_risk, [g.mean() for g in groups], atol=1e-14, rtol=0)
    np.testing.assert_allclose(ref.lower_bound.iloc[1:], (cuts[1] - cuts[0]) / 6)
    return draws, cuts, passed, groups


def shift(ax, draws, cuts, end):
    kept = draws.loc[draws.admitted, "risk"]
    x = np.unique(np.r_[0, draws.risk, cuts[:3], end])
    diff = exceedance(kept, x) - exceedance(draws.risk, x)
    ax.set_title("(b)  Exceedance after minus before screening", loc="left", weight="bold", pad=8)
    ax.set_title(
        f"Mean risk   {draws.risk.mean():.3f} → {kept.mean():.3f}",
        loc="right",
        pad=8,
        fontsize=10.5,
    )
    ax.axhline(0, lw=0.7, color=GRAY)
    ax.fill_between(x, 0, diff, step="post", color=PALE, lw=0)
    ax.step(x, diff, where="post", color=BLUE, lw=1.1)
    ax.set(ylabel="Change (pp)", ylim=(-10, 7.5), yticks=[-10, -5, 0, 5])
    for edge, pos in zip(cuts[:2], [0.43, (cuts[1] + cuts[2]) / 2], strict=True):
        before, after = exceedance(draws.risk, edge), exceedance(kept, edge)
        ax.plot(edge, after - before, "o", color=BLUE, mec="white", ms=5.6, mew=0.7, zorder=4)
        ax.annotate(
            f"{before:.1f}% → {after:.1f}%",
            xy=(edge, after - before),
            xytext=(pos, 5.85),
            fontsize=10,
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8, "shrinkA": 3, "shrinkB": 3},
        )


def draw(domain):
    draws, cuts, passed, groups = evidence(domain)
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 7.76), dpi=style.PAPER_FIGURE_DPI)
    top = fig.add_gridspec(
        2, 1, left=0.094, right=0.975, bottom=0.565, top=0.94, height_ratios=(1.3, 1), hspace=0.55
    )
    low = fig.add_gridspec(
        2,
        2,
        left=0.094,
        right=0.975,
        bottom=0.066,
        top=0.429,
        height_ratios=(1.29, 1),
        wspace=0.38,
        hspace=0.7,
    )
    a, b, c = fig.add_subplot(top[0]), fig.add_subplot(top[1]), fig.add_subplot(low[0, :])
    for ax in (a, b, c):
        _risk_axis(ax, cuts, 1.8)
    _screen(a, draws, cuts, 1.8, domain)
    shift(b, draws, cuts, 1.8)
    fig.text(
        0.094,
        0.498,
        f"Independent quota pool   ·   {len(passed):,} admitted scenarios",
        color=BLUE,
        weight="bold",
        fontsize=11.5,
    )
    fig.add_artist(
        plt.Line2D([0.094, 0.975], [0.486, 0.486], transform=fig.transFigure, lw=1, color=PALE)
    )
    _delivery(c, groups, passed, cuts, 1.8, QUOTA_SIZE)
    _means(fig.add_subplot(low[1, 0]), fig.add_subplot(low[1, 1]), groups, cuts, QUOTA_SIZE)
    stem = f"{domain.lower()}_screening_quota"
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, stem)
    print(save_research_figure(fig, FIGURES / "ads" / domain / f"{stem}.png"))
    plt.close(fig)


if __name__ == "__main__":
    for dataset in CROSS_DATASETS:
        draw(dataset)
