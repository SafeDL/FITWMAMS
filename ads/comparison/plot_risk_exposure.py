"""Violations by input risk band and by the risk mix of delivered scenarios."""

import numpy as np
import pandas as pd

from ads.comparison import risk_exposure as study
from ads.comparison.submission_audit import GROUPS, QUOTA
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

DEST = FIGURES / "ads/dataset_comparison/risk_quota"
BLUE, ORANGE = style.PAPER_BLUE_DARK, style.PAPER_ORANGE_DARK
INK = style.PAPER_INK
PLANNERS = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow-Planner",
    "vector_planner": "VectorPlanner",
}
HIGHD = [key for key, (domain, _) in GROUPS.items() if domain == "highD"]
LABELS = [f"{domain}\n{PLANNERS[planner]}" for domain, planner in GROUPS.values()]
COMPONENTS = ("Collision only", "Off-road only", "Both")


def _export(plt, fig, name):
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, name)
    print(save_research_figure(fig, DEST / f"{name}.png"))
    plt.close(fig)


def _title(ax, text):
    ax.set_title(text, loc="left", pad=8, weight="bold")


def _stack(ax, x, width, total, collision, offroad):
    bottom = np.zeros(len(x))
    rates = study.exclusive_rates(total, collision, offroad)
    for values, label, color in zip(
        rates, COMPONENTS, (BLUE, style.PAPER_ORANGE_MID, INK), strict=True
    ):
        ax.bar(x, values, bottom=bottom, width=width, color=color, label=label, linewidth=0)
        bottom += values
    np.testing.assert_allclose(bottom, total, rtol=0, atol=1e-10)
    for i, value in zip(x, total, strict=True):
        ax.annotate(
            f"{value:.2f}",
            (i, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            weight="bold",
            fontsize=10.2,
        )
    return rates


def _highd_rates(ax, group, letter, spectrum):
    cases = spectrum.loc[group].loc[list(study.DISPLAY_BANDS)]
    x = np.arange(len(cases))
    _title(ax, f"({letter})  highD  ·  {PLANNERS[GROUPS[group][1]]}")
    style.style_axes(ax, grid=False)
    ax.axvspan(-0.5, 0.5, color=style.PAPER_BG_NEUTRAL, lw=0, zorder=0)
    _stack(ax, x, 0.55, cases.violation_std_pct, cases.collision_std_pct, cases.offroad_std_pct)
    bands = ["Natural prior", "Lower", "Elevated", "Extreme"]
    ticks = [f"{name}\nn = {n:,}" for name, n in zip(bands, cases.n, strict=True)]
    ax.set(
        xticks=x,
        xticklabels=ticks,
        xlim=(-0.52, 3.53),
        ylim=(0, 6.55),
        yticks=[0, 2, 4, 6],
        ylabel="Violation rate (%)",
    )


def _tail_rates(rates):
    table = pd.read_csv(QUOTA / "quota_band_decomposition.csv")
    table = table.set_index(["band", "domain", "planner", "outcome"], verify_integrity=True)
    keys = list(GROUPS.values())
    x = np.arange(len(keys))
    _title(rates, "(c)  Lower (left) and extreme (right) tail risk")
    rates.set_title("Empirical-error selective handover", loc="right", fontsize=10.5, pad=8)
    style.style_axes(rates, grid=False)
    both = 0
    for band, offset in (("B1", -0.19), ("B3", 0.19)):
        events = table.loc[band].events.unstack("outcome").loc[keys]
        both += int((events.collision + events.offroad - events.composite).sum())
        cells = table.loc[band].pooled_pct.unstack("outcome").loc[keys]
        _stack(rates, x + offset, 0.33, cells.composite, cells.collision, cells.offroad)
    rates.set(
        ylim=(0, 76),
        yticks=[0, 20, 40, 60],
        ylabel="Violation rate (%)",
        xlim=(-0.5, len(keys) - 0.5),
        xticks=x,
        xticklabels=LABELS,
    )
    return both


def draw_risk():
    plt = style.manuscript_pyplot()
    spectrum = pd.read_csv(study.SPECTRUM).set_index(["group", "band"], verify_integrity=True)
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 5.04), dpi=style.PAPER_FIGURE_DPI)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.096,
        right=0.975,
        top=0.85,
        bottom=0.108,
        hspace=0.58,
        wspace=0.27,
        height_ratios=[1, 1.03],
    )
    top = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax, group, letter in zip(top, HIGHD, "ab", strict=True):
        _highd_rates(ax, group, letter, spectrum)
    shown = spectrum.loc[HIGHD]
    shown = shown[shown.displayed]
    both = int((shown.collision + shown.offroad - shown.violation).sum())
    both += _tail_rates(fig.add_subplot(grid[1, :]))
    fig.text(
        0.096, 0.952, "Directional conformal handover", fontsize=11, weight="bold", va="center"
    )
    handles, labels = top[1].get_legend_handles_labels()
    labels[-1] = f"Both ({both} cases)"
    top[1].legend(
        handles=handles,
        labels=labels,
        ncols=3,
        loc="center right",
        bbox_to_anchor=(0.975, 0.952),
        bbox_transform=fig.transFigure,
        borderaxespad=0,
        fontsize=10.3,
    )
    _export(plt, fig, "risk_exposure")


def _quota_line(ax, rates, group, color, marker, line, anchor, offset):
    domain, planner = GROUPS[group]
    name = PLANNERS[planner]
    if domain != "highD":
        name = f"{domain} · {name}"
    y = rates.loc[domain, planner].to_numpy()
    # The two middle observations in (b) differ by only five cases.
    square = marker == "s"
    ax.plot(
        np.arange(len(y)),
        y,
        color=color,
        lw=1.8,
        ls=line,
        marker=marker,
        ms=8 if square else 5.6,
        markerfacecolor="white" if square else color,
        markeredgewidth=1.4 if square else 0.7,
        markeredgecolor=color if square else "white",
    )
    ax.annotate(
        name,
        (anchor, y[anchor]),
        ha="center",
        xytext=offset,
        textcoords="offset points",
        va="bottom" if offset[1] > 0 else "top",
        color=color,
        weight="bold",
        fontsize=10.3,
    )
    # Separate the labels on the two crossing lines without shifting markers.
    offset_y = {"inD": 1.8, "rounD": -1.8}.get(group, 0)
    for i, shift, align in ((0, -8.5, "right"), (len(y) - 1, 8.5, "left")):
        ax.annotate(
            f"{y[i]:.2f}%",
            (i, y[i]),
            xytext=(shift, offset_y if i == 0 else -offset_y),
            textcoords="offset points",
            ha=align,
            va="center",
            color=color,
            weight="bold",
            fontsize=10.3,
        )


def _replacement_rates(ax, swaps):
    """Compare only the two disjoint sets that change between the outer quotas."""
    _title(ax, "(c)  Swaps from lower (left) to extreme risk (right)")
    ax.annotate(
        f"n = {study.QUOTA_SIZE // 3:,} per bar", (0.70, 1), xycoords="axes fraction",
        xytext=(0, 8), textcoords="offset points", ha="right", fontsize=10.5,
    )
    style.style_axes(ax, grid=False)
    ax.spines["bottom"].set_zorder(0.9)
    x = np.arange(len(swaps))
    focus = swaps.index.get_loc(GROUPS["inD"])
    ax.axvspan(focus - 0.46, focus + 0.46, lw=0, color=style.PAPER_BG_NEUTRAL, zorder=0)
    for key, offset in (("b1_pct", -0.19), ("b3_pct", 0.19)):
        rates = swaps[key]
        parts = _stack(ax, x + offset, 0.33, rates.composite, rates.collision, rates.offroad)
        if parts[2].any():
            raise ValueError("Overlapping replacement outcomes require a third legend entry")
        base = 0
        for pct, color in zip(parts[:2, focus], ("white", INK), strict=True):
            ax.text(
                focus + offset,
                base + pct / 2,
                f"{pct:.2f}",
                color=color,
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
            )
            base += pct
    ax.set(
        xlim=(-0.5, len(x) - 0.5),
        xticks=x,
        xticklabels=LABELS,
        ylim=(0, 70),
        yticks=[0, 20, 40, 60],
        ylabel="Violation rate (%)",
    )
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles[:2],
        ["Collision", "Off-road"],
        ncols=2,
        fontsize=10.3,
        loc="lower right",
        bbox_to_anchor=(1, 1.015),
        borderaxespad=0,
    )


def draw_quota_rates():
    plt = style.manuscript_pyplot()
    rates = study.quota_rates()
    swaps = study.quota_replacements(rates)
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 5.34), dpi=style.PAPER_FIGURE_DPI)
    top = 0.917
    height = 0.325
    gap = 0.55
    grid = fig.add_gridspec(
        2, 2, left=0.084, right=0.987, bottom=top - (2 + gap) * height,
        top=top, wspace=0.255, hspace=gap,
    )
    left, right = (fig.add_subplot(grid[0, i]) for i in range(2))
    _title(left, "(a)  highD")
    _title(right, "(b)  Other datasets")
    for ax in (left, right):
        ax.set_title(f"n = {study.QUOTA_SIZE:,} per quota", loc="right", fontsize=10.5, pad=8)
        style.style_axes(ax, grid=False)
        ax.set(
            xlim=(-0.81, 2.81),
            xticks=np.arange(len(rates.columns)),
            xticklabels=rates.columns,
            xlabel="Risk quota (lower : elevated : extreme)",
            ylabel="Composite violation rate (%)",
        )
        ax.tick_params(labelsize=10)
    left.set(ylim=(1, 4.5), yticks=[1, 2, 3, 4])
    right.set(ylim=(20, 62), yticks=[20, 30, 40, 50, 60])
    _quota_line(left, rates, "carl", BLUE, "o", "-", 1, (-9, 9))
    _quota_line(left, rates, "diffusion_planner", ORANGE, "s", "--", 1, (-29, 11))
    _quota_line(right, rates, "exiD", BLUE, "o", "-", 1, (0, -10))
    _quota_line(right, rates, "rounD", ORANGE, "s", "--", 2, (-8, 10))
    _quota_line(right, rates, "inD", INK, "D", (0, (4, 1.6, 1, 1.6)), 0, (6, 13))
    _replacement_rates(fig.add_subplot(grid[1, :]), swaps)
    # Keep the original manuscript link when replacing the budget figure.
    _export(plt, fig, "avoidable_failure_yield")


if __name__ == "__main__":
    draw_risk()
    draw_quota_rates()
