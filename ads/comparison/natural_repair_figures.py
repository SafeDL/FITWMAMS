"""从冻结配对结果绘制策略修复图，精确计数和区间保留在源表中。"""

from contextlib import contextmanager

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import blended_transform_factory

from ads.comparison.closed_loop_figures import (
    BANDS,
    GROUPS,
    INTERACTIONS,
    LABELS,
)
from ads.comparison.natural_repair_selection import MAIN_CANDIDATE
from tools.figure_paths import FIGURES, ROOT, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_LIGHT,
    PAPER_GRID,
    PAPER_INK,
    PAPER_MUTED,
    PAPER_ORANGE_MID,
    freeze_layout,
    manuscript_pyplot,
    style_axes,
)
from tools.plot_style import (
    PAPER_BLUE_DARK as BLUE,
)
from tools.plot_style import (
    PAPER_ORANGE_DARK as ORANGE,
)

DATA = ROOT / "results/ads/dataset_comparison/closed_loop"
OUTPUT = FIGURES / "ads/dataset_comparison/closed_loop"
WORLDS = {
    "integrated_m2_final": "Ours",
    "litsim_deterministic": "LitSim-style handover",
    "full_autonomous": "Autonomous traffic",
}


@contextmanager
def _figure(name, rows, cols, height, **options):
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        rows, cols, figsize=(IEEE_DOUBLE_WIDTH, height), layout="constrained", **options
    )
    try:
        yield fig, axes
        freeze_layout(fig)
        save_research_figure(fig, OUTPUT / f"natural_repair_{name}.png")
    finally:
        plt.close(fig)


def _effects(name, n):
    data = pd.read_csv(DATA / f"natural_repair_{name}.csv")
    data = data.loc[data.policy.eq(MAIN_CANDIDATE)].copy()
    if n and not data.roots.eq(n).all():
        raise ValueError(f"{name} 登记场景数不符")
    if not data.net.eq(data.added - data.eliminated).all() or not np.allclose(
        data.difference, data.net / data.pairs, equal_nan=True
    ):
        raise ValueError(f"{name} 有效配对净差不符")
    data["difference"] *= 100
    return data


def acceptance():
    data = _effects("acceptance_paired_effects", 5000)
    endpoints = ("violation", "collision", "offroad")
    colors = (BLUE, PAPER_BLUE_LIGHT, PAPER_ORANGE_MID)
    labels = ("Violation", "Collision", "Off-road")
    priors = {"tail": "Long tail", "natural": "Natural prior"}
    controls = {"Base": "Base", "Natural-Keep-Only": "retention only"}
    selected = data[data.control.isin(controls)]
    with _figure("acceptance_core", 2, 2, 5.35, sharex=True, sharey=True) as (
        fig,
        axes,
    ):
        for i, (prior, name) in enumerate(priors.items()):
            for j, (ctrl, title) in enumerate(controls.items()):
                ax = axes[i, j]
                rows = selected[selected.prior.eq(prior) & selected.control.eq(ctrl)]
                grid = rows.pivot(
                    index="group", columns="endpoint", values="difference"
                )
                y = np.arange(len(GROUPS))
                for k, metric in enumerate(endpoints):
                    ax.barh(
                        y + (k - 1) * 0.26,
                        grid.loc[list(GROUPS), metric],
                        height=0.245,
                        color=colors[k],
                        label=labels[k],
                    )
                style_axes(ax, axis="x")
                ax.axvline(0, color=PAPER_INK, lw=0.8)
                ax.axhline(1.5, color=PAPER_GRID, lw=0.8, ls="--")
                ax.set_yticks(y, LABELS)
                ax.set_ylim(len(y) - 0.5, -0.5)
                letter = "abcd"[2 * i + j]
                ax.set_title(
                    f"({letter}) {name} vs. {title}", loc="left", weight="bold"
                )
        fig.supxlabel("Paired rate change (pp)", fontsize=10.5)
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3
        )


def risk_breakdown(data):
    """逐档核对三个结局以及按 Base 移交类型分解的综合违规净变化。"""
    selected = data.loc[
        data.prior.eq("tail")
        & data.control.eq("Base")
        & data.anchor_policy.eq("Base")
        & data.policy.eq(MAIN_CANDIDATE)
    ]
    endpoints = ["violation", "collision", "offroad"]
    index = pd.MultiIndex.from_product(
        [GROUPS, BANDS, endpoints], names=["group", "risk_band", "endpoint"]
    )
    marginal = (
        selected[selected.stratum_type.eq("m1_marginal")]
        .set_index(index.names, verify_integrity=True)
        .loc[index]
    )
    joint = selected[selected.stratum_type.eq("joint_12")]
    counts = ["roots", "pairs", "before", "after", "eliminated", "added", "net"]
    totals = joint.groupby(index.names)[counts].sum().loc[index]
    if (
        len(joint) != len(index) * len(INTERACTIONS)
        or not marginal.groupby(level=["group", "endpoint"]).roots.sum().eq(5000).all()
        or not totals.equals(marginal[counts])
        or not marginal.pairs.gt(0).all()
        or not marginal.pairs.unstack().nunique(axis=1).eq(1).all()
    ):
        raise ValueError("长尾联合分层与执行前风险分层的配对计数不符")
    net = marginal.net.unstack().loc[:, endpoints]
    pairs = marginal.xs("violation", level="endpoint").pairs
    changes = net.div(pairs, axis=0) * 100
    # 按全档有效对数归一化。保留稀疏格的计数，不单独估计格内违规率。
    raw = joint.pivot(index=index.names, columns="causal_class", values="net").loc[
        index, list(INTERACTIONS)
    ]
    if raw.isna().any().any():
        raise ValueError("交互类型不全")
    parts = raw.xs("violation", level="endpoint").div(pairs, axis=0) * 100
    if not np.allclose(parts.sum(axis=1), changes.violation.loc[parts.index]):
        raise ValueError("交互分量之和与风险档净差不符")
    order = pd.MultiIndex.from_product([GROUPS, BANDS], names=pairs.index.names)
    return changes.loc[order], net.loc[order], parts.loc[order]


def _components(ax, y, parts):
    """Show signed contributions without reusing the direction colors as categories."""
    positive = np.zeros(len(y))
    negative = np.zeros(len(y))
    for key, color in [
        ("uninteractive_offroad", PAPER_BLUE_LIGHT),
        ("social_game", PAPER_INK),
        ("single_hop_counterfactual", PAPER_GRID),
        ("cascade_two_hop", PAPER_MUTED),
    ]:
        width = parts[key].to_numpy()
        ax.barh(
            y,
            width,
            left=np.where(width < 0, negative, positive),
            height=0.69,
            facecolor=color,
            edgecolor="white",
            linewidth=0.14,
            label=INTERACTIONS[key][0],
        )
        positive += np.maximum(width, 0)
        negative += np.minimum(width, 0)


def strata():
    """D4. All four panels share a physical scale per percentage point."""
    changes, net, parts = risk_breakdown(
        _effects("acceptance_risk_causal_strata", None)
    )
    plt = manuscript_pyplot()
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.34), dpi=300)
    limits = [(-6.25, 0.75), (-5.6, 1.4), (-2.22, 2.78), (-6.4, 2.6)]
    titles = ["(a) Violation", "(b) Collision", "(c) Off-road", "(d) By handover type"]
    grid = fig.add_gridspec(
        1,
        31,
        left=0.254,
        right=0.983,
        bottom=0.146,
        top=0.834,
        wspace=0,
    )
    axes = [
        fig.add_subplot(grid[0, start:end])
        for start, end in [(0, 7), (8, 15), (16, 21), (22, 31)]
    ]
    y = np.arange(len(changes)) + 0.60 * np.repeat(np.arange(len(GROUPS)), len(BANDS))
    for ax, title, lim, ticks in zip(
        axes,
        titles,
        limits,
        [[-6, -4, -2, 0], [-4, -2, 0], [-2, 0, 2], [-6, -4, -2, 0, 2]],
        strict=True,
    ):
        ax.set(xlim=lim, xticks=ticks, ylim=(y[-1] + 0.63, -0.63), yticks=[])
        style_axes(ax, grid=False)
        ax.set_title(title, weight="bold", fontsize=10.9, pad=8)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=PAPER_MUTED, lw=0.73, zorder=0)
        for pos in y[3::3]:
            ax.axhline(pos - 0.8, color=PAPER_GRID, lw=0.75)
    for ax, key in zip(axes[:3], changes, strict=True):
        values = changes[key]
        ax.barh(y, values, height=0.69, color=np.where(values > 0, ORANGE, BLUE))
        for pos, value, count, overall in zip(
            y, values, net[key], net.violation, strict=True
        ):
            if key != "violation" and overall != 0:
                continue
            side = 1 if value > 0 else -1
            ax.text(
                value + side * 0.22,
                pos,
                f"{count:+d}".replace("-", "−") if count else "0",
                va="center",
                ha="right" if side < 0 else "left",
                color=ORANGE if value > 0 else PAPER_INK,
                weight="bold",
                fontsize=9.7,
            )
    _components(axes[-1], y, parts)
    axes[0].set_yticks(y, ["Lower", "Elevated", "Extreme+"] * len(GROUPS))
    axes[0].tick_params(axis="y", length=0, pad=4, labelsize=10)
    for pos, label in zip(
        y[1::3],
        [
            "highD\nCaRL",
            "highD\nDP",
            "exiD\nCaRL",
            "rounD\nFlow-Planner",
            "inD\nVectorPlanner",
        ],
        strict=True,
    ):
        axes[0].text(
            0.071,
            pos,
            label,
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
            transform=blended_transform_factory(fig.transFigure, axes[0].transData),
        )
    fig.text(0.07, 0.861, "ADS", va="center", ha="center", weight="bold", fontsize=10.9)
    fig.text(
        0.202, 0.861, "Risk", va="center", ha="center", weight="bold", fontsize=10.9
    )
    fig.legend(
        *axes[-1].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.50, 0.945),
        ncol=4,
        fontsize=10.2,
        columnspacing=1.60,
    )
    fig.text(
        0.5,
        0.047,
        "Rate change in long-tail scenes (Ours − Base, pp)      ·      Labels show net changes in scene counts",
        ha="center",
        va="center",
        fontsize=10.4,
    )
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    output = OUTPUT / "natural_repair_strata_12cell.png"
    audit_manuscript_render(fig, output.stem)
    path = save_research_figure(fig, output)
    plt.close(fig)
    return path


def cross_world():
    data = _effects("cross_world_paired_effects", 1024)
    subset = data.loc[data.control.eq("Base") & data.endpoint.eq("violation")]
    with _figure("cross_world", 1, 3, 3.3, sharex=True, sharey=True) as (fig, axes):
        y = np.arange(len(GROUPS))
        for ax, (world, title) in zip(axes, WORLDS.items(), strict=True):
            rows = (
                subset[subset.world.eq(world)]
                .set_index("group", verify_integrity=True)
                .loc[list(GROUPS)]
            )
            ax.barh(
                y,
                -100 * rows.eliminated / rows.pairs,
                height=0.54,
                color=BLUE,
                label="Eliminated",
            )
            ax.barh(
                y, 100 * rows.added / rows.pairs, height=0.54, color=ORANGE, label="New"
            )
            ax.axvline(0, color=PAPER_INK, lw=0.8)
            ax.axhline(1.5, color=PAPER_GRID, lw=0.8, ls="--")
            ax.set_title(title, weight="bold")
            ax.set_yticks(y, LABELS)
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.set_xticks([-8, -6, -4, -2, 0, 2, 4])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):g}"))
            style_axes(ax, axis="x")
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2
        )
        fig.supxlabel(
            "Changed violation outcomes vs. Base (% of valid pairs)", fontsize=10.5
        )


def main():
    acceptance()
    strata()
    cross_world()


if __name__ == "__main__":
    main()
