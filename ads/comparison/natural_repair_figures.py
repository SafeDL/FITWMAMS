"""从等预算发现与冻结配对结果绘制策略修复图，精确计数和区间保留在源表中。"""

from contextlib import contextmanager

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from ads.comparison.closed_loop_figures import BANDS, GROUPS, INTERACTIONS
from ads.comparison.natural_repair_selection import MAIN_CANDIDATE
from tools.figure_paths import FIGURES, ROOT, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BG_NEUTRAL,
    PAPER_BLUE_LIGHT,
    PAPER_INK,
    PAPER_MUTED,
    manuscript_pyplot,
    signed_heatmap,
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
METHODS = {
    "natural_clearance": ("Natural clearance", PAPER_BLUE_LIGHT),
    "tail_prior": ("Tail sampling", PAPER_MUTED),
    "cem": ("Cross-entropy search", ORANGE),
    "adaptive_default": ("Ours", BLUE),
}
WORLDS = {
    "integrated_m2_final": "Ours",
    "litsim_deterministic": "LitSim-style handover",
    "full_autonomous": "Autonomous traffic",
}
LABELS = [name.replace(" ", "\n", 1) for name in GROUPS.values()]


@contextmanager
def _figure(name, rows, cols, height, **options):
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        rows, cols, figsize=(IEEE_DOUBLE_WIDTH, height), layout="constrained", **options
    )
    try:
        yield fig, axes
        save_research_figure(fig, OUTPUT / f"natural_repair_{name}.png")
    finally:
        plt.close(fig)


def discovery():
    data = pd.read_csv(DATA / "discovery_alignment_run0_summary.csv")
    if (
        len(data) != len(GROUPS) * len(METHODS)
        or not data.run.eq(0).all()
        or not data.physical_steps.eq(450000).all()
        or data.overlap.any()
    ):
        raise ValueError("首轮发现方法、物理步数或隔离条件不符")
    panels = (
        ("F", "(a) Behaviorally distinct failures"),
        ("Q", "(b) Verified avoidable failures"),
        ("max_single_root_share", "(c) Largest share from one seed"),
    )
    with _figure("discovery_run0", 3, 1, 6.05, sharex=True) as (fig, axes):
        x = np.arange(len(GROUPS))
        for ax, (key, title) in zip(axes, panels, strict=True):
            table = data.pivot(index="group", columns="method", values=key)
            values = table.loc[list(GROUPS), list(METHODS)].to_numpy()
            percent = key == "max_single_root_share"
            if not np.isfinite(values).all():
                raise ValueError("首轮发现数据不完整")
            for j, (label, color) in enumerate(METHODS.values()):
                bars = ax.bar(
                    x + (j - 1.5) * 0.207,
                    values[:, j] * (100 if percent else 1),
                    width=0.187,
                    color=color,
                    label=label,
                )
                if j >= 2:
                    ax.bar_label(
                        bars,
                        fmt="%.1f" if percent else "%.0f",
                        fontsize=8.4,
                        padding=2,
                        color=PAPER_INK,
                    )
            style_axes(ax, grid=False)
            ax.set(
                xlim=(-0.5, len(x) - 0.5),
                ylim=(0, 80 if percent else 900),
                ylabel="Share (%)" if percent else "Count",
            )
            ax.set_title(title, loc="left", weight="bold")
        axes[-1].set_xticks(x, LABELS)
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4
        )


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
    colors = (BLUE, PAPER_BLUE_LIGHT, ORANGE)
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
                ax.set_yticks(y, list(GROUPS.values()))
                ax.set_ylim(len(y) - 0.5, -0.5)
                ax.set_title(f"{name} vs. {title}", loc="left", weight="bold")
                if i:
                    ax.set_xlabel("Rate change (pp)")
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3
        )


def strata():
    data = _effects("acceptance_risk_causal_strata", None)
    joint = data.loc[
        data.prior.eq("tail")
        & data.control.eq("Base")
        & data.anchor_policy.eq("Base")
        & data.endpoint.eq("violation")
        & data.stratum_type.eq("joint_12")
    ]
    if len(joint) != 60 or not joint.groupby("group").roots.sum().eq(5000).all():
        raise ValueError("长尾联合分层场景数不符")
    grid = joint.pivot(
        index="group",
        columns=["causal_class", "risk_band"],
        values=["difference", "pairs"],
    )
    limit = max(0.01, joint.loc[joint.pairs.ge(20), "difference"].abs().max())
    with _figure("strata_12cell", 1, 4, 3.65, sharey=True) as (fig, axes):
        for ax, (key, title) in zip(axes, INTERACTIONS.items(), strict=True):
            values = grid["difference"][key].loc[list(GROUPS), list(BANDS)]
            pairs = grid["pairs"][key].loc[values.index, values.columns]
            image = signed_heatmap(ax, values, LABELS, ("B1", "B2", "B3+"), limit)
            # 缺测格沿用白底并改成交叉线，与有观测的稀疏格区分。
            for patch in ax.patches:
                patch.set_hatch("xx")
            for y, x in np.argwhere((pairs.lt(20) & values.notna()).to_numpy()):
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        1,
                        1,
                        facecolor=PAPER_BG_NEUTRAL,
                        edgecolor=PAPER_MUTED,
                        linewidth=0.45,
                        hatch="///",
                        hatch_linewidth=0.5,
                        rasterized=True,
                    )
                )
            ax.set_title(title.replace(" ", "\n", 1), weight="bold", fontsize=9.3)
        fig.colorbar(
            image,
            ax=axes,
            location="bottom",
            aspect=38,
            pad=0.08,
            label="Long-tail violation change vs. Base (pp)",
        )
        fig.supxlabel(
            "Hatched: sparse (n < 20); see accompanying table",
            fontsize=9,
            color=PAPER_MUTED,
        )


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
            ax.set_title(title, weight="bold", fontsize=9.3)
            ax.set_yticks(y, LABELS)
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):g}"))
            style_axes(ax, axis="x")
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2
        )
        fig.supxlabel(
            "Changed violation outcomes vs. Base (% of valid pairs)", fontsize=9.5
        )


def main():
    discovery()
    acceptance()
    strata()
    cross_world()


if __name__ == "__main__":
    main()
