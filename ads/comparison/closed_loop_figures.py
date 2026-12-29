"""从开发、选材和配对统计源表绘制闭环实验图件。"""

from pathlib import Path

import numpy as np
import pandas as pd

from tools.figure_paths import ROOT, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_GRID,
    PAPER_INK,
    PAPER_ORANGE_MID,
    freeze_layout,
    manuscript_pyplot,
    style_axes,
)

DATA_DIR = ROOT / "results/ads/dataset_comparison/closed_loop"
FIG_DIR = ROOT / "figures/ads/dataset_comparison/closed_loop"
EXPECTED_FIGURES = (
    "discovery_and_supply_curation.png",
    "acceptance_orthogonal_safety.png",
    "acceptance_risk_causal_matrix.png",
    "cross_world_robustness.png",
)
GROUPS = {
    "carl": "highD CaRL",
    "diffusion_planner": "highD Diffusion Planner",
    "exiD": "exiD CaRL",
    "rounD": "rounD Flow-Planner",
    "inD": "inD VectorPlanner",
}
ADAPTIVE = "adaptive_minimal_k_star"
OFFLINE = "offline_submodular_minimal_k_star"
CANDIDATES = {
    "adaptive_full_teacher": "Full teacher",
    "adaptive_fixed_k1": "One step",
    "adaptive_fixed_k4": "Four steps",
    ADAPTIVE: "Uniform k*",
    OFFLINE: "Ours",
}
INTERACTIONS = {
    "uninteractive_offroad": ("No handover", PAPER_BLUE_DARK),
    "social_game": ("Single-hop social", PAPER_ORANGE_MID),
    "single_hop_counterfactual": ("Single-hop kinematic", PAPER_GRID),
    "cascade_two_hop": ("Two-hop cascade", PAPER_INK),
}
WORLDS = {
    "integrated_m2_final": "Ours (traffic world)",
    "litsim_deterministic": "LitSim-style handover",
    "full_autonomous": "Autonomous traffic",
    "legacy_empirical_16pair": "16-pair internal reference",
}
PRIORS = {"tail": "Long tail", "natural": "Natural prior"}
BANDS = ("B1", "B2", "B3")
BAND_LABELS = ("Lower", "Elevated", "Extreme+")
LABELS = [s.replace(" ", "\n", 1) for s in GROUPS.values()]


def _read(data_dir, name):
    fields = (
        "group",
        "domain",
        "candidate",
        "policy",
        "control",
        "prior",
        "endpoint",
        "method",
        "model",
        "world",
        "stratum_type",
        "risk_band",
        "causal_class",
    )
    return pd.read_csv(Path(data_dir) / name, dtype=dict.fromkeys(fields, "string"))


def _save(plt, fig, out_dir, name):
    try:
        freeze_layout(fig)
        return save_research_figure(fig, Path(out_dir).resolve() / name)
    finally:
        plt.close(fig)


def _title(ax, text):
    ax.set_title(text, loc="left", pad=6, color=PAPER_INK, weight="bold")


def _bars(ax, data, labels, colors, horizontal=False):
    positions = np.arange(len(data))
    draw = ax.barh if horizontal else ax.bar
    width = 0.80 / len(labels)
    for i, (color, label) in enumerate(zip(colors, labels, strict=True)):
        draw(
            positions + (i - (len(labels) - 1) / 2) * width,
            data.iloc[:, i],
            width * 0.94,
            color=color,
            label=label,
        )
    style_axes(ax, axis="x" if horizontal else "y")
    if horizontal:
        ax.invert_yaxis()


def discovery_and_supply_curation(data_dir=DATA_DIR, out_dir=FIG_DIR):
    search = _read(data_dir, "discovery_development_summary.csv")
    pilot = _read(data_dir, "handback_pilot_summary.csv")
    supply = _read(data_dir, "supply_capacity.csv")
    failures = search.pivot(index="domain", columns="method", values="failure_distinct")
    failures = failures.loc[
        ["exiD", "rounD"], ["adaptive_default", "submodular_handback"]
    ]
    changes = pilot.set_index("model", verify_integrity=True).loc[
        [
            "full_coverage_" + key.removeprefix("adaptive_")
            for key in list(CANDIDATES)[:4]
        ],
        ["violation_net", "collision_net", "offroad_net"],
    ]
    plt = manuscript_pyplot()
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.6), layout="constrained")
    groups = fig.subfigures(2, 1)
    left, right = groups[0].subplots(1, 2)
    _title(left, "(a) Mean distinct failures per run")
    _bars(
        left, failures, ("Ours", "Online handback"), (PAPER_BLUE_DARK, PAPER_ORANGE_MID)
    )
    left.set_xticks([0, 1], failures.index)
    _title(right, "(b) exiD change vs. Base")
    _bars(
        right,
        changes,
        ("Violation", "Collision", "Off-road"),
        (PAPER_BLUE_DARK, PAPER_BLUE_LIGHT, PAPER_ORANGE_MID),
    )
    right.set_xticks(range(4), ["Teacher", "1 step", "4 steps", "Minimal"])
    right.axhline(0, color=PAPER_INK, lw=0.7)
    for ax in (left, right):
        ax.set_ylabel("Count")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
    axes = groups[1].subplots(1, 3, sharey=True)
    for ax, (field, text) in zip(
        axes,
        [
            ("unique_roots", "(c) Seeds"),
            ("covered_cells_12", "(d) Strata"),
            ("utility_F", "(e) Utility"),
        ],
        strict=True,
    ):
        values = supply.pivot(index="group", columns="candidate", values=field)
        _title(ax, text)
        _bars(
            ax,
            values.loc[list(GROUPS), [ADAPTIVE, OFFLINE]],
            ("Uniform", "Ours"),
            (PAPER_ORANGE_MID, PAPER_BLUE_DARK),
            horizontal=True,
        )
        if field == "covered_cells_12":
            ax.set_xlim(0, 12.7)
            ax.set_xticks([0, 4, 8, 12])
    axes[0].set_ylim(len(GROUPS) - 0.5, -0.5)
    axes[0].set_yticks(range(len(GROUPS)), GROUPS.values())
    groups[1].legend(
        *axes[0].get_legend_handles_labels(), ncols=2, loc="outside lower center"
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[0])


def grouped_rows(axes, labels):
    """两列以同一行表示同一套 ADS 下的同一分组。"""
    size = len(labels)
    gap = 0.65
    starts = np.arange(len(GROUPS)) * (size + gap)
    positions = (starts[:, None] + np.arange(size)).ravel()
    axes[0].set_yticks(starts + (size - 1) / 2, LABELS)
    axes[1].set_yticks(positions, list(labels) * len(GROUPS))
    for ax in axes:
        style_axes(ax, axis="x")
        ax.set_ylim(positions[-1] + 0.65, -0.65)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for start in starts[1:]:
            ax.axhline(start - (1 + gap) / 2, color=PAPER_GRID, lw=0.7)
    return positions


def stack_interactions(ax, positions, values):
    """按原策略的移交类型分解数量或净差，正负分量各自从零起画。"""
    positive = np.zeros(len(positions))
    negative = np.zeros(len(positions))
    for key, (label, color) in INTERACTIONS.items():
        width = values[key].to_numpy()
        ax.barh(
            positions,
            width,
            left=np.where(width < 0, negative, positive),
            height=0.72,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            label=label,
        )
        positive += np.maximum(width, 0)
        negative += np.minimum(width, 0)


def acceptance_orthogonal_safety(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "acceptance_paired_effects.csv")
    controls = {"Base": "vs. Base", "Natural-Keep-Only": "vs. retention only"}
    panel = data[data.endpoint.eq("violation")].pivot(
        index=["group", "policy"], columns=["prior", "control"], values="difference"
    )
    index = pd.MultiIndex.from_product([GROUPS, CANDIDATES])
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.85), layout="constrained"
    )
    y = grouped_rows(axes, CANDIDATES.values())
    for tick in axes[1].get_yticklabels():
        if tick.get_text() == "Ours":
            tick.set_weight("bold")
    for letter, ax, (prior, label) in zip("ab", axes, PRIORS.items(), strict=True):
        _title(ax, f"({letter}) {label}")
        values = panel[prior].loc[index, list(controls)] * 100
        for i, (color, title) in enumerate(
            zip((PAPER_BLUE_DARK, PAPER_ORANGE_MID), controls.values(), strict=True)
        ):
            ax.barh(
                y + (i - 0.5) * 0.38,
                values.iloc[:, i],
                height=0.35,
                color=color,
                label=title,
            )
        ax.axvline(0, color=PAPER_INK, lw=0.8)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2
    )
    fig.supxlabel(
        "Paired violation rate change with 32 corrective examples (pp)", fontsize=10.5
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[1])


def acceptance_risk_causal_matrix(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "acceptance_risk_causal_strata.csv")
    joint = data.loc[
        data.stratum_type.eq("joint_12")
        & data.endpoint.eq("violation")
        & data.control.eq("Base")
        & data.policy.eq(OFFLINE)
    ]
    if "anchor_policy" in joint and not joint.anchor_policy.eq("Base").all():
        raise ValueError("联合分层须固定使用原策略的移交记录")
    panel = joint.pivot(
        index=["group", "risk_band"], columns=["prior", "causal_class"], values="pairs"
    )
    index = pd.MultiIndex.from_product([GROUPS, BANDS])
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.1), sharex=True, layout="constrained"
    )
    y = grouped_rows(axes, BAND_LABELS)
    for letter, ax, (prior, label) in zip("ab", axes, PRIORS.items(), strict=True):
        _title(ax, f"({letter}) {label}")
        stack_interactions(ax, y, panel[prior].loc[index])
    axes[0].set_xlim(left=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4
    )
    fig.supxlabel(
        "Valid pairs by Base handover type (32 corrective examples)", fontsize=10.5
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[2])


def cross_world_robustness(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "cross_world_paired_effects.csv")
    data = data[data.endpoint.eq("violation") & data.control.eq("Base")]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, 5.05),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for letter, ax, (world, title) in zip(
        "abcd", axes.flat, WORLDS.items(), strict=True
    ):
        panel = data[data.world.eq(world)].pivot(
            index="group", columns="policy", values="difference"
        )
        _bars(
            ax,
            panel.loc[list(GROUPS), [ADAPTIVE, OFFLINE]] * 100,
            ("Uniform", "Ours"),
            (PAPER_ORANGE_MID, PAPER_BLUE_DARK),
            horizontal=True,
        )
        ax.axvline(0, lw=0.7, color=PAPER_INK)
        _title(ax, f"({letter}) {title}")
        ax.set_yticks(range(len(GROUPS)), LABELS)
    axes[0, 0].set_ylim(len(GROUPS) - 0.5, -0.5)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), ncols=2, loc="outside upper center"
    )
    fig.supxlabel("Violation change vs. Base (pp)", fontsize=10.5)
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[3])


def render_all(data_dir=DATA_DIR, out_dir=FIG_DIR):
    return tuple(
        render(data_dir, out_dir)
        for render in (
            discovery_and_supply_curation,
            acceptance_orthogonal_safety,
            acceptance_risk_causal_matrix,
            cross_world_robustness,
        )
    )


if __name__ == "__main__":
    for path in render_all():
        print(path)
