"""从开发、选材和配对统计源表绘制闭环实验图件。"""

from pathlib import Path

import numpy as np
import pandas as pd

from tools.figure_paths import ROOT, save_research_figure
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    PAPER_INK,
    REAL_COLOR,
    manuscript_pyplot,
    signed_heatmap,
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
    ADAPTIVE: "Minimal k*",
    OFFLINE: "Nested-concave\n+ minimal k*",
}
INTERACTIONS = {
    "single_hop_counterfactual": "Single-hop kinematic",
    "cascade_two_hop": "Two-hop cascade",
    "social_game": "Single-hop social",
    "uninteractive_offroad": "No handover",
}
WORLDS = {
    "integrated_m2_final": "Ours (traffic world)",
    "litsim_deterministic": "LitSim-style handover",
    "full_autonomous": "Autonomous traffic",
    "legacy_empirical_16pair": "16-pair internal reference",
}
PRIORS = {"tail": "Long tail", "natural": "Natural prior"}
BANDS = ("B1", "B2", "B3")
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
        return save_research_figure(fig, Path(out_dir).resolve() / name)
    finally:
        plt.close(fig)


def _title(ax, text):
    ax.set_title(text, loc="left", pad=7, color=PAPER_INK, weight="bold", fontsize=9.5)


def _extent(data):
    values = np.asarray(data, dtype=float)
    return np.nanmax(np.abs(values), initial=0.01)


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
        ["collision_net", "offroad_net", "violation_net"],
    ]
    plt = manuscript_pyplot()
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.6), layout="constrained")
    groups = fig.subfigures(2, 1)
    left, right = groups[0].subplots(1, 2)
    _title(left, "(a) Distinct failures per run")
    _bars(left, failures, ("Ours", "Online handback"), (REAL_COLOR, GENERATED_COLOR))
    left.set_xticks([0, 1], failures.index)
    _title(right, "(b) exiD change vs. Base")
    _bars(
        right,
        changes,
        ("Collision", "Off-road", "Violation"),
        (REAL_COLOR, GENERATED_COLOR, PAPER_INK),
    )
    right.set_xticks(range(4), ["Teacher", "1 step", "4 steps", "Minimal"])
    right.axhline(0, color=PAPER_INK, lw=0.7)
    for ax in (left, right):
        ax.set_ylabel("Count")
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, fontsize=8.6
        )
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
            (GENERATED_COLOR, REAL_COLOR),
            horizontal=True,
        )
        if field == "covered_cells_12":
            ax.set_xlim(0, 12.7)
    axes[0].set_ylim(len(GROUPS) - 0.5, -0.5)
    axes[0].set_yticks(range(len(GROUPS)), GROUPS.values())
    groups[1].legend(
        *axes[0].get_legend_handles_labels(), ncols=2, loc="outside lower center"
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[0])


def acceptance_orthogonal_safety(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "acceptance_paired_effects.csv")
    controls = {"Base": "Base", "Natural-Keep-Only": "retention only"}
    data = data[
        data.endpoint.eq("violation")
        & data.control.isin(controls)
        & data.policy.isin(CANDIDATES)
    ]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, 4.7),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for row, (prior, title) in enumerate(PRIORS.items()):
        for col, (key, control) in enumerate(controls.items()):
            ax = axes[row, col]
            values = data[data.prior.eq(prior) & data.control.eq(key)].pivot(
                index="group", columns="policy", values="difference"
            )
            _title(ax, f"{title} vs. {control}")
            image = signed_heatmap(
                ax,
                values.loc[list(GROUPS), list(CANDIDATES)] * 100,
                LABELS,
                ["Full", "1 step", "4 steps", "Min.", "Ours"],
                _extent(data.difference) * 100,
            )
    fig.colorbar(
        image,
        ax=axes,
        location="bottom",
        aspect=40,
        pad=0.08,
        label="Paired violation rate change (pp)",
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[1])


def acceptance_risk_causal_matrix(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "acceptance_risk_causal_strata.csv")
    data = data[
        data.stratum_type.eq("joint_12")
        & data.endpoint.eq("violation")
        & data.control.eq("Base")
        & data.policy.eq(OFFLINE)
    ]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        2, 4, figsize=(IEEE_DOUBLE_WIDTH, 5.55), sharey=True, layout="constrained"
    )
    for row, (prior, label) in zip(axes, PRIORS.items(), strict=True):
        panel = data[data.prior.eq(prior)].pivot(
            index="group", columns=["causal_class", "risk_band"], values="difference"
        )
        for ax, (key, title) in zip(row, INTERACTIONS.items(), strict=True):
            image = signed_heatmap(
                ax,
                panel[key].loc[list(GROUPS), list(BANDS)] * 100,
                LABELS,
                BANDS,
                _extent(data.difference) * 100,
            )
            if prior == "tail":
                ax.set_title(title.replace(" ", "\n", 1), weight="bold", fontsize=9.3)
        row[0].set_ylabel(label, weight="bold")
    fig.colorbar(
        image,
        ax=axes,
        location="bottom",
        aspect=42,
        pad=0.06,
        label="Violation change vs. Base (pp)   ·   Hatched = no valid pairs",
    )
    return _save(plt, fig, out_dir, EXPECTED_FIGURES[2])


def cross_world_robustness(data_dir=DATA_DIR, out_dir=FIG_DIR):
    data = _read(data_dir, "cross_world_paired_effects.csv")
    data = data[data.endpoint.eq("violation") & data.control.eq("Base")]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, 4.85),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, (world, title) in zip(axes.flat, WORLDS.items(), strict=True):
        panel = data[data.world.eq(world)].pivot(
            index="group", columns="policy", values="difference"
        )
        _bars(
            ax,
            panel.loc[list(GROUPS), [ADAPTIVE, OFFLINE]] * 100,
            ("Uniform", "Ours"),
            (GENERATED_COLOR, REAL_COLOR),
            horizontal=True,
        )
        ax.axvline(0, lw=0.7, color=PAPER_INK)
        _title(ax, title)
        ax.set_yticks(range(len(GROUPS)), LABELS)
    axes[0, 0].set_ylim(len(GROUPS) - 0.5, -0.5)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), ncols=2, loc="outside upper center"
    )
    fig.supxlabel("Violation change vs. Base (pp)", fontsize=9.5)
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
