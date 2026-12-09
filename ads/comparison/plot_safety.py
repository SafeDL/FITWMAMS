"""Render registered four-topology independent safety comparisons."""

import json
import subprocess

from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from tools.artifact_paths import PROJECT_ROOT
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

DIRECTORY = PROJECT_ROOT / "results/ads/dataset_comparison"
DOMAINS = ("highD", "exiD", "rounD", "inD")
LABELS = {"diffusion_planner": "Diffusion Planner", "carl": "CaRL", "flow_planner": "Flow Planner",
          "vector_planner": "VectorPlanner"}
SUBSETS = {"baseline_subset": "baseline subset", "equal_cost_adaptive": "matched cost", "full_budget_adaptive": "full budget"}


def paired_tables(domains=DOMAINS):
    registry = json.loads((DIRECTORY / "method_freeze.json").read_text())
    table = pd.read_csv(DIRECTORY / "paired_safety.csv")
    table = table.loc[table.dataset.isin(domains) & table.panel.isin(("tail_generated", "natural_generated"))
                      & table.metric.isin(("collision_or_offroad", "collision"))].copy()
    table = table.loc[table.deployment.ne("shield_only")].copy()
    table["official_reference"] = table.reference.str.lower().isin(("official", "base"))
    order, labels = [], []
    for domain in domains:
        if domain not in registry:
            raise ValueError(f"Missing frozen independent evidence for {domain}")
        modes = table.loc[table.dataset.eq(domain)]
        planners = tuple(mode for mode in LABELS if mode in set(modes.ads))
        if not planners:
            raise ValueError(f"The comparison table is missing independent results for {domain}")
        for planner in planners:
            options = (tuple(s for s in SUBSETS if s in set(modes.training_subset)) if domain == "highD"
                       else tuple(modes.loc[modes.ads.eq(planner), "training_subset"].unique()))
            for variant in options:
                order.append((domain, planner, variant))
                suffix = f", {SUBSETS[variant]}" if domain == "highD" else ""
                labels.append(f"{domain} · {LABELS[planner]}{suffix}")
    if {key[0] for key in order} != set(domains):
        raise ValueError("The recomputed comparison table is missing independent cases")
    return table, order, labels


def render():
    table, rows, labels = paired_tables()
    plt = manuscript_pyplot()
    plt.rcParams.update({
        "ytick.labelsize": 7.3,
        "xtick.labelsize": 7.6,
        "axes.labelsize": 8.0,
    })
    panels = (
        ("tail_generated", "collision_or_offroad", "Long-tail\nComposite violation"),
        ("natural_generated", "collision_or_offroad", "Routine\nComposite violation"),
        ("tail_generated", "collision", "Long-tail\nCollision"),
        ("natural_generated", "collision", "Routine\nCollision"),
    )
    arms = {
        ("pure_weight", True): "Weights vs Base",
        ("combined", True): "+Shield vs Official",
        ("pure_weight", False): "Weights vs Natural-Keep",
    }
    arms_by_domain = {
        domain: (("pure_weight", True), ("combined", True)) if domain == "highD"
        else (("pure_weight", True), ("pure_weight", False))
        for domain in DOMAINS
    }
    estimates, row_labels = [], []
    for key, label in zip(rows, labels, strict=True):
        domain, planner, variant = key
        group = table.loc[table.dataset.eq(domain) & table.ads.eq(planner) & table.training_subset.eq(variant)]
        for deployment, official in arms_by_domain[domain]:
            arm = group.loc[group.deployment.eq(deployment) & group.official_reference.eq(official)]
            if arm.empty and domain == "highD" and deployment == "pure_weight" and not group.deployment.eq(deployment).any():
                continue
            values = []
            for cohort, metric, _ in panels:
                pair = arm.loc[arm.panel.eq(cohort) & arm.metric.eq(metric)]
                if len(pair) != 1:
                    raise ValueError(f"Expected one paired estimate for {key}, {deployment}, {cohort}, {metric}")
                low, difference, high = pair[["ci95_low_pp", "difference_pp", "ci95_high_pp"]].iloc[0]
                if not np.isfinite([low, difference, high]).all() or not low <= difference <= high:
                    raise ValueError("A plotted paired estimate is outside its reported interval")
                values.append((difference, low, high))
            estimates.append(values)
            row_labels.append(f"{label}  |  {arms[deployment, official]}")

    effects = np.asarray(estimates)
    extent = max(1., float(np.abs(effects[..., 0]).max()))
    cmap = LinearSegmentedColormap.from_list("rate_change", (REAL_COLOR, "#FAFAF8", GENERATED_COLOR))
    norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
    fig, axis = plt.subplots(figsize=(IEEE_DOUBLE_WIDTH, 1.30 + .34 * len(row_labels)))
    fig.subplots_adjust(left=.43, right=.985, top=.92, bottom=.095)
    heatmap = axis.imshow(effects[..., 0], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    axis.set_xticks(np.arange(len(panels)), [item[2] for item in panels])
    axis.set_yticks(np.arange(len(row_labels)), row_labels)
    axis.tick_params(axis="both", length=0, pad=5, labeltop=True, labelbottom=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks(np.arange(len(panels) + 1) - .5, minor=True)
    axis.set_yticks(np.arange(len(row_labels) + 1) - .5, minor=True)
    axis.grid(which="minor", color="white", lw=.8)
    axis.tick_params(which="minor", length=0)
    for i, row in enumerate(effects):
        for j, (difference, low, high) in enumerate(row):
            rgb = np.asarray(cmap(norm(difference))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
            luminance = linear @ [.2126, .7152, .0722]
            # Compare white and black contrast against the rendered cell color.
            foreground = "white" if (luminance + .05)**2 < 1.05 * .05 else "black"
            axis.text(j, i, f"{difference:+.2f}\n[{low:+.2f}, {high:+.2f}]",
                      ha="center", va="center", linespacing=1.32, fontsize=7.2,
                      color=foreground,
                      fontweight="bold" if low > 0 or high < 0 else "normal")
    scale = fig.colorbar(heatmap, ax=axis, orientation="horizontal", fraction=.024, pad=.045,
                         aspect=36, ticks=[-extent, 0, extent], format="%+.1f")
    scale.set_label("Paired rate difference (percentage points)", labelpad=3)
    stem = "four_topology_comparison"
    audit = audit_manuscript_render(fig, stem)
    path = save_research_figure(fig, DIRECTORY / f"{stem}.png")
    (DIRECTORY / "four_topology_figure_qa.json").write_text(
        json.dumps({"rendered": audit}, indent=2) + "\n"
    )
    plt.close(fig)
    return path


def render_failure_enrichment():
    table, order, _ = paired_tables()
    selected = table.loc[table.official_reference & table.metric.eq("collision_or_offroad"),
                         ["dataset", "ads", "panel", "n", "before"]].drop_duplicates()
    keys = ["dataset", "ads", "panel"]
    if selected.duplicated(keys).any() or not selected.n.eq(5000).all():
        raise ValueError("Unrepaired policy counts must agree across deployments on the same panel")
    cases = selected.assign(rate_percent=100. * selected.before / selected.n).set_index(keys)
    settings = list(dict.fromkeys((domain, ads) for domain, ads, _ in order))
    for setting in settings:
        tail = cases.loc[(*setting, "tail_generated")]
        regular = cases.loc[(*setting, "natural_generated")]
        significance = fisher_exact(
            [[int(tail.before), int(tail.n - tail.before)], [int(regular.before), int(regular.n - regular.before)]],
            alternative="greater")
        for panel in ("tail_generated", "natural_generated"):
            cases.loc[(*setting, panel), "tail_minus_natural_pp"] = tail.rate_percent - regular.rate_percent
            cases.loc[(*setting, panel), "tail_enrichment_fisher_one_sided_p"] = significance.pvalue
    x = np.arange(len(settings))
    plt = manuscript_pyplot()
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_WIDTH, 2.80))
    fig.subplots_adjust(left=.095, right=.985, bottom=.17, top=.86)
    for panel, label, color, shift in (
        ("natural_generated", "Natural", REAL_COLOR, -.18),
        ("tail_generated", "Long tail", GENERATED_COLOR, .18),
    ):
        values = [cases.at[(*setting, panel), "rate_percent"] for setting in settings]
        ax.bar(x + shift, values, width=.34, color=color, label=label)
        for pos, value in zip(x + shift, values, strict=True):
            ax.annotate(f"{value:.2f}", (pos, value), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, [f"{domain}\n{LABELS[ads]}" for domain, ads in settings])
    ax.set(ylabel="Unrepaired policy violations (%)", ylim=(0, 1.23 * cases.rate_percent.max()))
    style_axes(ax, grid=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .975), ncols=2)
    path, qa = save_audited_panels(fig, [ax], DIRECTORY / "four_topology_failure_enrichment.png")
    cases.to_csv(DIRECTORY / "generated_panel_failure_enrichment.csv")
    (DIRECTORY / "failure_enrichment_figure_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
    print(render_failure_enrichment())
