"""Render factual reference preservation and spatial-control evidence across domains."""

import json

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    IEEE_SINGLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

ROOT = PROJECT_ROOT / "results/hierarchical_world_model"
OUTPUT = ROOT / "dataset_comparison"
DOMAINS = ("highD", "exiD", "rounD", "inD")
MODES = ("always_reference", "selective_handover", "always_autonomous")
LABELS = ("Always reference", "Selective handover", "Always autonomous")
COLORS = ("#8CA4B8", GENERATED_COLOR, REAL_COLOR)


def lane_change_supplement():
    straight = ROOT / "highD/evidence/figures/source_data/factual_estimates.csv"
    values = (
        pd.read_csv(straight).query("scope == 'new_short' and reference == 'diffusion'").set_index("mode")
    )
    highd_modes = ("tracker", "history_full", "history_autonomous")
    rows = [
        {
            "dataset": "highD",
            "mode": mode,
            "ade_m": values.at[source, "ade_m"],
            "windows": int(values.at[source, "events"]),
            "source": str(straight.relative_to(PROJECT_ROOT)),
        }
        for mode, source in zip(MODES, highd_modes, strict=True)
    ]
    return pd.DataFrame(rows).assign(scope="highD_lane_change_short_windows")


def factual_metrics():
    path = ROOT / "highD/bridge/test_report.json"
    report = json.loads(path.read_text())
    summary = report["summary"]
    defined = summary["tracker"]["ADE_defined_runs"]
    if summary["takeover_all_seeds"]["ADE_defined_runs"] != defined * len(report["behavior_seeds"]):
        raise ValueError("Unpaired bridge ADE denominator")
    rows = [
        {
            "dataset": "highD",
            "mode": mode,
            "windows": defined,
            "source": str(path.relative_to(PROJECT_ROOT)),
            "ade_m": summary[key]["ADE_scene_mean_m"] if key else float("nan"),
            "scope": "diagnosed_test_npc_scene_mean" if key else "unavailable",
            "unique_scenes": report["unique_scenes"],
            "rerun": report["newly_replayed_scenes"],
            "reused": report["unchanged_scenes_reused"],
        }
        for mode, key in zip(MODES, ("tracker", "takeover_all_seeds", None), strict=True)
    ]
    for domain in DOMAINS[1:]:
        if domain == "rounD":
            source = ROOT / domain / "world_evaluation/causal_response_fixed/factual_summary.csv"
            summary = pd.read_csv(source).set_index("mode")
            ade = summary.ade_observed_m.to_dict()
            windows = summary.windows.to_dict()
        else:
            source = ROOT / domain / "world_evaluation/test_fixed/test_report.json"
            report = json.loads(source.read_text())
            ade = {mode: report["factual_by_mode"][mode]["background_ade_m"] for mode in MODES}
            windows = dict.fromkeys(MODES, report["factual_windows"])
        rows.extend(
            {
                "dataset": domain,
                "scope": "fixed_test",
                "mode": mode,
                "ade_m": ade[mode],
                "windows": windows[mode],
                "source": str(source.relative_to(PROJECT_ROOT)),
            }
            for mode in MODES
        )
    return pd.DataFrame(rows)


def factual(plt):
    metrics = factual_metrics()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.05), sharey=False)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.05, top=0.86, wspace=0.22, hspace=0.38)
    for ax, domain in zip(axes.flat, DOMAINS, strict=True):
        rows = metrics.loc[metrics.dataset.eq(domain)].set_index("mode").loc[list(MODES)]
        (windows,) = rows.windows.unique()
        values = rows.ade_m.to_numpy()
        ax.bar(range(len(MODES)), values, color=COLORS, width=0.57)
        for i, value in enumerate(values):
            ax.annotate(
                "N/A" if pd.isna(value) else f"{value:.5f}" if domain == "highD" else f"{value:.3f}",
                (i, 0 if pd.isna(value) else value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        ax.set(
            title=f"{domain} · {windows:,} windows",
            xticks=[],
            xlim=(-0.55, 2.55),
            ylim=(0, 0.056 if domain == "highD" else 7.15),
        )
        style_axes(ax, grid=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("NPC position ADE (m)")
    fig.legend(
        handles=[Patch(facecolor=color, label=label) for color, label in zip(COLORS, LABELS, strict=True)],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
        ncols=3,
    )
    path, qa = save_audited_panels(fig, list(axes.flat), OUTPUT / "factual_reference_preservation.png")
    lane_change_supplement().to_csv(OUTPUT / "highD_lane_change_supplement.csv", index=False)
    metrics.to_csv(OUTPUT / "factual_reference_preservation.csv", index=False)
    plt.close(fig)
    return path, qa


def spatial_control(plt):
    rows = []
    for domain in DOMAINS[1:]:
        if domain == "rounD":
            source = ROOT / domain / "world_evaluation/causal_response_fixed/paired_interaction_audit.json"
            data = json.loads(source.read_text())
            cases, added = data["negative_windows"], data["spatial_added_handover"]
        else:
            source = ROOT / domain / "world_evaluation/test_fixed/test_report.json"
            data = json.loads(source.read_text())["controlled_by_stimulus"]["spatial_negative"]
            cases = data["executable_stimulus_cases"]
            added = round(cases * data["added_handover_rate"])
            if not np.isclose(added / cases, data["added_handover_rate"]):
                raise ValueError("Spatial control rate does not match the count")
        rows.append(
            {
                "dataset": domain,
                "added_handovers": added,
                "eligible_trials": cases,
                "added_rate": added / cases,
                "source": str(source.relative_to(PROJECT_ROOT)),
            }
        )
    metrics = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_WIDTH, 2.40))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.14, top=0.92)
    x = np.arange(len(metrics))
    ax.bar(x, 100 * metrics.added_rate, width=0.52, color=REAL_COLOR)
    for i, row in enumerate(metrics.itertuples(index=False)):
        ax.annotate(
            f"{row.added_handovers}/{row.eligible_trials:,}",
            (i, 100 * row.added_rate),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set(
        xticks=x,
        xticklabels=metrics.dataset,
        ylim=(0, 3),
        ylabel="Added target handovers (%)",
    )
    style_axes(ax, grid=False)
    path, qa = save_audited_panels(fig, [ax], OUTPUT / "spatial_handover_control.png")
    metrics.to_csv(OUTPUT / "spatial_handover_control.csv", index=False)
    plt.close(fig)
    return path, qa


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt = manuscript_pyplot()
    for render in (factual, spatial_control):
        path, _ = render(plt)
        print(path)


if __name__ == "__main__":
    main()
