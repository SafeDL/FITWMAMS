"""Literature-aligned validity figures from completed, immutable traffic runs.

Only reaggregate saved observations. No model inference, simulation or fitting.
Use the existing Python/Times New Roman rendering and geometry-audit workflow.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hierarchical_world_model.highD import plot_current_traffic_evidence as p
from hierarchical_world_model.src.npc_experiments.metrics import FEATURE_EDGES

CONTEXT = ROOT / "results/hierarchical_world_model/highD/evidence/interaction"
LAYOUTS = [
    "free_driving",
    "car_following",
    "ego_cut_in",
    "lane_change_none",
    "lane_change_front",
    "lane_change_rear",
    "lane_change_both",
]
LAYOUT_LABELS = [
    "Free",
    "Following",
    "Cut-in",
    "LC: none",
    "LC: front",
    "LC: rear",
    "LC: both",
]
GROUPS = ["braking", "cut_in", "closing_cut_in", "acceleration", "corridor_release"]


def context_label(ax, label):
    text = ax.text(
        0.5, 1.08, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5
    )
    text.set_gid("necessary-context")


def distribution_evolution():
    rows = p.road_histograms()
    observed = {
        (r["recording"], r["direction"], r["repeat"]): r
        for r in rows
        if r["series"] == "real"
    }
    recs = sorted({r["recording"] for r in rows})
    for (rec, direction, _), row in observed.items():
        for feature in ("speed", "headway"):
            np.testing.assert_array_equal(
                row["window_" + feature],
                observed[rec, direction, 0]["window_" + feature],
            )
    density_rows, drift_rows, drift_summary = [], [], []
    fig, axes = p.canvas(2, 3, 4.2, top=0.83, bottom=0.13, hspace=0.48, wspace=0.47)
    for row_index, feature in enumerate(["speed", "headway"]):
        edges = FEATURE_EDGES[feature][1:-1]
        for col, (phase, indices) in enumerate(
            [("early", slice(0, 3)), ("late", slice(9, 12))]
        ):
            ax = axes[row_index, col]
            for series, color, line, name in p.ROAD_SERIES:
                records = []
                for rec in recs:
                    hist = np.stack(
                        [
                            r["window_" + feature][indices].sum(0)
                            for r in rows
                            if r["series"] == series
                            and r["recording"] == rec
                            and (series != "real" or r["repeat"] == 0)
                        ]
                    )
                    valid = hist.sum(-1) > 0
                    assert valid.all(), (
                        "Empty 30 s density: record an exclusion before plotting"
                    )
                    records.append((hist / hist.sum(-1, keepdims=True)).mean(0))
                mean, ci = p.cluster_band(np.stack(records))
                density, lo, hi = (
                    mean[1:-1] / np.diff(edges),
                    ci[0, 1:-1] / np.diff(edges),
                    ci[1, 1:-1] / np.diff(edges),
                )
                ax.fill_between(
                    edges,
                    np.r_[lo, lo[-1]],
                    np.r_[hi, hi[-1]],
                    step="post",
                    color=color,
                    alpha=0.10,
                    lw=0,
                )
                ax.stairs(density, edges, color=color, ls=line, lw=1.3, label=name)
                for left, right, mass, value, low, high in zip(
                    edges[:-1], edges[1:], mean[1:-1], density, lo, hi
                ):
                    density_rows.append(
                        dict(
                            feature=feature,
                            phase=phase,
                            series=series,
                            bin_left=left,
                            bin_right=right,
                            probability=mass,
                            density=value,
                            low=low,
                            high=high,
                            underflow=mean[0],
                            overflow=mean[-1],
                            recordings=len(recs),
                            road_conditions=18,
                            simulation_runs=0 if series == "real" else 288,
                        )
                    )
            ax.set(
                xlabel="Speed (m/s)" if feature == "speed" else "Time headway (s)",
                xlim=(edges[0], edges[-1]),
                ylim=(0, None),
            )
            if col == 0:
                ax.set_ylabel(
                    "Density (s/m)" if feature == "speed" else "Density (1/s)"
                )
            if row_index == 0:
                context_label(ax, "0–30 s" if col == 0 else "90–120 s")
        ymax = max(ax.get_ylim()[1] for ax in axes[row_index, :2])
        for ax in axes[row_index, :2]:
            ax.set_ylim(0, ymax)
        ax = axes[row_index, 2]
        for j, (series, color, line, name) in enumerate(p.ROAD_SERIES[1:]):
            run_rows = []
            for r in rows:
                if r["series"] != series:
                    continue
                real = observed[r["recording"], r["direction"], r["repeat"]]
                left, right = r["window_" + feature], real["window_" + feature]
                valid = (left.sum(-1) > 0) & (right.sum(-1) > 0)
                value = np.full(12, np.nan)
                value[valid] = jensenshannon(left[valid], right[valid], axis=-1) ** 2
                run_rows.append((r["recording"], value))
            # Match the established estimator: valid windows -> repeats/directions
            # within recording -> early/late window means -> recording-equal effect.
            values = np.stack(
                [
                    np.nanmean(np.stack([v for rec, v in run_rows if rec == r]), axis=0)
                    for r in recs
                ]
            )
            assert np.isfinite(values).all()
            early, late = values[:, :3].mean(1), values[:, 9:].mean(1)
            delta = late - early
            mean, ci = p.cluster_band(delta[:, None])
            ax.barh(j, mean[0], height=0.48, color=color)
            for rec, first, last, change in zip(recs, early, late, delta):
                drift_rows.append(
                    dict(
                        feature=feature,
                        series=series,
                        recording=rec,
                        early_jsd=first,
                        late_jsd=last,
                        delta_jsd=change,
                    )
                )
            drift_summary.append(
                dict(
                    feature=feature,
                    series=series,
                    early_jsd=early.mean(),
                    late_jsd=late.mean(),
                    delta_jsd=mean[0],
                    low=ci[0, 0],
                    high=ci[1, 0],
                    recordings=9,
                    empty_paired_run_windows=sum(
                        np.isnan(v).sum() for _, v in run_rows
                    ),
                )
            )
        ax.axvline(0, color=p.GREY, ls=":", lw=0.7)
        ax.set(
            yticks=[0, 1],
            yticklabels=["Original", "History"],
            ylim=(1.55, -0.55),
            xlabel="Late − early JSD",
        )
        if row_index == 0:
            context_label(ax, "Within-recording drift")
    for ax, letter in zip(axes.flat, "abcdef"):
        p.heading(ax, letter, "")
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=l, label=n) for _, c, l, n in p.ROAD_SERIES
        ],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=3,
    )
    p.table("long_horizon_phase_densities.csv", pd.DataFrame(density_rows))
    p.table("long_horizon_recording_drift.csv", pd.DataFrame(drift_rows))
    p.table("long_horizon_drift_summary.csv", pd.DataFrame(drift_summary))
    p.save(
        fig,
        axes,
        "long_horizon_distribution_evolution",
        "supporting_diagnostics/long_horizon",
        "Distribution shape and temporal drift of autonomous traffic. (a,b) Speed and (d,e) time-headway densities during 0–30 s and 90–120 s. Each run pools its three 10 s count histograms and normalizes with underflow/overflow retained, then repeats and directions are averaged within recording. Finite-bin densities therefore need not integrate to one. Shading is a pointwise 95% interval from 2,000 recording-cluster bootstrap draws. Observed highD is counted once, not once per policy. (c,f) Late-minus-early change in matched-window natural-log JSD: run distances are first averaged within recording at each 10 s window, then the last/first three windows are averaged. Bars show recording-equal means. The source tables give the nine recording effects and 95% cluster intervals. This JSD estimator differs from the distance between the displayed pooled densities. Both policies have 288 completed 120 s runs; no warm-up is discarded. The paired drift is descriptive and is not an equivalence test or a proof of stationarity. Inspired by the distribution comparisons in Yan et al., IEEE T-ITS 2025, Fig. 7; all plotted data are this project's saved highD-conditioned runs.",
    )


def spacing_response():
    frame = p.load_csv(p.SOURCE / "controlled_all_metrics.csv")
    assert (
        len(frame) == 147 and frame.groupby(["layout", "gap_m", "mode"]).ngroups == 63
    )
    assert frame.groupby(["layout", "gap_m", "mode"]).size().to_dict() == {
        (layout, gap, mode): (1 if mode == "tracker" else 3)
        for layout in LAYOUTS
        for gap in [12, 24, 36]
        for mode in p.MODE
    }
    cells = (
        frame.groupby(["layout", "gap_m", "mode"]).mean(numeric_only=True).reset_index()
    )
    p.table("context_spacing_cell_metrics.csv", cells)
    fig, axes = p.canvas(2, 3, 4.8, top=0.87, bottom=0.13, hspace=0.28, wspace=0.16)
    fig.subplots_adjust(left=0.17, right=0.88)
    cmap = LinearSegmentedColormap.from_list(
        "response_fraction", ["#FAF8F5", "#F9C084", p.ORANGE]
    )
    for row, metric in enumerate(["action_response", "collision"]):
        for col, mode in enumerate(p.MODE):
            ax = axes[row, col]
            data = (
                cells[cells["mode"] == mode]
                .pivot(index="layout", columns="gap_m", values=metric)
                .loc[LAYOUTS, [12, 24, 36]]
            )
            assert data.notna().all().all()
            mesh = ax.imshow(
                data.to_numpy() * 100,
                aspect="auto",
                cmap=cmap,
                vmin=0,
                vmax=100,
                interpolation="nearest",
            )
            ax.grid(False)
            ax.set(
                xticks=range(3),
                xticklabels=[12, 24, 36],
                yticks=range(7),
                yticklabels=LAYOUT_LABELS if col == 0 else [],
                xlabel="Initial gap (m)" if row == 1 else "",
            )
            ax.tick_params(axis="both", length=0)
            for boundary in np.arange(0.5, 7, 1):
                ax.axhline(boundary, color="white", lw=1)
            for boundary in [0.5, 1.5]:
                ax.axvline(boundary, color="white", lw=1)
            if row == 0:
                context_label(ax, p.LABEL[mode])
            if col == 0:
                ax.set_ylabel("Action change" if row == 0 else "Contact", labelpad=5)
            p.heading(ax, chr(97 + row * 3 + col), "")
    cax = fig.add_axes([0.91, 0.24, 0.014, 0.48])
    fig.colorbar(mesh, cax=cax, ticks=[0, 50, 100], label="Runs (%)")
    p.save(
        fig,
        axes,
        "contextual_response_by_spacing",
        "interactive_response",
        "Complete topology-by-spacing response map. Columns compare reference tracking, selective handover (full model), and always-autonomous control. Top: the target NPC exhibits a sustained paired action change, defined by acceleration difference of at least 0.2 m/s² in either direction or yaw-rate difference of at least 0.01 rad/s for three consecutive frames, before either paired member's first contact. Bottom: any scene collision during the full intervention run. All seven layouts and all three predeclared body-gap levels are shown, with one tracker pair and three technical-repeat pairs per cell (147 pairs, 294 integrations). Colors are observed fractions within fixed cells, not population probabilities; no cells are interpolated and no confidence intervals are inferred from seeds. LC labels describe the target lane's neighbors; free and empty-lane layouts use spatially remote stimuli. The source design, speeds, stimulus signs and future NPC reference are unchanged. For the full model, collisions occur only in the 12 m rear-neighbor cell; always-autonomous does not execute the prescribed future lane changes. The observed cut-in uses equal initial speeds and differs from the highD closing-cut-in protocol. Scenario taxonomy follows the descriptive logic of NDE Fig. 3; the finite controlled experiment is this project's own design.",
    )


def response_timing():
    process = p.load_csv(CONTEXT / "handover_process/paired_process.csv")
    frame = process[
        (process.dataset == "highd") & (process.scope == "original_pressure")
    ].copy()
    assert len(frame) == 301
    full = frame[frame["mode"] == "history_full"].copy()
    labels = ["Brake", "Weak cut-in", "Closing cut-in", "Accel.", "Release"]
    fig, axes = p.canvas(2, 2, 4.85, top=0.84, bottom=0.12, wspace=0.70, hspace=0.50)
    fig.subplots_adjust(left=0.125)
    timing_rows = []
    for ax, metric, xlabel in (
        (axes[0, 0], "constraint_to_handover_s", "Constraint to handover (s)"),
        (axes[0, 1], "handover_to_action_s", "Handover to action (ms)"),
    ):
        ax.grid(False)
        for i, group in enumerate(GROUPS):
            subset = full[
                (full.group == group) & ~full.natural_autonomy_before_stimulus
            ].dropna(subset=[metric])
            if len(subset):
                mean, ci = p.ci_mean(subset, metric)
                scale = 1000 if metric == "handover_to_action_s" else 1
                value = mean * scale
                ax.barh(i, value, height=0.50, color=p.ORANGE)
                if value == 0:
                    ax.annotate("0", (0, i), xytext=(4, 0), textcoords="offset points",
                                va="center", fontsize=8, gid="necessary-observed-zero")
                timing_rows.append(
                    {
                        "group": group,
                        "metric": metric,
                        "mean": mean,
                        "ci_low": None if ci is None else ci[0],
                        "ci_high": None if ci is None else ci[1],
                        "valid_pairs": len(subset),
                        "valid_events": subset.event_id.nunique(),
                        "all_pairs": len(full[full.group == group]),
                    }
                )
            else:
                ax.text(0.11, i, "No paired time", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=8, color=p.GREY, gid="necessary-missing-time")
                timing_rows.append(
                    {
                        "group": group,
                        "metric": metric,
                        "mean": None,
                        "valid_pairs": 0,
                        "valid_events": 0,
                        "all_pairs": len(full[full.group == group]),
                    }
                )
        ax.axvline(0, color=p.GREY, lw=0.6)
        ax.set(yticks=range(5), yticklabels=labels, xlabel=xlabel, ylim=(4.6, -0.6))
    ax = axes[1, 0]
    status_rows = []
    left = np.zeros(5)
    for category, color in (
        ("Detected", p.ORANGE),
        ("No change observed", "#DDDDDD"),
        ("Contact-limited", "#555555"),
    ):
        values = []
        for group in GROUPS:
            subset = full[full.group == group].copy()
            condition = (
                subset.action_s.notna()
                if category == "Detected"
                else subset.action_s.isna() & (subset.paired_precontact_steps >= 149)
                if category == "No change observed"
                else subset.action_s.isna() & (subset.paired_precontact_steps < 149)
            )
            subset["fraction"] = condition.astype(float)
            value = subset.groupby("event_id").fraction.mean().mean() * 100
            values.append(value)
            status_rows.append(
                {
                    "group": group,
                    "category": category,
                    "fraction": value / 100,
                    "pairs": int(condition.sum()),
                    "all_pairs": len(subset),
                    "events": subset.event_id.nunique(),
                }
            )
        ax.barh(
            range(5),
            values,
            left=left,
            height=0.58,
            color=color,
            edgecolor=p.GREY,
            linewidth=0.4,
            label=category,
        )
        left += values
    np.testing.assert_allclose(left, 100)
    ax.set(
        yticks=range(5),
        yticklabels=labels,
        xlabel="Full-model events (%)",
        xlim=(0, 100),
        ylim=(4.6, -0.6),
        xticks=[0, 50, 100],
    )
    ax.grid(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.28),
        ncol=1,
        fontsize=7,
        labelspacing=0.15,
        handlelength=1.3,
    )
    ax = axes[1, 1]
    curves = []
    times = np.arange(125) * 0.04
    for mode in p.MODE:
        subset = frame[frame["mode"] == mode].copy()
        y, lo, hi = [], [], []
        for time in times:
            subset["detected"] = subset.action_s.notna() & (
                subset.action_s <= time + 1.0 + 1e-8
            )
            mean, ci = p.ci_mean(subset, "detected")
            y.append(mean * 100)
            lo.append(ci[0] * 100)
            hi.append(ci[1] * 100)
            curves.append(
                {
                    "mode": mode,
                    "time_from_stimulus_s": time,
                    "fraction": mean,
                    "low": ci[0],
                    "high": ci[1],
                    "events": subset.event_id.nunique(),
                    "pairs": len(subset),
                }
            )
        ax.fill_between(
            times, lo, hi, color=p.COLOR[mode], alpha=0.09, lw=0, step="post"
        )
        ax.step(
            times,
            y,
            where="post",
            color=p.COLOR[mode],
            ls=p.LINE[mode],
            label=p.LABEL[mode],
        )
    ax.set(
        xlabel="Time from stimulus (s)",
        ylabel="Detected action change (%)",
        xlim=(0, 5),
        ylim=(-3, 103),
        yticks=[0, 50, 100],
    )
    for letter, ax in zip("abcd", axes.flat):
        p.heading(ax, letter, "")
    fig.legend(
        handles=p.method_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
    )
    p.table("handover_timing_decomposition.csv", pd.DataFrame(timing_rows))
    p.table("pressure_response_observation_counts.csv", pd.DataFrame(status_rows))
    p.table("pressure_response_detection_curves.csv", pd.DataFrame(curves))
    p.save(
        fig,
        axes,
        "paired_response_timing_and_observation",
        "interactive_response",
        "Target-specific handover and action timing in all saved highD pressure pairs. (a) Signed elapsed time from the first observable geometric/motion constraint to the target handover. (b) Handover to the first sustained own-mode action difference. Bars summarize pairs with both required times after excluding natural-pair autonomy before stimulus. Zero labels mark same-step timing and missing times are labeled separately. The source table gives valid and full denominators and 95% recording-cluster intervals from 2,000 resamples, event equal after repeats. (c) All full-model events, including no handover, no action and contact truncation; the denominator never shrinks to responders. (d) Cumulative observed action-change fraction over all 43 predeclared pressure specifications (27 source scenes): reference tracking/full/always-autonomous have 43/129/129 own-mode pairs. Shading is a pointwise recording-cluster interval, not a human reaction-time distribution or Kaplan-Meier estimate. The five groups contain 9/7/9/9/9 specifications. Constraint rules use actual body-corridor intrusion/departure and observable ego acceleration/deceleration; handover may anticipate these thresholds, so signed differences are retained. Actions[k] use state prefix[k], and detection ends before either paired member first contacts. Each mode is compared with its own natural pair; cross-mode common-prefix flags are also saved. Qualified opportunity, controlled topology and Val forced-target diagnostics are separately retained in the numeric report. These timings distinguish reference-admission delay from executed-action onset and do not supply a unique correct human response.",
    )


def main():
    p.style()
    p.write_json(
        p.EVIDENCE / "validity_figure_contract.json",
        {
            "scope": "Autonomous long-horizon naturalness and component interaction capability only; downstream ADS benefits belong to the third method component.",
            "backend": "Python, existing matplotlib workflow",
            "export": "7.2 inch, 300 dpi PNG, genuine Times New Roman",
            "new_simulation_runs": 0,
            "model_changes": False,
            "figures": {
                "long_horizon_distribution_evolution": "Early/late distribution shapes plus within-recording paired drift; separates shape from temporal change.",
                "contextual_response_by_spacing": "All 21 prescribed topology-gap cells and all modes; do not hide short-gap failures in marginal averages.",
                "paired_response_timing_and_observation": "Timing against all pairs, with contact-limited observations visible; prevents responder-only latency interpretation.",
            },
            "adaptation": "Original plots using existing project style; literature supplies experimental organization, never artwork or numerical data.",
            "uncertainty": "Nine-recording cluster bootstrap, 2000 resamples for natural distributions and highD event summaries; fixed controlled cells descriptive only.",
            "source_mapping": "Saved window counts to normalized densities/JSD; saved paired metrics to cell means and empirical detection curves; all exclusions documented in captions.",
        },
    )
    for function in (distribution_evolution, spacing_response, response_timing):
        function()
    p.record(Path(__file__))
    p.record(Path(p.__file__))
    p.record(ROOT / "hierarchical_world_model/src/npc_experiments/metrics.py")
    p.save_indexes()


if __name__ == "__main__":
    main()
