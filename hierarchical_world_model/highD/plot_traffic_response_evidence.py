"""Render the frozen real-condition evidence and revised handover process."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hierarchical_world_model.highD import plot_current_traffic_evidence as p
from hierarchical_world_model.highD.plot_traffic_validity import response_timing
from hierarchical_world_model.src.evaluation.response.data import CLASSES, OUT

EVIDENCE = p.EVIDENCE


def behavior():
    summary = p.load_csv(OUT / "summary.csv")
    distribution = p.load_csv(OUT / "action_distribution_events.csv")
    fig, axes = p.canvas(2, 2, 4.65, top=0.86, bottom=0.12, hspace=0.52, wspace=0.53)
    colors = {"observed": p.INK, "frozen": p.ORANGE, "idm_mobil": p.BLUE}
    labels = {
        "observed": "Observed",
        "frozen": "Frozen autonomous policy",
        "idm_mobil": "Calibrated IDM/MOBIL",
    }
    ax = axes[0, 0]
    edges = np.linspace(-8, 4, 97)
    mid = (edges[1:] + edges[:-1]) / 2
    rows = []
    for mode in ("observed", "frozen", "idm_mobil"):
        s = distribution[distribution["mode"] == mode].groupby("bin").mass.mean()
        values = s.reindex(range(1, 97)).to_numpy() / 0.125
        ax.step(
            mid,
            values,
            where="mid",
            color=colors[mode],
            lw=1.25,
            ls="--" if mode == "idm_mobil" else "-",
            label=labels[mode],
        )
        for x, y in zip(mid, values):
            rows.append({"mode": mode, "acceleration_mps2": x, "density": y})
    ax.set(xlabel="Acceleration (m/s²)", ylabel="Density (s²/m)", xlim=(-8, 4))
    p.table("acceleration_density.csv", pd.DataFrame(rows))
    ax = axes[0, 1]
    short_labels = ["Free", "Follow −", "Follow +", "Cut-in", "LC cue", "Release"]
    for j, mode in enumerate(("idm_mobil", "frozen")):
        s = summary[
            (summary.protocol == "observed")
            & (summary.variable == "acceleration")
            & (summary.metric == "crps")
            & (summary["mode"] == mode)
        ].set_index("class")
        for i, cls in enumerate(CLASSES):
            r = s.loc[cls]
            ax.bar(i + (j - 0.5) * 0.25, r["mean"], width=0.23, color=colors[mode])
    ax.set(
        xticks=range(6),
        xticklabels=short_labels,
        ylabel="Action CRPS (m/s²)",
        ylim=(0, None),
        xlim=(-0.6, 5.6),
    )
    ax.tick_params(axis="x", labelrotation=30)
    for ax, variable, unit in ((axes[1, 0], "speed", "m/s"), (axes[1, 1], "gap", "m")):
        for mode in ("idm_mobil", "frozen"):
            s = summary[
                (summary["class"] == "all")
                & (summary.protocol == "rollout")
                & (summary.variable == variable)
                & (summary.metric == "crps")
                & (summary["mode"] == mode)
            ].sort_values("horizon_s")
            ax.plot(
                s.horizon_s,
                s["mean"],
                color=colors[mode],
                marker="s" if mode == "idm_mobil" else "o",
                ls="--" if mode == "idm_mobil" else "-",
            )
            ax.fill_between(s.horizon_s, s.ci_low, s.ci_high,
                            color=colors[mode], alpha=0.15, linewidth=0)
        ax.set(
            xlabel="Horizon (s)",
            ylabel=f"{'Speed' if variable == 'speed' else 'Front-gap'} CRPS ({unit})",
            xticks=[1, 3, 5.96],
            xticklabels=["1", "3", "5.96"],
            ylim=(0, None),
        )
    for letter, ax in zip("abcd", axes.flat):
        p.heading(ax, letter, "")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=colors[m],
                lw=1.4,
                ls="--" if m == "idm_mobil" else "-",
                label=labels[m],
            )
            for m in ("observed", "frozen", "idm_mobil")
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
    )
    p.save(
        fig,
        axes,
        "real_conditioned_short_horizon_behavior",
        "natural_traffic",
        "Real-condition validation of the frozen autonomous policy. (a) Event-equal acceleration densities under observed current state and causal history; all 270 Test physical events, 45 per class across nine recordings, remain in the mean. Each event first averages its time points and 32 model realizations; overflow masses are retained in source tables. (b) Final acceleration empirical CRPS by source-defined traffic condition. Follow −/+ denote observed leader deceleration/acceleration, without selecting successful follower responses. LC cue denotes current causal lateral evidence, not a confirmed future lane change. (c,d) Endpoint speed and front-body-gap CRPS after target-only autonomous execution on the actual HighwayEnv road and project dynamics; neighbors follow their contemporaneous logs. Bars and lines show event-equal means. The numeric report gives 95% recording-cluster intervals from 2,000 paired resamples, displayed as shading along the horizon curves. Speed denominators at 1/3/5.96 s are 270/255/203; gap denominators are 212/154/80. The common contact-free prefix includes all 32 samples, baseline and source; gap additionally requires the same physical leader in every realization. The deterministic baseline uses calibrated IDM/MOBIL decisions with the shared frozen maneuver executor and limits, without learned action residual or lane-choice hazard. These are observed-condition scores and conditional reconstruction, not ADS-induced human counterfactual prediction. Nominal 90% longitudinal action coverage is 75.42%; lateral dispersion, offroad runs and collisions remain in the companion table and report. The split was previously used for development diagnostics; these results are frozen regression evidence.",
    )


def main():
    p.style()
    p.write_json(
        EVIDENCE / "behavior_figure_contract.json",
        {
            "backend": "Python; style-only inheritance from existing project figures",
            "export": "7.2in, 300 dpi PNG, genuine Times New Roman; temporary PDF geometry only",
            "archetype": "quantitative grid",
            "real_conditioned_short_horizon_behavior": {
                "question": "Does the actual frozen policy have observed short-horizon behavioral support?",
                "panels": [
                    "observed action distribution",
                    "condition-specific paired scoring",
                    "speed propagation",
                    "same-leader geometry propagation",
                ],
            },
            "paired_response_timing_and_observation": {
                "question": "Where does selective response occur or fail in the stimulus-handover-action process?",
                "panels": [
                    "constraint-to-handover",
                    "handover-to-action",
                    "full cohort outcomes",
                    "detected-by-time fraction with fixed denominator",
                ],
            },
            "statistics": "event equal; 2000 recording-cluster resamples; source-only classes; technical draws not new events",
        },
    )
    behavior()
    response_timing()
    p.record(Path(__file__))
    p.record(ROOT / "hierarchical_world_model/highD/plot_traffic_validity.py")
    p.record(ROOT / "hierarchical_world_model/highD/plot_current_traffic_evidence.py")
    p.save_indexes()


if __name__ == "__main__":
    main()
