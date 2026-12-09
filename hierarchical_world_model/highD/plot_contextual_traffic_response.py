"""Plot executed topology cases and literature-aligned component diagnostics."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hierarchical_world_model.highD import plot_current_traffic_evidence as p
from hierarchical_world_model.highD.evaluate_contextual_traffic_response import (
    LAYOUTS,
    MODES,
    OUT,
    first_contact,
    sha,
)
from hierarchical_world_model.src.npc_experiments.lateral import lane_events

LABELS = [
    "Free",
    "Following",
    "Cut-in",
    "LC: none",
    "LC: front",
    "LC: rear",
    "LC: both",
]
EVIDENCE = p.EVIDENCE
CAPTIONS = {}


def prepare():
    p.style()
    p.SOURCE.mkdir(parents=True, exist_ok=True)
    p.write_json(
        EVIDENCE / "context_figure_contract.json",
        {
            "core_conclusion": "Selective response depends on traffic constraints; preserve applicable references and report unhandled rear-neighbor pressure without ranking by collision alone.",
            "evidence": {
                "controlled_traffic_topologies": "Executed physical layout and controlled factorial design",
                "controlled_topology_response": "All modes, layouts and spacing levels; no human counterfactual labels",
                "selective_interaction_and_progress": "Saved highD pairs: fraction of NPCs handed over and within-mode progress changes",
                "context_dependent_lane_change": "Same prescribed maneuver under empty, front-blocked and rear-approaching target lanes",
            },
            "backend": "python",
            "export": "300 dpi PNG,7.2in,Times New Roman,blue/orange, external captions",
            "statistics": "highD event-equal means and2000 recording-cluster intervals when>=3recordings; constructed fixed cells have no population intervals",
        },
    )


def controlled_details():
    f = p.load_csv(OUT / "controlled/paired_event_metrics.csv")
    rows = []
    for r in f.itertuples():
        path = OUT / "controlled/runs" / r.mode / str(r.seed) / (r.event_id + ".npz")
        trace = p.load_npz(path)
        source = p.load_npz(OUT / "controlled/source" / (r.event_id + ".npz"))
        row = {"event_id": r.event_id, "mode": r.mode, "seed": r.seed}
        for arm in ("natural", "intervention"):
            t = {
                k[len(arm) + 1 :]: v
                for k, v in trace.items()
                if k.startswith(arm + "_")
            }
            state = np.concatenate([t["initial_states"][None], t["states"]])
            end = first_contact(t)
            events, _, _ = lane_events(
                state[: end + 1],
                source["agent_valid"][24 : 25 + end],
                np.array([0, 3.6, 7.2]),
                source["vehicle_dimensions"],
            )
            row[arm + "_target_completed_precontact"] = any(
                e["vehicle"] == 1 and e["completed"] and e["direction"] == 1
                for e in events
            )
            row[arm + "_target_terminal_y_m"] = float(state[-1, 1, 1])
        rows.append(row)
    result = f.merge(
        pd.DataFrame(rows), on=["event_id", "mode", "seed"], validate="one_to_one"
    )
    p.table("controlled_all_metrics.csv", result)
    g = (
        result.groupby(["layout", "gap_m", "mode"])
        .mean(numeric_only=True)
        .reset_index()
    )
    p.table("controlled_cell_means.csv", g)
    return result, g


def topologies():
    # These are snapshots of the saved executed design, not a mechanism cartoon.
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 4.1))
    fig.subplots_adjust(
        left=0.07, right=0.97, top=0.91, bottom=0.10, hspace=0.9, wspace=0.26
    )
    for i, (layout, ax) in enumerate(zip(LAYOUTS, axes.flat)):
        s = p.load_npz(OUT / "controlled/source" / f"constructed_{layout}_gap12.npz")
        state = s["agent_states"][24]
        for lane in (-1.8, 9):
            ax.axhline(lane, color=p.GREY, lw=0.7)
        for boundary in (1.8, 5.4):
            ax.axhline(boundary, color=p.GREY, lw=0.6, ls="--")
        for actor in np.flatnonzero(s["agent_valid"][24]):
            x, y = state[actor, :2]
            color = p.BLUE if actor == 0 else (p.ORANGE if actor == 1 else p.GREY)
            ax.add_patch(
                Rectangle(
                    (x - 2.4, y - 0.95),
                    4.8,
                    1.9,
                    facecolor=color,
                    edgecolor="white",
                    lw=0.6,
                )
            )
            arrow = ax.annotate(
                "",
                xy=(x + 6, y),
                xytext=(x + 2.4, y),
                arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
            )
            arrow.set_gid("necessary-motion")
        if layout.startswith("lane_change"):
            arrow = ax.annotate(
                "",
                xy=(0, 3.6),
                xytext=(0, 0.95),
                arrowprops=dict(arrowstyle="->", color=p.ORANGE, lw=0.9),
            )
            arrow.set_gid("necessary-maneuver")
        elif layout == "ego_cut_in":
            x = state[0, 0]
            arrow = ax.annotate(
                "",
                xy=(x, 0),
                xytext=(x, 2.65),
                arrowprops=dict(arrowstyle="->", color=p.BLUE, lw=0.9),
            )
            arrow.set_gid("necessary-maneuver")
        ax.set(xlim=(-25, 25), ylim=(-2.1, 9.3), xticks=[-20, 0, 20], yticks=[])
        ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
        # Equal metric aspect; common axis box dimensions are checked at render.
        ax.set_aspect("equal", adjustable="box")
        p.heading(ax, chr(97 + i), "")
        text = ax.text(
            0.5,
            1.10,
            LABELS[i],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
        )
        text.set_gid("necessary-context")
        if i >= 5:
            ax.set_xlabel("Longitudinal position (m)")
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(
        handles=[
            Line2D([], [], color=p.BLUE, lw=4, label="Scripted ego"),
            Line2D([], [], color=p.ORANGE, lw=4, label="Target NPC"),
            Line2D([], [], color=p.GREY, lw=4, label="Other NPC"),
        ],
        loc="center",
        frameon=False,
        fontsize=8,
    )
    caption = "Controlled traffic topologies. Initial snapshots of seven fully specified mechanism layouts at the 12 m body-gap level, at 25 m/s, with 4.8 m by 1.9 m bodies and 3.6 m lanes. Arrows show initial forward motion and prescribed lane-change direction, not measured responses. The same layouts are executed at 12, 24 and 36 m body gaps. Ego brakes in following/front/both cases, accelerates in the rear case, and enters the target lane in the cut-in case; free and no-neighbor cases use remote ego braking as spatial negative controls. NPC lane-change references are prescribed analytic paths; these cases are neither highD samples nor counterfactual human labels. Three control modes and own-mode natural/intervention pairing are evaluated for every cell."
    p.save(
        fig,
        list(axes.flat)[:7],
        "controlled_traffic_topologies",
        "interactive_response",
        caption,
    )


def topology_metrics(cells):
    fig, axes = p.canvas(2, 2, 5.4, top=0.90, bottom=0.10, wspace=0.62, hspace=0.28)
    metrics = [
        ("action_response", "Action response (%)", 100),
        ("related_fraction_precontact", "Autonomous ownership (%)", 100),
        ("collision", "Collision runs (%)", 100),
        ("progress_m", "NPC progress (m)", 1),
    ]
    for ax, letter, (metric, label, scale) in zip(axes.flat, "abcd", metrics):
        for j, mode in enumerate(MODES):
            for i, layout in enumerate(LAYOUTS):
                values = (
                    cells[(cells.layout == layout) & (cells["mode"] == mode)][metric]
                    * scale
                )
                center = values.mean()
                y = i + (j - 1) * 0.19
                ax.barh(y, center, height=0.17, color=p.COLOR[mode], lw=0)
        p.heading(ax, letter, "")
        ax.set(yticks=range(7), yticklabels=LABELS, ylim=(6.6, -0.6), xlabel=label)
        if scale == 100:
            ax.set(xlim=(0, 105), xticks=[0, 50, 100])
        else:
            ax.set(xlim=(0, 160), xticks=[0, 50, 100, 150])
    axes[0, 0].legend(
        handles=[Patch(facecolor=p.COLOR[m], label=p.LABEL[m]) for m in MODES],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        bbox_transform=fig.transFigure,
        ncol=3,
    )
    caption = "Context-dependent response under the controlled topology design. (a) Sustained paired action change of the target NPC. (b) Fraction of NPCs under autonomous ownership before either paired member first contacts another vehicle; always-autonomous ownership is 100% by definition. (c) All-scene collision runs. (d) Mean full-horizon NPC longitudinal progress, including collision outcomes. Bars average the three predeclared gap cells after technical repeats. The source table gives each cell mean. Each layout has 3 tracker pairs, 9 full-model pairs and 9 autonomous pairs. Natural runs have no collisions. The full model collides in all three repeats of the 12 m rear-neighbor cell. Autonomous does not receive the prescribed future NPC maneuver, so avoiding a merge-related collision by not executing that maneuver is not evidence of superior intent-preserving simulation. All 21 design cells remain in the source tables."
    p.save(fig, axes, "controlled_topology_response", "interactive_response", caption)


def highd_selectivity():
    frame = p.load_csv(OUT / "highd_reanalysis/comparison_summary.csv")
    groups = [
        ("original_pressure", g)
        for g in (
            "braking",
            "cut_in",
            "closing_cut_in",
            "acceleration",
            "corridor_release",
        )
    ]
    groups += [
        ("qualified_opportunity", g) for g in ("acceleration", "corridor_release")
    ]
    labels = [
        "Braking",
        "Weak\ncut-in",
        "Closing\ncut-in",
        "Acceleration",
        "Release",
        "Qualified\nacceleration",
        "Qualified\nrelease",
    ]
    fig, axes = p.canvas(2, 1, 4.3, top=0.87, bottom=0.14, hspace=0.24)
    for ax, letter, metric, ylabel, scale in zip(
        axes.flat,
        "ab",
        ("related_fraction_precontact", "paired_delta_progress_m"),
        ("Autonomous ownership (%)", "Paired NPC progress change (m)"),
        (100, 1),
    ):
        for j, mode in enumerate(MODES):
            for i, (scope, group) in enumerate(groups):
                q = frame[
                    (frame.scope == scope)
                    & (frame.group == group)
                    & (frame["mode"] == mode)
                    & (frame.metric == metric)
                ].iloc[0]
                ax.bar(i + (j - 1) * 0.19, q["mean"] * scale,
                       width=0.17, color=p.COLOR[mode])
        p.heading(ax, letter, "")
        ax.set(xticks=range(7), ylabel=ylabel, xlim=(-0.6, 6.6))
        ax.axvline(4.5, color=p.GREY, lw=0.65, ls=":")
        if scale == 100:
            ax.set(ylim=(-4, 107), yticks=[0, 50, 100], xticklabels=[])
        else:
            ax.set(xticklabels=labels)
            ax.axhline(0, color=p.GREY, lw=0.7)
    axes[0, 0].legend(
        handles=[Patch(facecolor=p.COLOR[m], label=p.LABEL[m]) for m in MODES],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
    )
    caption = "Selective control and traffic progress in saved highD interventions. (a) Fraction of valid NPCs under autonomous ownership before first contact in either member of the own-mode natural/intervention pair. Ownership is an implementation measure, not ground-truth relevance precision. (b) NPC longitudinal displacement in the intervention minus its own-mode natural pair, over their common contact-free horizon; a shorter progress is not automatically worse. Bars show physical-event means after technical-repeat averaging. The source table reports 95% recording-cluster intervals from 2,000 resamples. The five pressure groups use 9, 7, 9, 9, 9 specifications from 9, 7, 9, 9, 9 recordings; qualified acceleration/release each use 2 specifications, from 2/1 recordings, with no population interval. These 47 specifications represent 27 source scenes, not 47 independent natural encounters. Tracking is deterministic once per specification; full and autonomous use three fixed exogenous realizations. All collisions and failed responses are included in companion source tables. This is a component comparison inspired by LitSim/InterSim metrics, not a reproduction or cross-dataset ranking of their trained models."
    p.save(
        fig, axes, "selective_interaction_and_progress", "interactive_response", caption
    )


def lane_cases():
    layouts = ["lane_change_none", "lane_change_front", "lane_change_rear"]
    fig, axes = p.canvas(2, 3, 4.2, top=0.79, bottom=0.12, hspace=0.36, wspace=0.43)
    rows = []
    for col, layout in enumerate(layouts):
        eid = f"constructed_{layout}_gap12"
        for mode in MODES:
            tr = p.load_npz(
                OUT / "controlled/runs" / mode / "20261015" / (eid + ".npz")
            )
            t = {
                k[len("intervention_") :]: v
                for k, v in tr.items()
                if k.startswith("intervention_")
            }
            end = first_contact(t)
            state = np.concatenate([t["initial_states"][None], t["states"]])
            time = np.arange(end + 1) * 0.04
            axes[0, col].plot(
                time, state[: end + 1, 1, 1], color=p.COLOR[mode], ls=p.LINE[mode]
            )
            axes[1, col].plot(
                np.arange(end) * 0.04,
                t["actions"][:end, 0, 0],
                color=p.COLOR[mode],
                ls=p.LINE[mode],
            )
            if mode == "history_full":
                started = np.flatnonzero(t["takeover_started"][:, 0])
                if len(started):
                    for ax in axes[:, col]:
                        ax.axvline(started[0] * 0.04, color=p.ORANGE, ls=":", lw=1)
                if end < len(t["states"]):
                    for ax in axes[:, col]:
                        ax.axvline((end + 1) * 0.04, color=p.INK, ls="-.", lw=0.8)
            for k in range(end):
                rows.append(
                    {
                        "layout": layout,
                        "mode": mode,
                        "seed": 20261015,
                        "time_s": k * 0.04,
                        "y_m": state[k, 1, 1],
                        "a_mps2": float(t["actions"][k, 0, 0]),
                    }
                )
        for row in range(2):
            ax = axes[row, col]
            p.heading(ax, chr(97 + 3 * row + col), "")
            ax.axvline(1.0, color=p.GREY, ls="--", lw=0.65)
            ax.set(xlim=(0, 6), xticks=[0, 2, 4, 6])
            if row == 0:
                ax.set(ylim=(-0.4, 7.8), yticks=[0, 3.6, 7.2], xticklabels=[])
                t = ax.text(
                    0.5,
                    1.06,
                    ["No neighbor", "Front neighbor", "Rear neighbor"][col],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
                t.set_gid("necessary-context")
            else:
                ax.set(xlabel="Time (s)", ylim=(-8.5, 4.5), yticks=[-8, -4, 0, 4])
        if col == 0:
            axes[0, col].set_ylabel("Target lateral position (m)")
            axes[1, col].set_ylabel("Acceleration (m/s²)")
    handles = p.method_handles() + [
        Line2D([], [], color=p.GREY, ls="--", label="Stimulus"),
        Line2D([], [], color=p.ORANGE, ls=":", label="Handover"),
        Line2D([], [], color=p.INK, ls="-.", label="Contact"),
    ]
    axes[0, 1].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        bbox_transform=fig.transFigure,
        ncol=3,
    )
    p.table("context_lane_change_traces.csv", pd.DataFrame(rows))
    caption = "The same prescribed lane-change reference under three fully specified target-lane contexts. All panels illustrate the smallest specified gap (12 m) and first seed (20261015). These are descriptive slices; all design cells and repeats are reported in the aggregate comparison. Top: actual target lateral position, including overshoot beyond the prescribed 3.6 m lane center. Bottom: executed longitudinal acceleration. Each curve ends before its own first contact; the black marker gives the full model's next, contact-bearing state time. Remote ego braking with an empty target lane leaves the reference applicable. Braking ahead in the target lane prompts handover with lateral overshoot beyond the prescribed lane center. Accelerating from behind leads to handover but still produces contact in the full model. Always-autonomous lacks the prescribed future NPC maneuver and does not complete it within this window. These trajectories diagnose mechanism behavior, not a correct unique human counterfactual or ADS fault. The full factorial outcomes and all three seeds are retained in the summary."
    p.save(fig, axes, "context_dependent_lane_change", "interactive_response", caption)


def main():
    prepare()
    _, cells = controlled_details()
    for function in (
        topologies,
        lambda: topology_metrics(cells),
        highd_selectivity,
        lane_cases,
    ):
        function()
    p.record(Path(__file__))
    p.save_indexes()
    p.write_json(EVIDENCE / "font_identity.json", p.FONTS)
    p.write_json(
        EVIDENCE / "plotting_source.json",
        {"path": str(Path(__file__).relative_to(ROOT)), "sha256": sha(__file__)},
    )


if __name__ == "__main__":
    main()
