"""Render factual reconstruction and causal stimulus outcomes from a fixed Test run."""

import argparse
import json

import numpy as np
import pandas as pd

from normalizing_flow.src.curved_conditions import Observations, domain_run
from process_dataset.src.curved_slots import decode_route
from process_dataset.src.geometry import wrap
from process_dataset.src.recording_split import sha256
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)
from tools.dataset_paths import MAPPED_EXIT_WORLD


MODES = {
    "log_replay": "Log replay",
    "always_reference": "Always reference",
    "always_autonomous": "Always autonomous",
    "selective_handover": "Selective handover",
}
STIMULI = {
    "ramp_entry_acceleration": "Ramp acceleration",
    "mainline_brake": "Mainline braking",
    "lateral_approach": "Lateral approach",
    "unprotected_entry": "Unprotected entry",
    "early_yield": "Early yielding",
    "spatial_negative": "Spatial control",
}


def summarize_maneuvers(observations, folder, report):
    """Report the measured ego maneuver alongside the paired world evidence."""
    labels = []
    windows = observations.windows.query("slot_index >= 0 and split == 'test'")
    for recording, rows in windows.groupby("recording_id"):
        states, _, _, routes, *_ = observations.recording(recording)
        graph = observations.graph(recording)
        for row in rows.itertuples(index=False):
            if observations.dataset == "inD":
                heading = states[row.slot_index, 0, [0, -1], 2]
                turn = float(wrap(heading[1] - heading[0]))
                maneuver = "left" if turn > np.pi / 6 else "right" if turn < -np.pi / 6 else "straight"
            else:
                lanes, changes = decode_route(routes[row.slot_index, 0])
                roles = {graph.lanes[lane].role for lane in lanes}
                if "onramp" in roles:
                    maneuver = "ramp_entry"
                elif "offramp" in roles:
                    maneuver = "ramp_exit"
                elif any(change >= 0 for change in changes):
                    maneuver = "lane_change"
                else:
                    maneuver = "mainline"
            labels.append({"window_id": f"{recording}:{row.ego_id}:{row.frame}", "measured_ego_maneuver": maneuver})
    labels = pd.DataFrame(labels)
    grouping = ["site_id", "variant", "measured_ego_maneuver", "neighbor_context", "vru_omitted_context"]
    for name, groups, metrics in (
            ("factual", ["mode"], {"background_ade_m": ("background_ade_m", "mean"),
                                  "background_fde_m": ("background_fde_m", "mean"),
                                  "background_offroad": ("background_offroad", "sum")}),
            ("controlled", ["stimulus", "arm"], {"eligible_stimuli": ("prefix_ego_and_target_legal", "sum"),
                                                 "target_handovers": ("eligible_handover", "sum"),
                                                 "added_handovers": ("eligible_added_handover", "sum"),
                                                 "paired_legal_reference_cases": ("comparable", "sum"),
                                                 "legal_through_contact": ("supported_through_contact", "sum"),
                                                 "legal_entire_window": ("supported_entire_window", "sum")})):
        source = folder / f"test_{name}.csv"
        if sha256(source) != report[f"{name}_sha256"]:
            raise ValueError(f"The fixed {name} rows differ from the test receipt")
        table = pd.read_csv(source).merge(labels, on="window_id", how="left", validate="many_to_one")
        if table.measured_ego_maneuver.isna().any():
            raise ValueError(f"Unmatched test window in {source}")
        if name == "controlled":
            eligible = table.prefix_ego_and_target_legal
            table["eligible_handover"] = eligible & table.takeover
            table["eligible_added_handover"] = eligible & table.stimulus_added_handover
            comparable = table.eligible_handover & table.target_legal_at_stimulus & table.paired_reference_first_offroad_frame.eq(-1)
            table["comparable"] = comparable
            table["supported_through_contact"] = comparable & table.corridor_legal_to_contact
            table["supported_entire_window"] = comparable & table.continuous_and_on_road
        table.groupby([*grouping, *groups], as_index=False, dropna=False).agg(
            windows=("window_id", "size"), **metrics).to_csv(folder / f"test_{name}_maneuver_strata.csv", index=False)


def render(dataset, folder):
    report = json.loads((folder / "test_report.json").read_text())
    if report["dataset"] != dataset:
        raise ValueError("The fixed Test report belongs to another dataset")
    factual = report["factual_by_mode"]
    controlled = report["controlled_by_stimulus"]
    stimuli = [key for key in STIMULI if key in controlled]
    if not stimuli or any(not controlled[key]["executable_stimulus_cases"] for key in stimuli):
        raise ValueError("The test lacks executable controlled stimuli")
    plt = manuscript_pyplot()
    fig, (first, second) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.95))
    fig.subplots_adjust(left=.19, right=.97, bottom=.16, top=.86, wspace=.82)
    y = np.arange(len(MODES))
    for metric, label, pos, color in (("background_ade_m", "ADE", -.17, REAL_COLOR),
                                     ("background_fde_m", "FDE", .17, GENERATED_COLOR)):
        first.barh(y + pos, [factual[k][metric] for k in MODES], height=.29, color=color, label=label)
    first.set(yticks=y, yticklabels=list(MODES.values()), xlabel="Background position error (m)", ylim=(3.55, -.6))
    first.legend(loc="upper center", bbox_to_anchor=(.50, 1.15), frameon=False, fontsize=8, ncol=2)
    rows = np.arange(len(stimuli))
    control_rates = [controlled[key]["added_handover_rate" if key == "spatial_negative" else "handover_rate"] for key in stimuli]
    extent = max(.60, min(1.15, 1.45 * max(control_rates)))
    second.barh(rows, np.asarray(control_rates) * 100., color=[GENERATED_COLOR if key == "spatial_negative" else REAL_COLOR
                                                              for key in stimuli], height=.43)
    for row, key, value in zip(rows, stimuli, control_rates, strict=True):
        detail = controlled[key]
        total = detail["executable_stimulus_cases"]
        fraction = int(round(value * total)) if key == "spatial_negative" else detail["handover_count"]
        second.text(value * 100. + extent * 3., row, f"{fraction}/{total}", va="center", fontsize=8)
    second.set(yticks=rows, yticklabels=[STIMULI[key] for key in stimuli], xlabel="Target handovers (%)",
               ylim=(len(stimuli) - .45, -.55), xlim=(0., extent * 100.))
    for label, axis in zip("ab", (first, second), strict=True):
        style_axes(axis, grid=False)
        axis.set_axisbelow(True)
        axis.text(-.065, 1.055, label, transform=axis.transAxes, fontweight="bold", fontsize=10,
                  gid=f"panel-label-{label}")
    first.xaxis.grid(True, color="#e7e7e7", lw=.5)
    fig.canvas.draw()
    alignment = require_panel_alignment(fig, axes=[first, second], panel_ids=["a", "b"], strict=True)
    audit = audit_manuscript_render(fig, f"{dataset}_traffic_world_regression")
    path = save_research_figure(fig, folder / "traffic_world_regression.png")
    (folder / "regression_figure_qa.json").write_text(
        json.dumps({"alignment": alignment, "rendered": audit}, indent=2) + "\n")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("label")
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    args = parser.parse_args()
    observations = Observations(args.dataset, domain_run(args.dataset, args.run))
    folder = observations.run / "world_evaluation" / args.label
    if observations.split.get("revised_geometry"):
        summarize_maneuvers(observations, folder, json.loads((folder / "test_report.json").read_text()))
    print(render(args.dataset, folder))
