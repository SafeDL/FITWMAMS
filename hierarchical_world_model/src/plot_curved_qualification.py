"""Plot the spatial and risk coverage of the selected no-ADS traffic panels."""

import argparse
import json

import numpy as np
import pandas as pd

from tools.dataset_paths import world_directory
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment as require_matplotlib_panel_alignment
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    REFERENCE_COLOR,
    manuscript_pyplot,
    style_axes,
)


DISPLAY = {"tail": "Long-tail", "natural": "Natural"}


def summarize_metric(axis, rows, metric, title, topology):
    data = rows.loc[rows.feature.eq(metric)].sort_values("topology")
    if len(data) != len(topology) or np.any(data[["observed_count", "generated_count"]].to_numpy() <= 0):
        raise ValueError(f"Expected complete paired site descriptions for {metric}")
    x = np.arange(len(data))
    for arm, label, color, pos in (
            ("observed", "Observed slot windows", REAL_COLOR, -.16),
            ("generated", "Qualified Flow draws", GENERATED_COLOR, .16)):
        axis.bar(x + pos, data[f"{arm}_median"], width=.29, color=color, label=label)
    axis.set(xlim=(-.45, len(x) - .55), xlabel="Map stratum", ylabel=title)
    axis.set_xticks(x, topology)


def render(dataset, run, qualification, kind):
    source = run / "qualification" / qualification
    rows = pd.read_csv(source / f"{kind}_distribution.csv").query("subset == 'qualified_background'")
    receipt = json.loads((source / f"{kind}.json").read_text())
    if not receipt["passed"] or not receipt["risk_calibrated_before_policy_execution"]:
        raise ValueError("The figure requires a complete, risk-calibrated no-ADS panel")
    population = json.loads((run / "recording_split.json").read_text())
    layout = [str(x["site"]) + ("C" if x["variant"] == "construction" else "") for x in population["strata"]]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.85))
    fig.subplots_adjust(left=.10, right=.975, bottom=.17, top=.82, wspace=.35)
    summarize_metric(axes[0], rows, "closest_gap_m", "Nearest signed initial box gap (m)", layout)
    summarize_metric(axes[1], rows, "reference_event_risk", "Window envelope-risk score", layout)
    threshold = json.loads((run / "slots/inputs.json").read_text())["threshold"]
    axes[1].axhline(threshold, color=REFERENCE_COLOR, lw=.7, ls=(0, (4, 3)), label="POT threshold")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(.52, .965), frameon=False,
               handlelength=1.6, columnspacing=1.15)
    for letter, axis in zip("ab", axes, strict=True):
        style_axes(axis, grid=True, axis="y")
        axis.text(0., 1.045, letter, transform=axis.transAxes, va="bottom",
                  fontweight="bold", fontsize=9.5, gid=f"panel-label-{letter}")
    fig.canvas.draw()
    alignment = require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], strict=True)
    audit = audit_manuscript_render(fig, f"{dataset}_{kind}_qualification")
    path = save_research_figure(fig, run / "qualification" / qualification / f"{kind}_gap_and_seed_risk.png")
    (source / f"{kind}_figure_qa.json").write_text(json.dumps({"alignment": alignment, "rendered": audit}, indent=2) + "\n")
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("kind", choices=tuple(DISPLAY))
    parser.add_argument("--run", default=None)
    parser.add_argument("--qualification", default="gate_a_qualification")
    args = parser.parse_args()
    print(render(args.dataset, world_directory(args.dataset, args.run), args.qualification, args.kind))
