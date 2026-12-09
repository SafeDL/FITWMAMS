"""Plot held-out source risk calibration across the four road topologies."""

import json

import numpy as np
import pandas as pd

from tools.artifact_paths import PROJECT_ROOT
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)


DIRECTORY = PROJECT_ROOT / "results/evt/dataset_comparison"
DOMAINS = {"highD": "Straight freeway", "exiD": "Freeway ramps",
           "rounD": "Roundabout", "inD": "Unsignalized intersections"}


def plot_exceedance_rates(axis, target, observed):
    positions = np.arange(len(target))
    axis.bar(positions - .18, target, width=.34, color=GENERATED_COLOR, label="Nominal")
    axis.bar(positions + .18, observed, width=.34, color=REAL_COLOR, label="Observed")
    axis.set_xticks(positions, [f"{rate:g}" for rate in target])


def render():
    table = pd.read_csv(DIRECTORY / "calibration.csv")
    rates = [0.001, 0.002, 0.005, 0.01, 0.02]
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(IEEE_DOUBLE_WIDTH, 4.45))
    fig.subplots_adjust(left=.095, right=.985, bottom=.115, top=.88, wspace=.16, hspace=.34)
    for letter, axis, (dataset, topology) in zip("abcd", axes.flat, DOMAINS.items(), strict=True):
        rows = table.loc[table.dataset.eq(dataset)].sort_values("target_rate")
        if rows.target_rate.tolist() != rates:
            raise ValueError(f"Expected all five calibration targets for {dataset}")
        x, y, low, high = (100. * rows[key].to_numpy() for key in
                           ("target_rate", "observed_rate", "observed_ci95_lower", "observed_ci95_upper"))
        if not np.isfinite([x, y, low, high]).all() or np.any(low > y) or np.any(high < y):
            raise ValueError(f"Invalid calibration intervals for {dataset}")
        plot_exceedance_rates(axis, x, y)
        axis.set(ylim=(0, 3.0), yticks=[0, 1, 2, 3])
        axis.set_title(f"{dataset} · {topology}", fontsize=9.0, pad=6)
        axis.text(-.08, 1.045, letter, transform=axis.transAxes, fontweight="bold", fontsize=9.5,
                  gid=f"panel-label-{letter}")
        style_axes(axis, grid=True, axis="y")
    for axis in axes[:, 0]:
        axis.set_ylabel("Exceedance (%)")
    for axis in axes[-1, :]:
        axis.set_xlabel("Nominal exceedance (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.54, .975), frameon=False)
    fig.canvas.draw()
    alignment = require_panel_alignment(fig, axes=list(axes.flat), panel_ids=list("abcd"), strict=True)
    audit = audit_manuscript_render(fig, "four_topology_evt_calibration")
    path = save_research_figure(fig, DIRECTORY / "four_topology_evt_calibration.png")
    (DIRECTORY / "figure_qa.json").write_text(json.dumps({"alignment": alignment, "rendered": audit},
                                                      indent=2) + "\n")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
