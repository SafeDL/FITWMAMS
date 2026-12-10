"""Plot full-cohort measured road departures and the map tags they overlap."""

import json

import numpy as np
from matplotlib.ticker import PercentFormatter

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
from tools.dataset_paths import world_directory

RESULT = "world_evaluation/log_replay_gate/raw_annotation_check.json"
DESTINATION = PROJECT_ROOT / "figures/ads/dataset_comparison/replay_annotation_audit.png"


def build_figure(require_matplotlib_panel_alignment=None):
    plt = manuscript_pyplot()
    datasets = ("inD", "exiD")
    checks = {dataset: json.loads((world_directory(dataset) / RESULT).read_text())
              for dataset in datasets}
    with plt.rc_context():
        figure, (panel1, panel2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 3.10))
        figure.subplots_adjust(left=0.145, bottom=0.25, right=0.98, top=0.85, wspace=0.72)
        positions = np.arange(len(datasets))
        for key, offset, label, color in (("raw_offroad_windows", -.14, "Any footprint departure", GENERATED_COLOR),
                                          ("centroid_over_0p25m_outside_windows", .14, "Centre at least 0.25 m outside", REAL_COLOR)):
            values = [checks[dataset][key] / checks[dataset]["windows"] for dataset in datasets]
            bars = panel1.barh(positions + offset, values, height=.24, color=color, label=label, zorder=2)
            panel1.bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8, padding=3)
        panel1.set_yticks(positions, [f"{dataset} ({checks[dataset]['windows']:,})" for dataset in datasets])
        panel1.set(xlim=(0, .40), xlabel="Share of all replay windows")
        panel1.set_title("Departure extent", loc="left", pad=7)
        handles, labels = panel1.get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .035),
                      ncols=2, frameon=False, handlelength=1.25)
        panel1.invert_yaxis()
        tagged = (("exiD", "emergency_lane", "exiD shoulder"),
                  ("inD", "bicycle_lane", "inD cycle lane"),
                  ("inD", "walkway", "inD walkway"),
                  ("inD", "crosswalk", "inD crosswalk"),
                  ("inD", "bus_lane", "inD bus lane"))
        values = [checks[dataset]["tagged_overlap_over_0p25m2_windows"][tag] / checks[dataset]["raw_offroad_windows"]
                  for dataset, tag, _ in tagged]
        bars = panel2.barh(np.arange(len(tagged)), values, height=.60, color=GENERATED_COLOR, zorder=2)
        panel2.bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=8, padding=3)
        panel2.set_yticks(np.arange(len(tagged)), [label for _, _, label in tagged])
        panel2.set_xticks([0., .25, .50, .75])
        panel2.set(xlim=(0, .80), xlabel="Share of departure windows")
        panel2.set_title("Tagged overlap above 0.25 m²", loc="left", pad=7)
        panel2.invert_yaxis()
        panel1.grid(axis="x", color="#DDDDDD", linewidth=.5, zorder=0)
        for label, axis in zip("ab", (panel1, panel2), strict=True):
            style_axes(axis, grid=False)
            axis.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            axis.spines["left"].set_visible(False)
            axis.tick_params(axis="y", length=0)
            axis.text(-.02, 1.14, label, transform=axis.transAxes, fontsize=10, fontweight="bold", gid=f"panel-label-{label}")
        if require_matplotlib_panel_alignment is not None:
            require_matplotlib_panel_alignment(figure)
    return figure


def main():
    figure = build_figure()
    figure.canvas.draw()
    require_panel_alignment(figure, axes=list(figure.axes), panel_ids=["a", "b"], strict=True)
    audit_manuscript_render(figure, DESTINATION.stem)
    save_research_figure(figure, DESTINATION)


if __name__ == "__main__":
    main()
