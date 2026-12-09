"""Plot the rounD risk ranking, calibration and slot representation audit."""

import json

import numpy as np
import pandas as pd

from process_dataset.rounD.risk_comparison import METHODS, OUTPUT, SOURCE
from process_dataset.src.plot_cross_topology_evt_calibration import plot_exceedance_rates
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import GENERATED_COLOR, REAL_COLOR, REFERENCE_COLOR, get_pyplot, style_axes

LABELS = ("Random", "TTC", "Distance", "Peak", "Peak +\nexposure")


def plot_recall(ax, scores, maneuver, endpoint, label):
    subset = scores.loc[scores.maneuver.eq(maneuver)]
    x = np.arange(len(METHODS))
    for scope, offset, color, name in (
        ("population", -.18, REAL_COLOR, "All recordings"),
        ("heldout", .18, GENERATED_COLOR, "Held-out recordings"),
    ):
        rows = subset.loc[subset.scope.eq(scope)].set_index("method").loc[list(METHODS)]
        ax.bar(x + offset, 100 * rows[f"{endpoint}_recall"], width=.34, color=color, label=name)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)


def render():
    plt = get_pyplot()
    plt.rcParams.update({"font.family": "Times New Roman", "font.serif": ["Times New Roman"], "pdf.fonttype": 42,
                        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                        "ytick.labelsize": 8, "legend.fontsize": 8})
    scores = pd.read_csv(OUTPUT / "risk_comparison.csv")
    calibration = pd.read_csv(SOURCE / "evt_test_calibration.csv").sort_values("target_rate")
    slots = pd.read_csv(OUTPUT / "slot_retention_by_maneuver_neighbor_density.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.65), layout="constrained")
    a, b, c, d = axes.ravel()
    plot_recall(a, scores, "entry", "oblique_close", "Oblique entry events captured (%)")
    plot_recall(b, scores, "all", "sustained_close", "Sustained close events captured (%)")
    a.legend(loc="upper left", frameon=False)

    target = 100 * calibration.target_rate.to_numpy()
    observed = 100 * calibration.observed_rate.to_numpy()
    plot_exceedance_rates(c, target, observed)
    c.set_xlabel("Target exceedance (%)")
    c.set_ylabel("Held-out exceedance (%)")
    c.set_ylim(0, 3.8)
    c.set_yticks([0, 1, 2, 3])
    c.legend(loc="upper left", ncol=2, frameon=False, handlelength=1.2, columnspacing=.9, fontsize=8)

    groups = ["1–3", "4–6", "7+"]
    x = np.arange(len(groups))
    for maneuver, color, offset in (("entry", REAL_COLOR, -.24), ("circulating", GENERATED_COLOR, 0),
                                    ("exit", REFERENCE_COLOR, .24)):
        subset = slots.loc[slots.maneuver.eq(maneuver)].set_index("neighbor_density").reindex(groups)
        d.bar(x + offset, 100 * subset.retention_rate, width=.22, color=color, label=maneuver.capitalize())
    d.set_xticks(x, groups)
    d.set_xlabel("Observed neighbors")
    d.set_ylabel("Source tail retained in slots (%)")
    d.set_ylim(0, 120)
    d.legend(loc="upper left", ncols=3, handlelength=1., columnspacing=.9, frameon=False)

    for label, ax in zip("abcd", axes.ravel(), strict=True):
        style_axes(ax, grid=False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#e4e4e4")
        ax.text(-.13, 1.025, label, transform=ax.transAxes, va="bottom", fontweight="bold", fontsize=10,
                gid=f"panel-label-{label}")
    fig.canvas.draw()
    alignment = require_panel_alignment(fig, axes=axes.ravel(), panel_ids=list("abcd"), strict=True)
    rendering = audit_manuscript_render(fig, "source_risk_and_evt")
    path = save_research_figure(fig, SOURCE / "source_risk_and_evt.png")
    (OUTPUT / "figure_qa.json").write_text(json.dumps({"alignment": alignment, "rendering": rendering}, indent=2) + "\n")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    render()
