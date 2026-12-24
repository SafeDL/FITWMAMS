"""Plot paired safety changes and reproduce representative same-stream replays."""

import json

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ads.common.native_policy_evaluation import ARMS
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
)


def plot(directory):
    report = json.loads((directory / "paired_results.json").read_text())
    sources = list(report["counts"])
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(1, len(sources), figsize=(IEEE_DOUBLE_WIDTH, 2.85), sharex=True)
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.25, top=0.83, wspace=0.14)
    values = []
    extent = 0.0
    for label, ax, source in zip("abc", axes, sources, strict=False):
        title = {"tail": "Long tail", "natural": "Regular", "recorded": "Held-out recordings"}[source]
        ax.set_title(f"{title} (n = {report['counts'][source]:,})", loc="left", pad=6)
        ax.text(-0.02, 1.13, label, transform=ax.transAxes, va="bottom", fontweight="bold",
                fontsize=10, gid=f"panel-label-{label}")
        for j, endpoint in enumerate(("violation", "collision", "offroad")):
            for i, (arm, color) in enumerate(zip(ARMS[:2], (REAL_COLOR, GENERATED_COLOR), strict=True)):
                rec = report["statistics"][source][arm]["endpoints"][endpoint]
                lo, hi = np.array(rec["confidence_interval"]) * 100
                x = rec["difference_after_minus_before"] * 100
                y = 2 - j + 0.14 * (1 - 2 * i)
                ax.barh(y, x, height=0.20, color=color, linewidth=0)
                extent = max(extent, abs(x))
                values.append({"layer": source, "reference": arm, "endpoint": endpoint, "change_pp": x,
                               "lower_95_pp": lo, "upper_95_pp": hi})
        ax.axvline(0.0, color="#909090", ls="--", lw=0.7, zorder=0)
        ax.set_yticks(range(3), ["Road departure", "Collision", "Any violation"] if ax is axes[0] else [])
        ax.set_ylim(-0.5, 2.5)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Repaired minus reference (pp)")
    limit = max(extent * 1.12, 1.0)
    axes[0].set_xlim(-limit, limit)
    handles = [Patch(facecolor=color, label=label) for color, label in
               [(REAL_COLOR, "Versus Base"), (GENERATED_COLOR, "Versus Natural-Keep-Only")]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.025),
               ncol=2, frameon=False, fontsize=7.8)
    fig.canvas.draw()
    require_panel_alignment(fig, axes=list(axes), panel_ids=list("abc"[:len(axes)]),
                            json_out=directory / "figure_alignment.json", strict=True)
    audit_manuscript_render(fig, "exiD_paired_safety")
    pd.DataFrame(values).to_csv(directory / "paired_figure_values.csv", index=False)
    save_research_figure(fig, directory / "paired_safety.png")
    plt.close(fig)


def paired_examples(base, repaired):
    valid = base.world_valid_prefix & repaired.world_valid_prefix
    choices = {}
    for (source,before,after),group in base[valid].groupby(["source",base.violation,repaired.violation]):
        length = np.minimum(group.physical_steps,repaired.loc[group.index,"physical_steps"])
        identity = (length-length.median()).abs().idxmin()
        category = {(True,False):"eliminated",(False,True):"added",(True,True):"persistent",(False,False):"both_safe"}[before,after]
        choices[identity] = f"{source}_{category}"
    return choices
