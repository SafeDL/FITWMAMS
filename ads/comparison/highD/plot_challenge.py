"""HighD matched-block yield for two separate, outcome-blind development cohorts."""

import numpy as np
import pandas as pd

from ads.comparison.highD.challenge import ARMS, OUT
from tools.figure_qa import save_audited_panels
from tools.plot_style import GENERATED_COLOR, IEEE_DOUBLE_WIDTH, REAL_COLOR, manuscript_pyplot, style_axes


def main():
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.05))
    fig.subplots_adjust(left=0.085, right=0.986, bottom=0.083, top=0.938, hspace=0.45, wspace=0.30)
    for j, (directory, title) in enumerate(
        [(OUT, "3 s screen, 16 candidates"), (OUT / "replication", "Full window, 32 candidates")]
    ):
        labels = ["Uniform", "Risk only", "Blocked count" if j == 0 else "Action margin"]
        results = pd.read_csv(directory / "summary.csv")
        for i, (metric, desc) in enumerate([("violation", "Base violation"), ("strict", "Verified failure")]):
            axis = axes[i, j]
            x = np.arange(2)
            for k, (arm, name, color) in enumerate(
                zip(ARMS, labels, [REAL_COLOR, "#93A5B1", GENERATED_COLOR], strict=True)
            ):
                data = results[results.arm == arm].set_index("ads").loc[["carl", "diffusion_planner"]]
                bars = axis.bar(
                    x + (k - 1) * 0.26, 100 * data[metric] / data.blocks, label=name, color=color, width=0.242
                )
                axis.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.7)
            axis.set_xticks(x, ["CaRL", "Diffusion Planner"])
            axis.set_title(title, fontsize=9, pad=7)
            axis.set_ylabel(desc + " (%)")
            axis.legend(loc="upper center", ncol=3, handlelength=1, columnspacing=1, fontsize=7.4)
            style_axes(axis, grid=False)
    high = max(ax.get_ylim()[1] for ax in axes.flat)
    for ax in axes.flat:
        ax.set_ylim(0, high * 1.31)
    print(save_audited_panels(fig, list(axes.flat), OUT / "challenge.png")[0])
    plt.close(fig)


if __name__ == "__main__":
    main()
