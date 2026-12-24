"""Development discovery yield and deployment regression on the same selected roots."""

import numpy as np
import pandas as pd

from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

DEST = PROJECT_ROOT / "results/ads/dataset_comparison"
PLANNERS = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow Planner",
    "vector_planner": "VectorPlanner",
}


def main():
    data = pd.read_csv(DEST / "challenge.csv")
    stress = pd.read_csv(DEST / "challenge_repair.csv").set_index(["dataset", "ads"], verify_integrity=True)
    index = stress.index
    ticks = [f"{d}  ·  n = {n}\n{PLANNERS[m]}" for (d, m), n in stress.pairs.items()]
    x = np.arange(len(ticks))
    plt = manuscript_pyplot()
    figure, axes = plt.subplots(3, 1, figsize=(IEEE_DOUBLE_WIDTH, 6.05))
    figure.subplots_adjust(left=0.088, right=0.986, bottom=0.077, top=0.95, hspace=0.53)
    labels = ["Uniform", "Highest risk", "Control margin"]
    for i, (ax, title) in enumerate(
        zip(
            axes,
            [
                "Base violations",
                "Failures passing domain checks",
                "Violations on margin-selected inputs",
            ],
            strict=True,
        )
    ):
        if i < 2:
            scores = data.pivot(
                index=["dataset", "ads"],
                columns="arm",
                values=["violation_pct", "verified_pct"][i],
            )
            scores = scores.loc[index, ["uniform", "risk_only", "reserve"]]
            keys = labels
            colors = [REAL_COLOR, "#91A6B4", GENERATED_COLOR]
        else:
            scores = stress[["base", "repaired"]].div(stress.pairs, axis=0) * 100
            keys = ["Base", "Released deployment"]
            colors = [REAL_COLOR, GENERATED_COLOR]
        for k, (name, color) in enumerate(zip(keys, colors, strict=True)):
            bars = ax.bar(
                x + (k - (len(keys) - 1) / 2) * 0.255,
                scores.iloc[:, k],
                width=0.235,
                label=name,
                color=color,
            )
            ax.bar_label(bars, fmt="%.1f", padding=1.5, fontsize=7.3)
        ax.set_ylim(0, 46 if i == 1 else 74)
        ax.set_xlim(-0.53, len(ticks) - 0.47)
        ax.set_ylabel("Rate (%)")
        ax.set_xticks(
            x,
            ticks if i == 2 else [f"highD / {PLANNERS[m]}" if d == "highD" else d for d, m in index],
            fontsize=8,
        )
        ax.set_title(title, loc="left", fontsize=9.5, pad=8)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.015),
            ncol=len(keys),
            handlelength=1.25,
            columnspacing=1.2,
            fontsize=8,
        )
        style_axes(ax, grid=False)
    print(save_audited_panels(figure, list(axes), DEST / "challenge.png")[0])
    plt.close(figure)


if __name__ == "__main__":
    main()
