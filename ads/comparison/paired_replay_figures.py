"""Build paired event plates using the 25 Hz publication GIFs and highD ego traces."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from tools.figure_paths import FIGURES, ROOT, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_FIGURE_DPI,
    PAPER_GRID,
    PAPER_INK,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    manuscript_pyplot,
)

ADS_FIGURES = FIGURES / "ads"
TRACES = ROOT / "results/ads/highD"
HIGHWAY_PAIRS = [
    (
        "CaRL",
        140,
        "carl/repair/independent/paper_evidence/tail_generated_carl_guided_tail_repaired_05604b4c8913.csv",
        "slot",
        "t_s",
        "carl_guided_tail",
    ),
    (
        "Diffusion Planner",
        59,
        "diffusion_planner/repair/paper_evidence/replays/tail_generated_rear_closing_repaired.csv",
        "actor",
        "time_s",
        "recent",
    ),
]
HZ = 25

plt = manuscript_pyplot()
plt.rcParams.update(
    {
        "axes.linewidth": 0.6,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
    }
)


def frame(dataset, planner, tick):
    name = f"{dataset}_{planner.replace(' ', '_')}.gif"
    with Image.open(ADS_FIGURES / dataset / name) as gif:
        if (
            gif.width != 2148
            or gif.n_frames != 150
            or gif.info["duration"] != 1000 / HZ
        ):
            raise ValueError(f"{name} does not match the publication view or time base")
        gif.seek(tick)
        return np.asarray(gif.convert("RGB"))


def panel(fig, bounds, arr):
    ax = fig.add_axes(bounds)
    ax.imshow(arr, aspect="auto", interpolation="antialiased")
    ax.set_axis_off()
    return ax


def label(fig, x, y, txt, size=10, color=PAPER_INK, bold=True, align="left"):
    fig.text(
        x,
        y,
        txt,
        color=color,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def highway_figure():
    # Each synchronized pair shares the same crop and camera position.
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 4.27), dpi=PAPER_FIGURE_DPI)
    for i, (plan, n, path, actor, time, policy) in enumerate(HIGHWAY_PAIRS):
        x = 0.066 + i * 0.499
        im = frame("highD", plan, n)
        label(fig, x, 0.971, f"({'ab'[i]})   highD  /  {plan}", 11)
        label(fig, x + 0.421, 0.971, f"{n / HZ:.2f} s", 10, PAPER_INK, True, "right")
        for j, y in enumerate([186, 686]):
            img = im[y : y + 420, 412:1736]
            h = 0.421 * IEEE_DOUBLE_WIDTH / 4.27 * 420 / 1324
            yy = 0.933 - (j + 1) * h - 0.017 * j
            panel(fig, (x, yy, 0.421, h), img)
            label(
                fig,
                x - 0.008,
                yy + h / 2,
                "Base" if not j else "Tuned",
                9.5,
                PAPER_ORANGE_DARK if not j else PAPER_BLUE_DARK,
                True,
                "right",
            )
        ax = fig.add_axes([x + 0.014, 0.116, 0.407, 0.268])
        d = pd.read_csv(TRACES / path)
        d = d[d[actor] == 0]
        for j, grp in enumerate(["official", policy]):
            sub = d[d.policy == grp]
            t = sub[time].to_numpy()
            v = np.hypot(sub.vx_mps, sub.vy_mps).to_numpy()
            if len(t) != (150 if j else n + 1) or not np.allclose(
                t, np.arange(len(t)) / HZ
            ):
                raise ValueError(f"Unexpected ego time base for {plan} ({grp})")
            ax.plot(
                t,
                v,
                c=PAPER_ORANGE_DARK if not j else PAPER_BLUE_DARK,
                ls="--" if not j else "-",
                lw=1.35,
                zorder=3 - j,
            )
            if not j:
                ax.plot(t[-1], v[-1], marker="x", mew=1.5, ms=5, c=PAPER_ORANGE_DARK)
        ax.set(
            ylim=(10, 41),
            yticks=[10, 20, 30, 40],
            xticks=np.arange(7),
            xlim=(0, 6),
            ylabel="Ego speed (m/s)",
            xlabel="Time (s)",
        )
        ax.xaxis.labelpad = 1
        ax.yaxis.labelpad = 1
        ax.grid(axis="y", lw=0.45, color=PAPER_GRID)
        ax.axvline(n / HZ, color=PAPER_MUTED, lw=0.65, ls=":", zorder=1)
    fig.legend(
        [
            Line2D([], [], color=PAPER_ORANGE_DARK, ls="--"),
            Line2D([], [], color=PAPER_BLUE_DARK),
            Line2D([], [], color=PAPER_ORANGE_DARK, marker="x", ls="none", mew=1.5),
        ],
        ["Base", "Fine-tuned with brake retention", "Recorded event"],
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.51, 0.437),
        frameon=False,
        fontsize=10,
    )
    save_research_figure(fig, ADS_FIGURES / "highD/highd_paired_replays.png")
    plt.close(fig)


def topology_figure():
    """Compare the two policies at the first base contact, with a common 33.6 × 16.8 m view."""
    # Dataset, planner, frame, camera pixels/metre, crop origin, offset to the tuned view.
    # inD's fixed camera spans 37.9784 m to fit the recorded paths, beyond its 34 m minimum.
    # Its middle (natural-only) arm remains in the full replay.
    cases = [
        ("highD", "Diffusion Planner", 59, 2076 / 84, (592, 188), (0, 500)),
        ("exiD", "CaRL", 69, 2076 / 77, (732, 201), (0, 606)),
        ("rounD", "Flow-Planner", 149, 1020 / 48, (336, 232), (1056, 0)),
        ("inD", "VectorPlanner", 117, 668 / 37.97837233, (109, 463), (1408, 0)),
    ]
    # Set dimensions in points so the event windows retain their true aspect ratio.
    width = IEEE_DOUBLE_WIDTH * 72
    left, gap, header, footer = 16, 4, 26, 15
    w = (width - left - 1 - (len(cases) - 1) * gap) / len(cases)
    h = w / 2
    height = header + 2 * h + gap + footer
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, height / 72), dpi=PAPER_FIGURE_DPI)
    for i, (key, name, tick, ppm, (x0, y0), (dx, dy)) in enumerate(cases):
        src = frame(key, name, tick)
        x = left + i * (w + gap)
        center = (x + w / 2) / width
        label(fig, center, 1 - 7 / height, f"({'abcd'[i]})  {key}", 11, align="center")
        label(fig, center, 1 - 19 / height, name, 10.5, bold=False, align="center")
        # Round the shorter side once, then crop a 2:1 region in both arms.
        rows = round(16.8 * ppm)
        for j in range(2):
            u, v = x0 + j * dx, y0 + j * dy
            y = footer + (1 - j) * (h + gap)
            panel(
                fig,
                (x / width, y / height, w / width, h / height),
                src[v : v + rows, u : u + 2 * rows],
            )
            if i == 0:
                fig.text(
                    8 / width,
                    (y + h / 2) / height,
                    "Base" if j == 0 else "Fine-tuned",
                    rotation=90,
                    rotation_mode="anchor",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    weight="bold",
                    color=PAPER_ORANGE_DARK if not j else PAPER_BLUE_DARK,
                )
        label(fig, (x + 10) / width, 7 / height, f"{tick / HZ:.2f} s", 10.5)
        end = x + w - 10
        start = end - 5 * ppm * w / (2 * rows)
        fig.add_artist(
            Line2D(
                np.array([start, start, end, end]) / width,
                np.array([9, 6, 6, 9]) / height,
                lw=1,
                color=PAPER_INK,
                transform=fig.transFigure,
            )
        )
        label(
            fig, (start - 5) / width, 7 / height, "5 m", 10, bold=False, align="right"
        )
    save_research_figure(
        fig, ADS_FIGURES / "dataset_comparison/closed_loop/topology_paired_replays.png"
    )
    plt.close(fig)


if __name__ == "__main__":
    highway_figure()
    topology_figure()
