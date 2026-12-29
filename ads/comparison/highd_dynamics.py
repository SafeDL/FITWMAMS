"""First-hop handovers by initial vehicle position on highD."""

import numpy as np
import pandas as pd

from normalizing_flow.highD.features import SLOT_NAMES
from tools import plot_style as style
from tools.figure_paths import FIGURES, ROOT, save_research_figure

DATA = ROOT / "results"
WORLD = DATA / "hierarchical_world_model/highD/handover_deepening/integrated"
PLANNERS = {"carl": "CaRL", "diffusion_planner": "Diffusion Planner"}
HZ = 25
BLUE = style.PAPER_BLUE_DARK
SAND = style.PAPER_ORANGE_LIGHT
INK, GRID = style.PAPER_INK, style.PAPER_GRID
plt = style.manuscript_pyplot()


def _save(fig, directory, name):
    try:
        save_research_figure(fig, FIGURES / directory / f"highd_{name}.png")
    finally:
        plt.close(fig)


def _title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", pad=8)


def _first_hop_events(key):
    scenes = pd.read_csv(WORLD / f"{key}_scenarios.csv.gz")
    events = pd.read_csv(WORLD / f"{key}_events.csv.gz")
    assert (
        len(scenes) == 1024
        and scenes.instance.is_unique
        and scenes.world_valid_prefix.all()
        and scenes.policy.eq("Base").all()
    )
    first = events[events.paired & events.hop.eq(1)]
    assert (
        first.instance.isin(scenes.instance).all()
        and first.source.eq(0).all()
        and first.frame.between(0, 149).all()
        and first.slot.between(1, len(SLOT_NAMES)).all()
        and not first.duplicated(["instance", "slot"]).any()
    )
    counts = first.groupby("instance").size().reindex(scenes.instance, fill_value=0)
    np.testing.assert_array_equal(counts, scenes.cf_hop1)
    return set(scenes.instance), first


def handover():
    """Compare the timing and initial positions of one-hop recipients on matched scenes."""
    fig, axes = plt.subplots(
        1, 2, figsize=(style.IEEE_DOUBLE_WIDTH, 3.03), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.095, right=0.978, bottom=0.195, top=0.765, wspace=0.13)
    groups = [
        ("Right front", ["right_front"], SAND),
        ("Same-lane rear", ["same_rear"], BLUE),
        (
            "Other positions",
            ["right_rear", "same_front", "left_front", "left_rear"],
            GRID,
        ),
    ]
    assert sorted(name for _, names, _ in groups for name in names) == sorted(SLOT_NAMES)
    roster = None
    time = np.arange(151) / HZ
    for i, (key, label) in enumerate(PLANNERS.items()):
        scenes, first = _first_hop_events(key)
        if roster is not None:
            assert scenes == roster
        roster = scenes
        ax = axes[i]
        _title(ax, f"({'ab'[i]})  {label}")
        style.style_axes(ax, grid=False)
        base = np.zeros(len(time))
        for name, slots, shade in groups:
            codes = [SLOT_NAMES.index(slot) + 1 for slot in slots]
            frames = first.loc[first.slot.isin(codes), "frame"]
            top = base + np.bincount(frames, minlength=len(time)).cumsum()
            ax.fill_between(time, base, top, step="post", color=shade, linewidth=0, label=name)
            ax.step(time, top, where="post", lw=0.65, color="white")
            ax.text(
                5.65,
                (base[-1] + top[-1]) / 2,
                str(len(frames)),
                va="center",
                ha="right",
                fontsize=11,
                color="white" if shade == BLUE else INK,
                weight="bold",
            )
            base = top
        assert base[-1] == len(first)
        for level in range(100, 601, 100):
            ax.hlines(level, 0, time[base < level][-1], lw=0.45, color=GRID, zorder=0)
        ax.step(time, base, where="post", lw=1.15, color=INK)
        ax.annotate(
            f"{len(first)} total",
            (5.65, base[-1]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            weight="bold",
        )
        ax.set(
            xlim=(0, 6),
            xticks=range(7),
            ylim=(0, 600),
            yticks=range(0, 601, 100),
            xlabel="Elapsed time (s)",
        )
    axes[0].set_ylabel("Cumulative first-hop handovers")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.51, 0.946),
        ncols=4,
        columnspacing=1.65,
    )
    _save(fig, "ads/highD", "handover_paths")


if __name__ == "__main__":
    handover()
