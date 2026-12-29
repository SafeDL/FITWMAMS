"""Four equal-scale road views, co-active trajectories and 64-start coverage."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ads.comparison.curved_futures import validate
from ads.comparison.highD.plot_conditional_futures import STYLES, _coverage
from ads.comparison.quota_figures import _band_coverage
from ads.comparison.quota_scale import OUTPUT, scales
from process_dataset.comparison.road_views import (
    TIMES,
    draw_path,
    road,
    road_graph,
    vehicle,
)
from process_dataset.highD.plot_natural_tail import BLUE, GRAY, INK, ORANGE, RISK_NAMES
from process_dataset.shared.risk_bands import BANDS
from tools import plot_style as style
from tools.dataset_paths import CROSS_DATASETS
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

ACTORS = [(BLUE, "-"), (ORANGE, "-"), (INK, "--"), (GRAY, "-."), (style.PAPER_ORANGE_MID, ":")]


def road_panel(ax, graph, data, width, index):
    ego = data.loc[data.slot == 0].set_index("step")
    step = int(ego.intrusion.idxmax()) if index else 0
    focus = data[data.step == step]
    center = ego.loc[step, ["x", "y"]].to_numpy(float)
    if index:
        other = focus[focus.slot != 0]
        partner = other.loc[other.intrusion.idxmax()]
        center = (center + partner[["x", "y"]].to_numpy(float)) / 2
    else:
        center = focus[["x", "y"]].agg(["min", "max"]).mean().to_numpy()
    if width == 78:
        center[1] += 8
    bounds = ax.get_position()
    ratio = bounds.height * ax.figure.get_figheight() / (bounds.width * ax.figure.get_figwidth())
    road(ax, graph, center, width, width * ratio)
    for slot, track in data.groupby("slot"):
        color, _ = ACTORS[slot]
        if index:
            path = track[track.step <= step]
            draw_path(ax, path[["x", "y"]].to_numpy(), color=color, lw=1.25, zorder=2)
        row = track[track.step == step]
        if len(row):
            r = row.iloc[0]
            vehicle(ax, (r.x, r.y, r.yaw), (r.length, r.width), color)
    title = RISK_NAMES[index - 1] if index else "Shared start"
    ax.set_title(f"({'abcd'[index]})  {title}", loc="left", pad=18, weight="bold", fontsize=10.5)
    detail = f"Peak at {TIMES[step]:.2f} s" if index else f"{len(focus)} vehicles  ·  0 s"
    ax.text(0.5, 1.035, detail, transform=ax.transAxes, ha="center", va="bottom", fontsize=10)


def draw(domain):
    data = pd.read_csv(OUTPUT / f"{domain}_conditional_futures.csv")
    validate(domain, data)
    cases = [data.loc[data.band == key] for key in BANDS[:3]]
    graph = road_graph(domain, topology=data.topology.iloc[0])
    summary = pd.read_csv(OUTPUT / "conditional_knots.csv").set_index(["domain", "method"])
    counts = _band_coverage(domain, summary)
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 6.24), dpi=style.PAPER_FIGURE_DPI)
    roads = fig.add_gridspec(1, 4, left=0.027, right=0.986, top=0.91, bottom=0.654, wspace=0.066)
    width = {"exiD": 78, "rounD": 56, "inD": 50}[domain]
    for j, case in enumerate([cases[0], *cases]):
        road_panel(fig.add_subplot(roads[0, j]), graph, case, width, j)
    handles = [Patch(fc=BLUE, label="Ego")]
    for slot in range(1, data.slot.max() + 1):
        color, ls = ACTORS[slot]
        handles.append(Line2D([], [], color=color, ls=ls, lw=1.65, label=f"Car {slot}"))
    handles.append(Patch(fc="none", label=f"{domain}   ·   {width} m across each view"))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.615),
        ncols=len(handles),
        handlelength=1.45,
        columnspacing=1.22,
        fontsize=10,
        handletextpad=0.5,
    )
    motion = fig.add_gridspec(1, 3, left=0.087, right=0.972, top=0.535, bottom=0.36, wspace=0.17)
    traces = []
    max_range = 0
    for j, case in enumerate(cases):
        ax = fig.add_subplot(motion[0, j])
        traces.append(ax)
        ego = case[case.slot == 0].set_index("step")
        ax.set_title(
            f"({'efg'[j]})  {RISK_NAMES[j]}  ·  {ego.score.iloc[-1]:.3f}",
            loc="left",
            weight="bold",
            fontsize=10.25,
            pad=6,
        )
        for slot, other in case[case.slot != 0].groupby("slot"):
            xy = other[["x", "y"]].to_numpy()
            r = np.linalg.norm(xy - ego.loc[other.step, ["x", "y"]].to_numpy(), axis=1)
            max_range = max(max_range, r.max())
            color, ls = ACTORS[slot]
            ax.plot(TIMES[other.step], r, lw=1.5, color=color, ls=ls)
        ax.set(xlim=(0, 6), xticks=[0, 2, 4, 6])
        style.style_axes(ax, axis="y")
        if j:
            ax.tick_params(labelleft=False)
    for ax in traces:
        ax.set_ylim(0, np.ceil(max_range / 10) * 10)
        ax.locator_params(axis="y", nbins=4)
    traces[0].set_ylabel("Ego distance (m)")
    traces[1].set_xlabel("Time (s)", labelpad=1)
    bottom = fig.add_gridspec(1, 2, left=0.093, right=0.932, top=0.246, bottom=0.083, wspace=0.51)
    risk = fig.add_subplot(bottom[0, 0])
    cuts = scales(domain)["evt"][:2]
    risk.set_title("(h)  Risk across the three futures", loc="left", weight="bold", pad=7)
    risk.set(
        xlim=(0, 6),
        ylim=(0, 1.4),
        xticks=[0, 2, 4, 6],
        yticks=[0, 0.4, *cuts],
        yticklabels=["0", "0.4", *(f"{v:.3f}" for v in cuts)],
        xlabel="Time (s)",
        ylabel="Running score",
    )
    for edge in cuts:
        risk.axhline(edge, lw=0.78, color=GRAY, ls=(0, (2, 2)))
    for case, (color, ls), name in zip(
        cases, STYLES, ("Lower", "Elevated", "Extreme"), strict=True
    ):
        scores = case.loc[case.slot == 0, "score"].to_numpy()
        risk.plot(TIMES, scores, color=color, ls=ls, lw=1.6)
        offset = {
            "Lower": -0.065,
            "Elevated": -0.065 if domain == "exiD" else 0,
            "Extreme": 0.095 if domain == "exiD" else 0.045,
        }[name]
        risk.text(6.13, scores[-1] + offset, name, color=color, va="center")
    style.style_axes(risk, grid=False)
    _coverage(fig.add_subplot(bottom[0, 1]), counts)
    stem = f"{domain.lower()}_conditional_futures"
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, stem)
    print(save_research_figure(fig, FIGURES / "normalizing_flow" / domain / f"{stem}.png"))
    plt.close(fig)


if __name__ == "__main__":
    for dataset in CROSS_DATASETS:
        draw(dataset)
