"""Show matching collisions, recorded driving paths and cross-domain diversity."""

import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from ads.comparison import search_diversity as study
from normalizing_flow.highD.plot_tail_consistency import SPATIAL, color_key
from process_dataset.comparison.road_views import draw_path, road, road_graph, vehicle
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

MAIN = FIGURES / "ads/highD/highd_search_diversity.png"
SUPPLEMENT = FIGURES / "ads/dataset_comparison/closed_loop/search_diversity.png"
BLUE, STEEL, SKY = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID, style.PAPER_BLUE_LIGHT
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
ORANGE = style.PAPER_ORANGE_DARK
NAMES = ["Natural", "Tail", "CEM", "Ours"]
TITLES = ["Natural gap", "Tail sampling", "CEM", "Ours"]
METHOD_COLORS = [GRAY, SKY, ORANGE, BLUE]
PLANNERS = ["CaRL", "Diffusion Planner"]


def heading(fig, y, label):
    fig.text(0.016, y, label, fontsize=11.5, va="center", weight="bold")


def encounter(ax, case, frame):
    """At contact, zoom both axes by the same factor around the ego."""
    lo, hi = (-12, 16) if frame else (-6, 48)
    ax.set(xlim=(lo, hi), ylim=(-6, 6), aspect="equal")
    ax.set_axis_off()
    ax.axhspan(-6, 6, fc=GRID, lw=0)
    for y in (-2, 2):
        ax.axhline(y, color="white", lw=1.0, ls=(0, (5, 4)))
    pose = case["pose"]
    peer = case["peer"]
    center = np.array([pose[frame, 0, 0], 0])
    for j, (x, y, yaw) in enumerate(pose[frame]):
        color = BLUE if j == 0 else ORANGE if j == peer else GRAY
        if frame and j in (0, peer):
            path = pose[:, j, :2] - center
            draw_path(ax, path, lw=1.5, color=color, zorder=1.5)
            ticks = path[::-5]
            marks = ticks[(ticks[:, 0] > lo) & (ticks[:, 0] < hi)]
            ax.plot(*marks.T, "o", ms=2.8, color=color, zorder=2)
        vehicle(ax, (x - center[0], y, yaw), case["dims"][j], color)
    if frame:
        ax.add_patch(
            Circle(
                case["point"] - center, 1.55, fc="none", ec=ORANGE, lw=1.25, zorder=6
            )
        )
        ax.plot([-11, -11, -6, -6], [4.65, 3.95, 3.95, 4.65], lw=0.85, c=INK)
        ax.text(-5.15, 4.05, "5 m", va="center", fontsize=9.5)
        ax.text(
            14.8, 4.03, f"{case['time']:.2f} s", ha="right", va="center", weight="bold"
        )


def collisions(fig, cases):
    heading(fig, 0.981, "(a)  highD CaRL    Three collisions, two representative paths")
    fig.legend(
        handles=[
            Patch(fc=BLUE, label="Ego"),
            Patch(fc=ORANGE, label="Collision partner"),
            Patch(fc=GRAY, label="Other"),
        ],
        loc="center right",
        bbox_to_anchor=(0.997, 0.981),
        ncols=3,
        columnspacing=0.9,
        handlelength=1.15,
    )
    grid = fig.add_gridspec(
        2,
        3,
        left=0.104,
        right=0.984,
        top=0.934,
        bottom=0.784,
        height_ratios=[28, 54],
        hspace=0.095,
        wspace=0.07,
    )
    labels = ["First representative", "Near repeat", "New representative"]
    for j, (idx, case) in enumerate(cases.items()):
        for i, frame in enumerate([0, -1]):
            ax = fig.add_subplot(grid[i, j])
            encounter(ax, case, frame)
            if not i:
                ax.set_title(
                    f"#{idx}   {labels[j]}", fontsize=10.6, weight="bold", pad=5
                )
            if not j:
                ax.text(
                    -0.05,
                    0.5,
                    ["Start", "Impact"][i],
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                )
        peer_y = case["pose"][-1, case["peer"], 1]
        lane = "Right lane" if peer_y < -2 else "Middle lane"
        total = 1 + int(case["separation"] > 1)
        ax.text(
            0.5,
            -0.186,
            f"{lane}   ·   {total} path" + ("s" if total > 1 else "") + " kept",
            transform=ax.transAxes,
            va="center",
            ha="center",
            weight="bold",
            color=BLUE if j != 1 else GRAY,
        )


def path_key(fig, y):
    fig.legend(
        handles=[
            Line2D([], [], lw=1.5, c=SKY, label="Similar paths"),
            Line2D([], [], lw=1.5, c=BLUE, label="Representatives (1 m)"),
            Line2D([], [], ls="", marker="o", ms=4, c=ORANGE, label="Path endpoint"),
        ],
        loc="center right",
        bbox_to_anchor=(0.995, y),
        ncols=3,
        columnspacing=1.05,
    )


def overlay(ax, trajectories, selected, *, straight, site=False):
    """Draw paths in native road coordinates, including coincident representatives."""
    for keep in (False, True):
        paths = [p for idx, p in trajectories.items() if (idx in selected) == keep]
        if not paths:
            continue
        if straight:
            paths = [p[:, ::-1] for p in paths]
        lines = LineCollection(
            paths,
            colors=BLUE if keep else SKY,
            linewidths=(1.14 if keep else 1.65) if site else (0.68 if keep else 0.87),
            alpha=(0.80 if site else 0.68 if straight else 0.51) if keep else 0.80,
            zorder=2 if keep else 1,
        )
        lines.set_rasterized(True)
        ax.add_collection(lines, autolim=False)
        if keep:
            end = np.array([p[-1] for p in paths])
            ax.plot(
                *end.T,
                "o",
                ms=2.25 if straight or site else 1.85,
                mew=0,
                c=ORANGE,
                alpha=0.82,
                zorder=3,
                rasterized=True,
            )


def row_name(fig, ax, i):
    y = (ax.get_position().y0 + ax.get_position().y1) / 2
    fig.text(
        0.021,
        y,
        PLANNERS[i],
        va="center",
        ha="center",
        rotation=90,
        rotation_mode="anchor",
        fontsize=10.5,
        weight="bold",
    )


def bundles(fig, groups):
    heading(fig, 0.727, "(b)  Ego paths before failure")
    path_key(fig, 0.727)
    grid = fig.add_gridspec(
        2,
        4,
        left=0.112,
        right=0.984,
        top=0.678,
        bottom=0.396,
        wspace=0.115,
        hspace=0.325,
    )
    for k, ((group, method), (tracks, reps, _)) in enumerate(groups.items()):
        i, j = divmod(k, 4)
        assert method == study.METHODS[j]
        ax = fig.add_subplot(grid[i, j])
        ax.set(
            xlim=(6, -6),
            ylim=(-4, 200) if not i else (-2, 110),
            xticks=[4, 0, -4],
            yticks=[0, 50, 100, 150, 200] if not i else [0, 25, 50, 75, 100],
        )
        ax.set_facecolor(style.PAPER_BG_NEUTRAL)
        for x in (-2, 2):
            ax.axvline(x, color=SKY, lw=0.85, ls=(0, (5, 3)), zorder=0.4)
        for x in (-6, 6):
            ax.axvline(x, c=GRAY, lw=1, zorder=0.5)
        ax.tick_params(length=2.2, pad=2, labelleft=j == 0, labelbottom=i == 1)
        ax.set_title(
            f"{TITLES[j]}   {len(reps)}/{len(tracks)}",
            fontsize=10.2,
            weight="bold",
            pad=5,
        )
        if j == 0:
            row_name(fig, ax, i)
            ax.set_ylabel("Forward (m)", labelpad=3)
        overlay(ax, tracks, reps, straight=True)
    fig.text(
        0.545,
        0.355,
        "Lateral position (m)      ·      Representative paths / distinct failures",
        ha="center",
        va="center",
        fontsize=10.2,
    )


def motion(fig, rows, groups):
    heading(fig, 0.322, "(c)  Neighbor positions")
    fig.legend(
        [Line2D([], [], marker="^", ls="", color=ORANGE, ms=7)],
        ["Ego"],
        loc="center",
        bbox_to_anchor=(0.334, 0.322),
        handletextpad=0.1,
    )
    fig.text(0.414, 0.322, "Density (%/m²)", va="center")
    grid = fig.add_gridspec(
        2,
        4,
        left=0.112,
        right=0.984,
        top=0.266,
        bottom=0.055,
        wspace=0.115,
        hspace=0.366,
    )
    extent = (study.X[0], study.X[-1], study.Y[0], study.Y[-1])
    norm = PowerNorm(gamma=0.29, vmin=0, vmax=3)
    for k, (key, (_, _, field)) in enumerate(groups.items()):
        i, j = divmod(k, 4)
        assert key == rows.index[k] and key[1] == study.METHODS[j]
        ax = fig.add_subplot(grid[i, j])
        assert field.min() >= 0 and field.max() <= norm.vmax
        image = ax.imshow(
            field,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap=SPATIAL,
            norm=norm,
            interpolation="nearest",
        )
        ax.contour(
            field,
            origin="lower",
            extent=extent,
            levels=[0.1, 0.5],
            colors=[BLUE, "white"],
            linewidths=[0.56, 0.52],
        )
        ax.plot(0, 0, "^", ms=7.1, mec="white", mew=0.65, color=ORANGE, zorder=4)
        ax.invert_xaxis()
        ax.set(yticks=[-150, -75, 0, 75, 150], xticks=[8, 4, 0, -4, -8])
        ax.tick_params(length=2.2, pad=2, labelleft=j == 0, labelbottom=i == 1)
        ax.set_title(
            f"{NAMES[j]}   {rows.at[key, 'covered_cells_12']} types",
            fontsize=10.5,
            weight="bold",
            pad=6,
        )
        if j == 0:
            ax.set_ylabel("Longitudinal (m)", labelpad=3)
            row_name(fig, ax, i)
    key = color_key(
        fig, image, (0.587, 0.321, 0.389, 0.009), [0, 0.01, 0.1, 0.5, 1, 2, 3]
    )
    key.ax.axvline(0.1, color=BLUE, lw=0.8)
    key.ax.axvline(0.5, color="white", lw=0.8)
    fig.text(
        0.545,
        0.013,
        "Lateral offset from ego (m)     ·     12 possible types from 3 risk levels and 4 interaction classes",
        ha="center",
        va="center",
        fontsize=10.5,
    )


def roundabout(fig, groups):
    heading(fig, 0.976, "(a)  rounD    Flow-Planner")
    path_key(fig, 0.976)
    graph = road_graph("rounD")
    grid = fig.add_gridspec(
        1, 4, left=0.012, right=0.988, top=0.916, bottom=0.754, wspace=0.050
    )
    for j, ((_, method), (paths, reps, _)) in enumerate(groups.items()):
        ax = fig.add_subplot(grid[j])
        assert method == study.METHODS[j]
        road(ax, graph, (80, -45), 106, 81)
        overlay(ax, paths, reps, straight=False)
        ax.set_title(
            f"{TITLES[j]}   {len(reps)}/{len(paths)}",
            weight="bold",
            pad=5,
            fontsize=10.5,
        )
        if j == 0:
            ax.plot([71, 71, 91, 91], [-50, -52, -52, -50], color=INK, lw=0.95)
            ax.text(81, -44.5, "20 m", ha="center", va="center", fontsize=9.5)
    fig.text(
        0.5,
        0.726,
        "Representative paths / distinct failures     ·     450,000 simulation steps per method",
        va="center",
        ha="center",
        fontsize=10.0,
    )


def cross_domain(fig, rows, modes):
    """Apply a shared denominator within each planner and proposal method."""
    grid = fig.add_gridspec(
        5, 4, left=0.231, right=0.977, top=0.613, bottom=0.116, wspace=0.19, hspace=0.19
    )
    labels = [
        "highD\nCaRL",
        "highD\nDiffusion\nPlanner",
        "exiD‡\nCaRL",
        "rounD‡\nFlow-Planner",
        "inD\nVectorPlanner",
    ]
    headers = ["(b) Failure mix", "(c) Seeds", "(d) Top seed", "(e) Paths at 1 m"]
    mode_colors = [BLUE, style.PAPER_ORANGE_MID, INK]
    handles = [
        Patch(facecolor=c, label=s)
        for c, s in zip(
            mode_colors, ["Collision only", "Off-road only", "Both†"], strict=True
        )
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.003, 0.677),
        ncol=3,
        fontsize=10.2,
        columnspacing=0.95,
        handlelength=1.18,
        borderaxespad=0,
    )
    fig.text(
        0.98,
        0.677,
        "1 m threshold for trajectory similarity",
        ha="right",
        va="center",
        fontsize=10,
    )
    y = np.arange(4)
    for i, (group, label) in enumerate(zip(study.GROUPS, labels, strict=True)):
        data = rows.loc[group]
        assert tuple(data.index) == study.METHODS
        fractions = modes.loc[group].div(data.F, axis=0) * 100
        axes = [fig.add_subplot(grid[i, j]) for j in range(4)]
        mix, seeds, top, cover = axes
        for j, ax in enumerate(axes):
            if not i:
                ax.set_title(headers[j], weight="bold", fontsize=10.5, pad=8)
            ax.set(ylim=(3.5, -0.5), yticks=[])
            ax.spines["bottom"].set_visible(i == 4)
            ax.tick_params(
                axis="x", length=2.5 if i == 4 else 0, labelbottom=i == 4, pad=2
            )
            if i == 4:
                ax.set_xlabel(
                    ["Share (%)", "Count", "Share (%)", "Count"][j], labelpad=3
                )
        bounds = mix.get_position()
        fig.text(
            0.076,
            (bounds.y0 + bounds.y1) / 2,
            label,
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            linespacing=1.17,
        )
        names = [
            name + ("†" if both else "")
            for name, both in zip(NAMES, fractions.both, strict=True)
        ]
        mix.set(xlim=(0, 100), xticks=[0, 50, 100], yticks=y, yticklabels=names)
        mix.tick_params(axis="y", length=0, pad=4, labelsize=10)
        mix.get_yticklabels()[-1].set_weight("bold")
        baseline = np.zeros(4)
        for col, color in zip(study.MODES, mode_colors, strict=True):
            mix.barh(
                y, fractions[col], left=baseline, height=0.72, color=color, linewidth=0
            )
            baseline += fractions[col].to_numpy()
        np.testing.assert_allclose(baseline, 100)
        for axis, values, limit, ticks in [
            (seeds, data.unique_roots.to_numpy(), 240, [0, 120, 240]),
            (top, data.max_single_root_share.to_numpy() * 100, 70, [0, 30, 60]),
        ]:
            assert max(values) <= limit
            axis.barh(y, values, color=METHOD_COLORS, height=0.80)
            axis.set(xlim=(0, limit), xticks=ticks)
            if axis is top and group == "exiD":
                axis.vlines([30, 60], -0.5, 2.5, lw=0.5, color=GRID, zorder=0)
            else:
                axis.grid(axis="x", lw=0.5, color=GRID)
        for k, share in enumerate(data.max_single_root_share * 100):
            if share < 1:
                top.annotate(
                    f"{share:.1f}%",
                    (share, k),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.5,
                )
            if group == "exiD" and k >= 2:
                inside = share > 50
                top.annotate(
                    f"{share:.1f}%",
                    (share, k),
                    xytext=(-3 if inside else 3, -0.55 if inside else 0),
                    textcoords="offset points",
                    ha="right" if inside else "left",
                    va="center",
                    color="white" if inside else INK,
                    weight="bold",
                    fontsize=9.5,
                )
        for k in [2, 3]:
            if data.unique_roots.iloc[k] >= 10:
                continue
            seeds.annotate(
                str(data.unique_roots.iloc[k]),
                (data.unique_roots.iloc[k], k),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.5,
            )
        paths = data.covered_1m.to_numpy()
        cover.barh(y, paths, color=METHOD_COLORS, height=0.82)
        cover.set(xlim=(0, 260), xticks=[0, 120, 240])
        for k in [2, 3]:
            v = paths[k]
            inside = v > 200
            cover.annotate(
                str(v),
                (v, k),
                xytext=(-3 if inside else 3, -0.55 if inside else 0),
                textcoords="offset points",
                ha="right" if inside else "left",
                va="center",
                color="white" if inside else INK,
                fontsize=9.5,
                weight="bold",
            )
    carl = rows.loc["carl", "covered_2m"]
    fig.text(
        0.50,
        0.050,
        f"At a 2 m threshold, highD CaRL yields {carl.cem} representative paths for CEM and {carl.adaptive_default} for Ours.",
        ha="center",
        va="center",
        fontsize=9.8,
    )
    fig.text(
        0.50,
        0.018,
        "† One failure involved both outcomes.     ‡ Ours used a separate random stream.",
        ha="center",
        va="center",
        fontsize=9.8,
    )


def site_view(domain, graph, positions):
    """Use one rigid viewport per road, shared across the four methods."""
    if domain == "exiD":
        # Align the long side of each map so all ramps fit at a single scale.
        corners = shapely.get_coordinates(shapely.oriented_envelope(graph.drivable))
        edges = np.diff(corners, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        i = np.argmax(lengths)
        u, v = edges[i] / lengths[i] * np.sign(edges[i, 0])
        rotation = np.array([[u, -v], [v, u]])
        origin = (corners[0] + corners[2]) / 2
        size = (680, 210)
    else:
        assert domain == "inD"
        rotation = np.eye(2)
        origin = (positions.max(axis=0) + positions.min(axis=0)) / 2
        size = (158, 110)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1e-12)
    assert np.linalg.det(rotation) > 0
    assert (abs((positions - origin) @ rotation) < np.asarray(size) / 2).all()
    return origin, rotation, size


def basemap(ax, graph, view, ramp):
    origin, rotation, (width, height) = view
    ax.set(xlim=(-width / 2, width / 2), ylim=(-height / 2, height / 2), aspect="equal")
    ax.set_axis_off()
    body = shapely.transform(graph.drivable, lambda xy: (xy - origin) @ rotation)
    region = body.intersection(shapely.box(*ax.viewLim.extents))
    for polygon in shapely.get_parts(region):
        if polygon.geom_type == "Polygon" and not polygon.is_empty:
            ax.fill(
                *polygon.exterior.xy,
                fc=GRID,
                ec=GRAY,
                lw=0.26 if ramp else 0.4,
                zorder=0,
            )
            for hole in polygon.interiors:
                ax.fill(*hole.xy, fc="white", ec=GRAY, lw=0.28, zorder=0.1)
    for lane in graph.lanes.values():
        draw_path(
            ax,
            (lane.center - origin) @ rotation,
            color="white",
            lw=0.19 if ramp else 0.5,
            ls=(0, (4, 4)),
            zorder=0.4,
        )


def site_figure(fig, domain, table, panels):
    ramp = domain == "exiD"
    data = table[table.domain.eq(domain)]
    maps = (
        data[["topology", "site_id", "variant"]]
        .drop_duplicates()
        .sort_values("topology")
    )
    title = "exiD   CaRL" if ramp else "inD   VectorPlanner"
    height = fig.get_figheight()
    heading(fig, 1 - 0.17 / height, title)
    path_key(fig, 1 - 0.17 / height)
    fig.text(
        0.057,
        1 - 0.652 / height,
        "All sites",
        weight="bold",
        fontsize=10,
        ha="center",
        va="center",
    )
    left, right = 0.116, 0.988
    grid = fig.add_gridspec(
        len(maps),
        4,
        left=left,
        right=right,
        top=1 - 0.96 / height,
        bottom=0.66 / height,
        wspace=0.06,
        hspace=0.52 if ramp else 0.245,
    )
    totals = data.groupby("method")[["covered_1m", "F"]].sum()
    for i, (topo, site, variant) in enumerate(maps.itertuples(index=False, name=None)):
        graph = road_graph(domain, topology=topo)
        assert (graph.spec.site, graph.spec.variant) == (site, variant)
        # Both versions of inD site 1 use the same window.
        indices = maps.loc[maps.site_id.eq(site), "topology"]
        positions = np.vstack(
            [
                path
                for n in indices
                for m in study.METHODS
                for path in panels[domain, n, m][0].values()
            ]
        )
        view = site_view(domain, graph, positions)
        origin, rotation, (width, _) = view
        for j, method in enumerate(study.METHODS):
            ax = fig.add_subplot(grid[i, j])
            tracks, selected = panels[domain, topo, method]
            projected = {k: (xy - origin) @ rotation for k, xy in tracks.items()}
            basemap(ax, graph, view, ramp)
            overlay(ax, projected, selected, straight=False, site=True)
            bounds = ax.get_position()
            center = (bounds.x0 + bounds.x1) / 2
            if not i:
                total = totals.loc[method]
                fig.text(
                    center,
                    1 - 0.46 / height,
                    TITLES[j],
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    weight="bold",
                    color=INK if j != 3 else BLUE,
                )
                fig.text(
                    center,
                    1 - 0.652 / height,
                    f"{total.covered_1m} / {total.F}",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    weight="bold",
                )
            ax.set_title(
                f"{len(selected)} / {len(tracks)}",
                fontsize=10,
                pad=3.6,
                weight="normal",
            )
            if not j:
                label = f"Site {site}"
                if not ramp and site == 1:
                    label += "\n" + (
                        "Roadworks" if variant == "construction" else "Standard"
                    )
                fig.text(
                    0.057,
                    (bounds.y0 + bounds.y1) / 2,
                    label,
                    va="center",
                    ha="center",
                    weight="bold",
                    fontsize=10,
                    linespacing=1.25,
                )
    scale = 100 if ramp else 20
    x = 0.057
    span = bounds.width * scale / width
    fig.add_artist(
        Line2D(
            [x - span / 2, x - span / 2, x + span / 2, x + span / 2],
            np.array([0.54, 0.48, 0.48, 0.54]) / height,
            transform=fig.transFigure,
            c=INK,
            lw=1,
        )
    )
    fig.text(x, 0.36 / height, f"{scale} m", va="center", ha="center")
    fig.text(
        0.55,
        0.41 / height,
        "Representative paths / distinct failures     ·     450,000 steps per method across all sites",
        va="center",
        ha="center",
        fontsize=10,
    )
    note = (
        "Ours used a separate random stream. Each map is rotated to align the highway."
        if ramp
        else "All methods used a common random stream. Site 1 includes two road layouts."
    )
    fig.text(0.55, 0.17 / height, note, va="center", ha="center", fontsize=9.8)


def draw_sites():
    rows = study.summary()
    table, panels = study.site_data(rows)
    pd.testing.assert_frame_equal(table, pd.read_csv(study.SITES))
    plt = style.manuscript_pyplot()
    for domain in study.SITE_DOMAINS:
        height = 6.10 if domain == "exiD" else 7.88
        fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, height), dpi=300)
        site_figure(fig, domain, table, panels)
        export(
            plt,
            fig,
            FIGURES / "ads" / domain / f"{domain.lower()}_search_diversity.png",
        )


def export(plt, fig, path):
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, path.stem)
    print(save_research_figure(fig, path))
    plt.close(fig)


def draw():
    rows, modes, _ = study.read()
    high = {
        key: study.path_set(key, row)
        for key, row in rows[rows.domain.eq("highD")].iterrows()
    }
    ring = {
        key: study.path_set(key, row)
        for key, row in rows[rows.domain.eq("rounD")].iterrows()
    }
    plt = style.manuscript_pyplot()
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 9.12), dpi=300)
    collisions(fig, study.example(high[("carl", "adaptive_default")][1]))
    bundles(fig, high)
    motion(fig, rows, high)
    export(plt, fig, MAIN)
    fig = plt.figure(figsize=(style.IEEE_DOUBLE_WIDTH, 7.72), dpi=300)
    roundabout(fig, ring)
    cross_domain(fig, rows, modes)
    export(plt, fig, SUPPLEMENT)
    draw_sites()


if __name__ == "__main__":
    draw()
