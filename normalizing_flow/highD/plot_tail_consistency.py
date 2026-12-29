"""Render highD neighborhood and joint motion distributions from the released conditions."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

from .tail_consistency import (
    BINS,
    NEAR_M,
    REPORT,
    bin_masses,
    load_groups,
    spatial_density,
    statistics,
)

OUTPUT = FIGURES / "normalizing_flow/highD"
NAMES = ("Natural", "Recorded tail", "Ours")
INK, GRAY, GRID = style.PAPER_INK, style.PAPER_MUTED, style.PAPER_GRID
BLUE, SKY, PALE = style.PAPER_BLUE_DARK, style.PAPER_BLUE_MID, style.PAPER_BLUE_LIGHT
ORANGE = style.PAPER_ORANGE_DARK
COLORS = (GRAY, ORANGE, BLUE)
FILLS = (GRID, style.PAPER_ORANGE_LIGHT, SKY)
LINES = ((0, (1.3, 1.7)), (0, (4, 2)), "-")
MASS = LinearSegmentedColormap.from_list("mass", [GRID, PALE, SKY, BLUE, INK])
SPATIAL = LinearSegmentedColormap.from_list("spatial", ["white", GRID, PALE, SKY, BLUE, INK])


def export(fig, name):
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, name)
    print(save_research_figure(fig, OUTPUT / f"{name}.png"))


def heatmap(ax, field, feature, norm, cmap):
    x, y = BINS[feature]
    positive = field[field > 0]
    assert norm.vmin <= positive.min() and positive.max() <= norm.vmax
    return ax.imshow(
        np.ma.masked_equal(field, 0),
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )


def color_key(fig, image, bounds, ticks):
    scale = fig.colorbar(
        image,
        cax=fig.add_axes(bounds, label="<colorbar>"),
        orientation="horizontal",
        ticks=ticks,
    )
    scale.outline.set_visible(False)
    scale.set_ticklabels([f"{value:g}" for value in ticks])
    scale.ax.minorticks_off()
    scale.ax.tick_params(length=2.5, pad=2)
    return scale


def _title(ax, letter, title, pad=7):
    ax.set_title(f"({letter})  {title}", loc="left", weight="bold", pad=pad)


def _legend(fig):
    handles = []
    for i in range(3):
        bar = Patch(facecolor=FILLS[i], edgecolor=COLORS[i], linewidth=0.7)
        line = Line2D([], [], color=COLORS[i], ls=LINES[i], lw=1.6)
        handles.append((bar, line))
    fig.legend(
        handles,
        NAMES,
        ncols=3,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.002),
        fontsize=10.5,
        columnspacing=2.2,
        handlelength=2.2,
    )


def _scene_curves(axes, groups, *, radial=False):
    counts, nearby, risk = axes
    _title(counts, "d", "Neighborhood size")
    _title(nearby, "e", "≥2 neighbors in range")
    _title(risk, "f", "Initial risk exceedance")
    for ax in axes:
        style.style_axes(ax, axis="y")
        ax.set(ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
    slots = groups[0].mask.shape[1]
    counts.set(
        ylabel="Scenes (%)",
        ylim=(0, 55),
        yticks=[0, 10, 20, 30, 40, 50],
        xticks=range(slots + 1),
        xlabel="Neighbors per scene",
        xlim=(-0.55, slots + 0.55),
    )
    nearby.set(xlim=(0, 150), xticks=[0, 50, 100, 150], xlabel="Longitudinal range (m)")
    risk.set(xlim=(0, 0.85), xticks=[0, 0.2, 0.4, 0.6, 0.8], xlabel="Initial intrusion threshold")
    if radial:
        counts.set(ylim=(0, 35), yticks=[0, 10, 20, 30])
        nearby.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Radius from ego (m)")
        risk.set(xlim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1])
    nearby.axvline(NEAR_M, color=GRAY, lw=0.8, ls=(0, (3, 3)))
    nearby.text(NEAR_M + 5, 92, f"{NEAR_M} m", fontsize=9.5, va="center")
    for i, group in enumerate(groups):
        n = len(group.mask)
        freq = np.bincount(group.mask.sum(axis=1), minlength=slots + 1) * (100 / n)
        counts.bar(
            np.arange(slots + 1) + (i - 1) * 0.268,
            freq,
            width=0.25,
            lw=0.6,
            facecolor=FILLS[i],
            edgecolor=COLORS[i],
        )
        for ax, values in ((nearby, group.second_distance), (risk, group.intrusion)):
            # Use all scenes, including s(0) = 0 and those with fewer than two neighbors.
            limit = ax.get_xlim()[1]
            x = np.unique(np.r_[0, values[values <= limit], limit])
            pct = np.searchsorted(np.sort(values), x, side="right") * (100 / n)
            ax.step(
                x,
                100 - pct if ax is risk else pct,
                where="post",
                ls=LINES[i],
                color=COLORS[i],
                lw=(1.55, 1.9, 1.25)[i],
                zorder=(2, 4, 3)[i],
            )


def neighborhood(groups, stats):
    plt = style.manuscript_pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(style.IEEE_DOUBLE_WIDTH, 5.96), height_ratios=(1.45, 1))
    fig.subplots_adjust(left=0.091, right=0.977, top=0.899, bottom=0.157, hspace=0.72, wspace=0.278)
    norm = PowerNorm(gamma=0.29, vmin=0, vmax=2)
    for i, (ax, group) in enumerate(zip(axes[0], groups, strict=True)):
        row = stats.iloc[i]
        _title(ax, "abc"[i], NAMES[i], pad=22)
        ax.set_title(f"n = {len(group.mask):,}", loc="right", fontsize=10, pad=22)
        outside = row.neighbors_ahead_150m + row.neighbors_behind_150m
        subtitle = f"{row.neighbors:,} neighbors" + (f" ({outside} outside)" if outside else "")
        ax.text(0, 1.045, subtitle, transform=ax.transAxes, fontsize=10)
        density = spatial_density(group)
        image = heatmap(ax, density, "positions", norm, SPATIAL)
        ax.contour(
            density,
            origin="lower",
            extent=image.get_extent(),
            levels=[0.1, 0.5],
            colors=[BLUE, "white"],
            linewidths=[0.6, 0.55],
        )
        # Positive lateral offsets appear to the left when the ego points upward.
        ax.invert_xaxis()
        ax.set(xticks=[6, 3, 0, -3, -6], yticks=np.arange(-150, 151, 50))
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Longitudinal offset (m)")
        for offset in (-NEAR_M, NEAR_M):
            ax.axhline(offset, lw=0.8, ls=(0, (3, 3)), color=GRAY)
        ax.plot(0, 0, "^", ms=7, mec="white", mew=0.6, color=ORANGE)
    axes[0, 1].set_xlabel("Lateral offset (m, positive to the left)")
    fig.legend(
        [Line2D([], [], marker="^", ls="", color=ORANGE, ms=7)],
        ["Ego"],
        loc="center left",
        bbox_to_anchor=(0.072, 0.476),
        handletextpad=0.1,
    )
    fig.text(0.193, 0.476, "Neighbor density (%/m²)", va="center", fontsize=10.5)
    key = color_key(fig, image, (0.435, 0.467, 0.53, 0.019), [0, 0.01, 0.1, 0.5, 1, 2])
    key.ax.axvline(0.1, color=BLUE, lw=0.8)
    key.ax.axvline(0.5, color="white", lw=0.8)
    _scene_curves(axes[1], groups)
    _legend(fig)
    try:
        export(fig, "highd_neighborhood")
    finally:
        plt.close(fig)


def _joint_canvas(plt):
    """Two comparable rows of three joint distributions with measured marginal axes."""
    width, height = style.IEEE_DOUBLE_WIDTH, 6.24
    fig = plt.figure(figsize=(width, height))
    # Marginal axes share the corresponding physical edge of every joint plot.
    left, bottom, dx, dy = 0.64, 0.94, 2.205, 2.84
    size, side, gap = 1.54, 0.345, 0.055

    def grid(x, y, w, h):
        spec = fig.add_gridspec(
            2,
            3,
            left=x / width,
            right=(x + 2 * dx + w) / width,
            bottom=y / height,
            top=(y + dy + h) / height,
            wspace=(dx - w) / w,
            hspace=(dy - h) / h,
        )
        return [[fig.add_subplot(spec[i, j]) for j in range(3)] for i in range(2)]

    joint = grid(left, bottom, size, size)
    top = grid(left, bottom + size + gap, size, side)
    right = grid(left + size + gap, bottom, side, size)
    return fig, joint, top, right


def _marginal(ax, values, edges, column, horizontal):
    assert np.isclose(values.sum(), 100) and values.max() <= 40
    orientation = "horizontal" if horizontal else "vertical"
    draw = ax.barh if horizontal else ax.bar
    draw(
        edges[:-1],
        values,
        np.diff(edges),
        align="edge",
        color=FILLS[column],
        linewidth=0,
        antialiased=False,
    )
    ax.stairs(values, edges, orientation=orientation, lw=1.0, color=COLORS[column], zorder=2)
    limit = (edges[0], edges[-1])
    ax.tick_params(length=2, pad=2)
    if horizontal:
        ax.set(xlim=(0, 40), ylim=limit, xticks=[40], xticklabels=["40%"], yticks=[])
        ax.spines["bottom"].set_color(GRAY)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.get_xticklabels()[0].set_ha("right")
    else:
        ax.set(xlim=limit, ylim=(0, 40), yticks=[40], yticklabels=["40%"], xticks=[])
        ax.spines["left"].set_color(GRAY)
        ax.spines["left"].set_linewidth(0.5)
        if column:
            ax.tick_params(left=False, labelleft=False)


def joint_motion(groups, stats):
    plt = style.manuscript_pyplot()
    fig, joint, top, right = _joint_canvas(plt)
    norm = LogNorm(vmin=0.001, vmax=20)
    for i, feature in enumerate(("leader", "pairs")):
        x, y = BINS[feature]
        for j, group in enumerate(groups):
            ax, above, side = joint[i][j], top[i][j], right[i][j]
            mass, _ = bin_masses(group, feature)
            image = heatmap(ax, 100 * mass, feature, norm, MASS)
            _marginal(above, 100 * mass.sum(axis=0), x, j, False)
            _marginal(side, 100 * mass.sum(axis=1), y, j, True)
            _title(above, "abcdef"[3 * i + j], NAMES[j], pad=10)
            row = stats.iloc[j]
            n, unit = row[f"{feature}_n"], "scenes" if i == 0 else "pairs"
            side.annotate(
                f"{n:,} {unit}",
                xy=(1, 1),
                xycoords="axes fraction",
                xytext=(0, 38.8),
                textcoords="offset points",
                fontsize=9.5,
                ha="right",
                va="baseline",
            )
            rho = row[f"{feature}_spearman"]
            above.text(
                0.97,
                0.71,
                f"ρ = {rho:.2f}",
                transform=above.transAxes,
                fontsize=10,
                ha="right",
                va="center",
            )
            ax.axvline(0, lw=0.6, color=GRAY, ls=(0, (3, 3)))
            if i == 0:
                ax.set(xticks=[-20, -10, 0, 10, 20], yticks=np.arange(0, 151, 30))
            else:
                ax.set(xticks=[-20, -10, 0, 10, 20], yticks=np.arange(-100, 101, 50))
                ax.axhline(0, lw=0.6, color=GRAY, ls=(0, (3, 3)))
            if j:
                ax.tick_params(labelleft=False)
    joint[0][0].set_ylabel("Leader separation (m)")
    joint[1][0].set_ylabel("Gap reduction in 5.96 s (m)")
    for label, y in (
        ("Initial closing speed, ego − same-lane leader (m/s)", 0.536),
        ("Initial closing speed, rear − front neighbor in the same lane (m/s)", 0.083),
    ):
        fig.text(0.53, y, label, fontsize=10.5, va="center", ha="center")
    fig.text(0.096, 0.048, "Share per joint bin (%)", fontsize=10.5, va="center")
    color_key(fig, image, (0.335, 0.039, 0.622, 0.019), [0.001, 0.01, 0.1, 1, 10, 20])
    try:
        export(fig, "highd_joint_motion")
    finally:
        plt.close(fig)


def main():
    groups = load_groups()
    stats = statistics(groups)
    neighborhood(groups, stats)
    joint_motion(groups, stats)
    stats.to_csv(REPORT, index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
