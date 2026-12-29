"""Compare recorded and generated projected starts on ramps, a roundabout and junctions."""

import numpy as np
from matplotlib.colors import LogNorm, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from normalizing_flow.highD.plot_tail_consistency import (
    GRAY,
    MASS,
    NAMES,
    ORANGE,
    SPATIAL,
    _joint_canvas,
    _legend,
    _marginal,
    _scene_curves,
    _title,
    color_key,
)
from normalizing_flow.shared.curved_consistency import DOMAINS, load_groups
from tools import plot_style as style
from tools.figure_paths import FIGURES, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment


def export(fig, domain, label):
    stem = f"{domain.lower()}_{label}"
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, stem)
    print(save_research_figure(fig, FIGURES / "normalizing_flow" / domain / f"{stem}.png"))
    style.manuscript_pyplot().close(fig)


def spatial(group, limits):
    """Smooth the full extent, then crop only the view. The denominator includes distant actors."""
    dx, dy = 0.25, 0.5
    x, y = group.positions
    w, h = limits
    xs = np.arange(-w - 4, w + 4 + dx, dx)
    ys = np.arange(-h - 8, h + 8 + dy, dy)
    hist = np.histogram2d(x, y, (xs, ys))[0]
    density = gaussian_filter(hist.T, sigma=(3, 3), mode="constant")[16:-16, 16:-16]
    outside = np.count_nonzero((np.abs(x) > w) | (np.abs(y) > h))
    return density * (100 / len(x) / dx / dy), outside


def neighborhood(domain, groups):
    plt = style.manuscript_pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(style.IEEE_DOUBLE_WIDTH, 6.08), height_ratios=(1.45, 1))
    fig.subplots_adjust(left=0.091, right=0.977, top=0.899, bottom=0.157, hspace=0.72, wspace=0.278)
    w, h = (40, 120) if domain == "exiD" else (60, 80)
    norm = PowerNorm(gamma=0.28, vmin=0, vmax=0.6)
    for j, (ax, group) in enumerate(zip(axes[0], groups, strict=True)):
        _title(ax, "abc"[j], NAMES[j], pad=22)
        ax.set_title(f"n = {len(group.mask):,}", loc="right", fontsize=9.5, pad=22)
        field, outside = spatial(group, (w, h))
        assert field.max() <= norm.vmax
        ax.text(
            0,
            1.045,
            f"{group.mask.sum():,} neighbors · {outside:,} outside",
            transform=ax.transAxes,
            fontsize=9.5,
        )
        image = ax.imshow(
            field,
            origin="lower",
            extent=(-w, w, -h, h),
            aspect="auto",
            cmap=SPATIAL,
            interpolation="nearest",
            norm=norm,
        )
        ax.invert_xaxis()
        ax.add_patch(Circle((0, 0), 20, fill=False, ls=(0, (3, 2)), ec=GRAY, lw=0.85))
        ax.plot(0, 0, "^", ms=7, mec="white", mew=0.6, color=ORANGE)
        ax.set(xticks=np.linspace(-w, w, 5), yticks=np.linspace(-h, h, 5))
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Longitudinal offset (m)")
    axes[0, 1].set_xlabel(f"{domain}   ·   Lateral offset (m, positive to the left)")
    fig.legend(
        [Line2D([], [], marker="^", ls="", color=ORANGE, ms=7)],
        ["Ego"],
        loc="center left",
        bbox_to_anchor=(0.072, 0.476),
        handletextpad=0.1,
    )
    fig.text(0.193, 0.476, "Neighbor density (%/m²)", va="center", fontsize=10.5)
    color_key(fig, image, (0.435, 0.467, 0.53, 0.019), [0, 0.001, 0.01, 0.05, 0.2, 0.6])
    _scene_curves(axes[1], groups, radial=True)
    _legend(fig)
    export(fig, domain, "neighborhood")


def joint_motion(domain, groups):
    plt = style.manuscript_pyplot()
    fig, joint, top, right = _joint_canvas(plt)
    norm = LogNorm(vmin=0.00009, vmax=20)
    # Keep every pair. The same axes are used for a given task and road geometry.
    vmax, distance, dv, dr = {
        "exiD": (100, 400, 2, 5),
        "rounD": (30, 120, 1, 2),
        "inD": (60, 150, 2, 2),
    }[domain]
    x = np.arange(-vmax, vmax + dv, dv)
    y = np.arange(0, distance + dr, dr)
    for i, feature in enumerate(("nearest", "pairs")):
        for j, group in enumerate(groups):
            ax, above, side = joint[i][j], top[i][j], right[i][j]
            v, r = getattr(group, feature)
            bins = np.histogram2d(v, r, (x, y))[0].T
            assert bins.sum() == len(v)
            mass = bins * (100 / len(v))
            assert norm.vmin <= mass[mass > 0].min() and mass.max() <= norm.vmax
            image = ax.imshow(
                np.ma.masked_equal(mass, 0),
                extent=(-vmax, vmax, 0, distance),
                cmap=MASS,
                norm=norm,
                interpolation="nearest",
                origin="lower",
                aspect="auto",
            )
            _marginal(above, mass.sum(axis=0), x, j, False)
            _marginal(side, mass.sum(axis=1), y, j, True)
            _title(above, "abcdef"[3 * i + j], NAMES[j], pad=10)
            side.annotate(
                f"n = {len(v):,}",
                xy=(1, 1),
                xycoords="axes fraction",
                xytext=(0, 38.8),
                textcoords="offset points",
                fontsize=9.5,
                ha="right",
                va="baseline",
            )
            rho = spearmanr(v, r).statistic
            ax.text(
                0.04,
                0.946,
                f"ρ = {rho:.2f}",
                transform=ax.transAxes,
                fontsize=10,
                va="top",
                ha="left",
                color=style.PAPER_INK,
            )
            ax.axvline(0, lw=0.6, color=GRAY, ls=(0, (3, 3)))
            ax.set(
                xticks=np.linspace(-vmax, vmax, 5),
                yticks=np.arange(0, distance + 1, {"rounD": 30, "inD": 30, "exiD": 100}[domain]),
            )
            if j:
                ax.tick_params(labelleft=False)
        joint[i][0].set_ylabel("Center distance (m)")
    for label, ypos in (
        ("Ego and its nearest neighbor", 0.536),
        ("All co-visible neighbor pairs", 0.083),
    ):
        fig.text(
            0.53,
            ypos,
            f"{domain}   ·   {label}   ·   Radial closing speed (m/s)",
            fontsize=10.5,
            va="center",
            ha="center",
        )
    fig.text(0.096, 0.048, "Share per joint bin (%)", fontsize=10.5, va="center")
    color_key(fig, image, (0.335, 0.039, 0.622, 0.019), [0.0001, 0.001, 0.01, 0.1, 1, 10, 20])
    export(fig, domain, "joint_motion")


def render(domain, groups):
    neighborhood(domain, groups)
    joint_motion(domain, groups)


if __name__ == "__main__":
    for dataset in DOMAINS:
        render(dataset, load_groups(dataset))
