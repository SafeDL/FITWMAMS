"""Paired highD driver responses with margins and explicit lateral limitations."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from hierarchical_world_model.comparison.style_response import MODELS, ROOT, measure
from tools import plot_style as style
from tools.figure_paths import research_figure_directory, save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment

OUTPUT = (
    research_figure_directory(ROOT.parent / "dataset_comparison/style_takeover")
    / "highd_style_response.png"
)
BLUE, ORANGE, INK, GRAY = (
    style.PAPER_BLUE_DARK,
    style.PAPER_ORANGE_DARK,
    style.PAPER_INK,
    style.PAPER_MUTED,
)
PALE = style.PAPER_BLUE_LIGHT
NAMES = ("Fixed IDM", "Population draw", "Ours")
STYLES = (
    {"color": ORANGE, "ls": "--", "lw": 1.6},
    {"color": GRAY, "ls": "-.", "lw": 1.35},
    {"color": BLUE, "lw": 1.75},
)
BOUNDS = ((-4.8, 2.8), (0, 2.3))


def joint(ax, data, row, col, cmap, norm):
    source = data.recorded.to_numpy()
    target = data[MODELS[col]].to_numpy()
    limits = BOUNDS[row]
    count, edges, _ = np.histogram2d(source, target, range=(limits, limits), bins=42)
    assert count.sum() == len(data)
    image = ax.pcolormesh(
        edges, edges, np.ma.masked_equal(count.T, 0.0), cmap=cmap, norm=norm
    )
    ax.plot(limits, limits, color=INK, ls=(0, (3, 3)), lw=0.9)
    ticks = [-4, -2, 0, 2] if row == 0 else [0, 1, 2]
    ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks, aspect="equal")
    style.style_axes(ax, grid=False)
    if col == 0:
        ax.set_ylabel("Simulated (m/s)" if row == 0 else "Simulated (s)")
    if col == 1:
        ax.set_xlabel("Recorded (m/s)" if row == 0 else "Recorded (s)", labelpad=1)
    if col != 0:
        ax.tick_params(labelleft=False)
    label = "abcdef"[row * 3 + col]
    ax.text(
        0.5,
        1.21,
        f"({label})  {NAMES[col]}",
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10.5,
        transform=ax.transAxes,
    )
    mae = np.mean(np.abs(source - target))
    ax.text(
        0.045 if not row else 0.955,
        0.945 if not row else 0.065,
        f"MAE {mae:.3f}",
        ha="left" if not row else "right",
        va="top" if not row else "bottom",
        weight="bold",
        fontsize=9.5,
        color=BLUE,
        transform=ax.transAxes,
    )
    top = ax.inset_axes([0, 1.035, 1, 0.14])
    right = ax.inset_axes([1.035, 0, 0.14, 1])
    for a, x, orientation, color in [
        (top, source, "vertical", GRAY),
        (right, target, "horizontal", BLUE),
    ]:
        hist = np.histogram(x, edges)[0] / len(data)
        a.stairs(
            hist, edges, orientation=orientation, fill=True, color=color, alpha=0.3
        )
        a.stairs(hist, edges, orientation=orientation, color=color, lw=0.7)
        if a is top:
            a.set(xlim=limits, ylim=(0, 0.19))
        else:
            a.set(ylim=limits, xlim=(0, 0.19))
        assert hist.max() <= 0.19
        a.set_axis_off()
    return image


def behavior(axes, errors, lateral, social):
    traj, side, gate = axes
    for ax, title in zip(
        axes,
        ["(g)  Trajectory error", "(h)  Lateral motion", "(i)  Social evidence"],
        strict=True,
    ):
        ax.set_title(title, weight="bold", loc="left", pad=7, fontsize=10.7)
        style.style_axes(ax, axis="y")
    t = np.arange(100) / 25
    for m, setting in zip(MODELS, STYLES, strict=True):
        traj.plot(t, errors[m].mean(0), **setting)
    traj.set(
        xlim=(0, 4),
        xticks=[0, 1, 2, 3, 4],
        ylim=(0, 3),
        yticks=[0, 1, 2, 3],
        xlabel="Time after handover (s)",
        ylabel="Mean error (m)",
    )
    for m, setting in zip(
        ("recorded", *MODELS),
        ({"color": INK, "ls": ":", "lw": 1.8}, *STYLES),
        strict=True,
    ):
        x = np.sort(lateral[m].abs())
        y = np.arange(len(x), 0, -1) / len(x) * 100
        side.step(np.r_[0, x], np.r_[y, 0], where="post", **setting)
    side.set(
        xlim=(0, 4.6),
        xticks=[0, 1, 2, 3, 4],
        ylim=(-4, 104),
        yticks=[0, 50, 100],
        xlabel="Lateral shift (m)",
        ylabel="Exceedance (%)",
    )
    side.axvline(2.5, ls=":", lw=0.9, color=GRAY)
    n = lateral.recorded.abs().gt(2.5).sum()
    assert not lateral[list(MODELS)].abs().gt(2.5).any().any()
    side.annotate(
        f"{n}/{len(lateral)}",
        xy=(3.2, n / len(lateral) * 100),
        xytext=(3.53, 34),
        ha="center",
        fontsize=9.5,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.85},
    )
    groups = [
        social.e_soc.eq(0),
        social.e_soc.between(0, 1, inclusive="neither"),
        social.e_soc.eq(1),
    ]
    values = [social.abs_mu_change[g].mean() for g in groups]
    gate.bar(range(3), values, fc=BLUE, width=0.59)
    gate.set(ylim=(0, 0.43), yticks=[0, 0.2, 0.4], ylabel="Posterior shift")
    gate.set_xticks(
        range(3),
        [
            f"{s}\n{g.sum()}"
            for s, g in zip(["None", "Partial", "Full"], groups, strict=True)
        ],
    )
    gate.text(0, 0.015, "0", va="bottom", ha="center", fontsize=10, weight="bold")


def draw():
    states, speed, gaps, errors, lateral, social = measure()
    # Subtract the same logged speed on both axes. Paired errors remain unchanged.
    relative = speed.sub(states["recorded"][:, 0, 3], axis=0)
    plt = style.manuscript_pyplot()
    fig = plt.figure(
        figsize=(style.IEEE_DOUBLE_WIDTH, 8.85), dpi=style.PAPER_FIGURE_DPI
    )
    cmap = LinearSegmentedColormap.from_list(
        "window_count", [PALE, style.PAPER_BLUE_MID, BLUE, INK]
    )
    norm = LogNorm(1, 32)
    fig.text(
        0.026,
        0.977,
        "highD    ·    Forced handover",
        fontsize=11.5,
        va="center",
        weight="bold",
    )
    fig.text(0.47, 0.977, "Windows per bin", fontsize=10, ha="center", va="center")
    grid = fig.add_gridspec(
        2,
        3,
        left=0.085,
        right=0.951,
        top=0.870,
        bottom=0.296,
        wspace=0.315,
        hspace=0.62,
    )
    for row, data in enumerate([relative, gaps]):
        for col in range(3):
            image = joint(fig.add_subplot(grid[row, col]), data, row, col, cmap, norm)
    cax = fig.add_axes([0.59, 0.979, 0.36, 0.011])
    cb = fig.colorbar(image, cax=cax, orientation="horizontal")
    cb.set_ticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(labelsize=9.5, pad=1, length=2)
    cb.outline.set_visible(False)
    for y, title in [
        (0.932, "Mean speed relative to recorded speed at handover"),
        (0.579, "Mean time headway"),
    ]:
        n = len(speed) if y > 0.8 else len(gaps)
        fig.text(
            0.5,
            y,
            f"{title}    ·    {n} paired windows",
            weight="bold",
            fontsize=11,
            ha="center",
        )
    fig.legend(
        handles=[
            Line2D([], [], color=INK, lw=1.8, ls=":", label="Recorded"),
            *[Line2D([], [], label=n, **s) for n, s in zip(NAMES, STYLES, strict=True)],
        ],
        loc="center",
        bbox_to_anchor=(0.5, 0.223),
        ncols=4,
        fontsize=10,
    )
    plots = fig.add_gridspec(
        1, 3, left=0.077, right=0.98, bottom=0.065, top=0.17, wspace=0.48
    )
    behavior([fig.add_subplot(slot) for slot in plots], errors, lateral, social)
    fig.canvas.draw()
    require_panel_alignment(fig, strict=True)
    audit_manuscript_render(fig, OUTPUT.stem)
    path = save_research_figure(fig, OUTPUT)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(draw())
