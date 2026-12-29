"""Render highD tail and joint-prior diagnostics from the archived source tables."""

import json

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator
from scipy.stats import genpareto

from process_dataset.shared.risk_construction import RESULTS, ROOT
from tools import figure_paths
from tools.evt import empirical_survival
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_FIGURE_DPI,
    PAPER_GRID,
    PAPER_INK,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    PAPER_ORANGE_LIGHT,
    PAPER_ORANGE_MID,
    manuscript_pyplot,
    style_axes,
)

OUTPUT = ROOT / "figures/evt/highD"
DASH = (0, (4, 2))
HALO = [patheffects.withStroke(linewidth=2.1, foreground="white")]
THRESHOLD_AXIS = {
    "xlim": (0, 1.01),
    "xticks": [0, 0.25, 0.5, 0.75, 1],
    "xticklabels": ["0", "0.25", "0.5", "0.75", "1"],
}


def prior_canvas():
    """Match the plotting rectangles even with square 3-D panels."""
    plt = manuscript_pyplot()
    height = 4.95
    left, right, bottom, top = 0.10, 0.895, 0.165, 0.91
    col_gap = 0.53
    width = IEEE_DOUBLE_WIDTH * (right - left) / (3 + 2 * col_gap)
    row_gap = height * (top - bottom) / width - 2
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, height))
    grid = fig.add_gridspec(
        2, 3, left=left, right=right, bottom=bottom, top=top, hspace=row_gap, wspace=col_gap
    )
    axes = [fig.add_subplot(grid[i], projection="3d" if i >= 4 else None) for i in range(6)]
    for i, axis in enumerate(axes):
        if axis.name != "3d":
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.annotate(
            f"({chr(97 + i)})",
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(-8, 7),
            textcoords="offset points",
            fontsize=10.5,
            fontweight="bold",
            annotation_clip=False,
        )
    return fig, axes


def save(fig, axes, name):
    try:
        fig.canvas.draw()
        require_panel_alignment(fig, axes=axes, strict=True)
        audit_manuscript_render(fig, name)
        print(figure_paths.save_research_figure(fig, OUTPUT / f"{name}.png"))
    finally:
        manuscript_pyplot().close(fig)


def evt_inputs():
    """Match the two archived 51-recording fits and check the nine held-out recordings."""
    evt = json.loads((RESULTS / "evt_validation.json").read_text())
    fit = evt["fit"]
    # Match run_evt_validation's CSV parser. Rounding at a sampled threshold affects strict ties.
    data = pd.read_csv(RESULTS.parent / "natural_segments.csv", usecols=["recording_id", "event_risk"])
    if not np.isfinite(data.event_risk).all():
        raise ValueError("Non-finite risks require an explicit exclusion rule")
    test = data.recording_id.isin(evt["heldout_recordings"])
    np.testing.assert_array_equal(~test, data.recording_id.isin(evt["fit_recordings"]))
    train = np.sort(data.event_risk[~test].to_numpy())
    held = data.event_risk[test].to_numpy()
    assert len(train) == evt["fit_events"] and len(held) == evt["heldout_events"]
    assert (train > fit["u"]).sum() == fit["tail_events"]
    # The event library uses a different threshold fitted to all 60 recordings.
    scan = pd.read_csv(RESULTS.parent / "pot_threshold_diagnostics.csv", float_precision="round_trip")
    candidates = pd.read_csv(
        RESULTS / "evaluation_threshold_scan.csv", float_precision="round_trip"
    ).sort_values("u")
    np.testing.assert_allclose(scan[candidates.columns], candidates)
    starts = np.searchsorted(train, scan.u, side="right")
    np.testing.assert_array_equal(len(train) - starts, scan.k)
    np.testing.assert_allclose(
        [(train[start:] - u).mean() for start, u in zip(starts, scan.u, strict=True)],
        scan.mean_residual_life,
    )
    selected = scan.loc[scan.u.eq(fit["u"])].iloc[0]
    np.testing.assert_allclose(
        [selected.xi, selected.beta, selected.z1000, selected.exceedance_rate],
        [fit["xi"], fit["beta"], fit["return_levels"]["z1000"], fit["tail_fraction"]],
    )
    qq = pd.read_csv(RESULTS.parent / "pot_fit_qq.csv")
    excess = train[train > fit["u"]] - fit["u"]
    np.testing.assert_allclose(qq.observed_excess, excess)
    dist = genpareto(fit["xi"], scale=fit["beta"])
    np.testing.assert_allclose(qq.gpd_excess, dist.ppf((np.arange(len(excess)) + 0.5) / len(excess)))
    boot = pd.read_csv(RESULTS / "recording_bootstrap.csv")
    np.testing.assert_allclose(np.quantile(boot.u, [0.025, 0.5, 0.975]), evt["parameter_ci95"]["u"])
    band = pd.read_csv(RESULTS / "tail_survival_band.csv")
    np.testing.assert_allclose(
        band.fitted_survival, fit["tail_fraction"] * dist.sf(band.event_risk - fit["u"])
    )
    table = pd.read_csv(RESULTS / "tail_calibration.csv").sort_values("target_probability")
    cal = table[table.method.eq("pot_gpd")]
    np.testing.assert_allclose(
        fit["tail_fraction"] * dist.sf(cal.threshold - fit["u"]), cal.target_probability
    )
    np.testing.assert_array_equal(cal.heldout_exceedances, [(held > v).sum() for v in cal.threshold])
    np.testing.assert_allclose(cal.observed_probability, cal.heldout_exceedances / len(held))
    np.testing.assert_allclose(cal.target_probability, sorted(evt["target_probabilities"]))
    rates = data.event_risk.gt(fit["u"]).groupby(data.recording_id).mean()
    source = pd.read_csv(RESULTS / "fit_recording_tail_fractions.csv")
    np.testing.assert_array_equal(np.sort(source.recording_id), sorted(evt["fit_recordings"]))
    np.testing.assert_allclose(rates.loc[source.recording_id], source.tail_fraction)
    return evt, train, scan, qq, boot, band, rates, cal


def label_at(ax, x, y, s, **kwargs):
    ax.text(x, y, s, transform=ax.transAxes, va="center", **kwargs)


def panel_title(ax, letter, s):
    ax.set_title(f"({letter})  {s}", loc="left", pad=6, weight="bold", fontsize=10.8)
    style_axes(ax, grid=False)


def threshold_profiles(axes, scan, fit):
    u = fit["u"]
    above = scan.u >= u
    cfg = [
        ("mean_residual_life", "Mean excess", (0.07, 0.33), [0.1, 0.2, 0.3]),
        ("xi", "GPD shape", (-0.327, -0.128), [-0.3, -0.25, -0.2, -0.15]),
        ("z1000", "0.1% risk level", (1.082, 1.18), [1.10, 1.13, 1.16]),
    ]
    for letter, ax, (col, name, yl, yt) in zip("abc", axes, cfg, strict=True):
        panel_title(ax, letter, name)
        ax.plot(scan.u, scan[col], color=PAPER_BLUE_DARK, lw=1.45)
        ax.axvline(u, ls=DASH, lw=0.9, color=PAPER_INK)
        ax.plot(
            u,
            scan.loc[scan.u.eq(u), col].item(),
            "o",
            ms=5.0,
            color=PAPER_ORANGE_DARK,
            mec="white",
            mew=0.6,
            zorder=4,
        )
        ax.set(**THRESHOLD_AXIS, ylim=yl, yticks=yt)
    a, b, c = axes
    x = scan.loc[above, "u"]
    a.plot(
        x,
        (fit["beta"] + fit["xi"] * (x - u)) / (1 - fit["xi"]),
        label="GPD fit",
        color=PAPER_ORANGE_DARK,
        ls=DASH,
        lw=1.35,
        path_effects=HALO,
    )
    label_at(a, 0.627, 0.808, f"$u$ = {u:.3f}", fontsize=9.5)
    a.legend(loc="lower left", borderaxespad=0.15, handlelength=1.35)

    label_at(b, 0.627, 0.808, rf"$\xi$ = {fit['xi']:.3f}", fontsize=9.5)
    label_at(c, 0.627, 0.808, f"{fit['return_levels']['z1000']:.3f} at $u$", fontsize=9.5)
    c.ticklabel_format(axis="y", useOffset=False)


def tail_fit(ax, values, fit, band):
    panel_title(ax, "e", "Tail fit")
    u = fit["u"]
    scores = np.unique(np.r_[u, values[values > u]])
    ax.stairs(
        100 * empirical_survival(values, scores[:-1]),
        scores,
        baseline=None,
        color=PAPER_BLUE_DARK,
        lw=1.5,
        label="Observed",
    )
    ax.plot(
        band.event_risk,
        100 * band.fitted_survival,
        color=PAPER_ORANGE_DARK,
        ls=DASH,
        lw=1.4,
        label="POT–GPD",
        path_effects=HALO,
    )
    ax.fill_between(
        band.event_risk,
        100 * band.ci95_lower,
        100 * band.ci95_upper,
        facecolor=PAPER_BLUE_LIGHT,
        lw=0,
        alpha=0.59,
        label="95% CI",
    )
    ax.set(
        yscale="log",
        xlim=(u, 1.40),
        ylim=(0.00024, 6),
        xticks=[0.6, 0.8, 1.0, 1.2, 1.4],
        xlabel="Window risk",
        ylabel="Exceedance (%)",
    )
    ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(
        loc="lower left", handlelength=1.36, handletextpad=0.38, borderaxespad=0.1, labelspacing=0.24
    )


def tail_quantiles(ax, qq):
    """Use equal axis scales in both the complete Q–Q plot and its upper-tail detail."""
    panel_title(ax, "f", "Excess Q–Q plot")
    ax.set_axis_off()
    width = ax.bbox.height / ax.bbox.width
    overview = ax.inset_axes([0, 0, width, 1])
    detail = ax.inset_axes([1 - width, 0, width, 1])
    zone = (0.68, 0.87)
    for plot, limits, ticks in [
        (overview, (0, 0.9), [0, 0.4, 0.8]),
        (detail, zone, [0.7, 0.8]),
    ]:
        style_axes(plot, grid=False)
        plot.set(xlim=limits, ylim=limits)
        labels = [f"{tick:g}" for tick in ticks]
        plot.set_xticks(ticks, labels)
        plot.set_yticks(ticks, labels)
        plot.plot(limits, limits, color=PAPER_ORANGE_DARK, ls=DASH, lw=1.15, label="1:1")
    overview.plot(qq.gpd_excess, qq.observed_excess, color=PAPER_BLUE_DARK, lw=1.45)
    overview.set_ylabel("Observed quantile")
    overview.legend(loc="upper left", borderaxespad=0.03, handlelength=1.05, handletextpad=0.28)
    span = zone[1] - zone[0]
    overview.add_patch(
        Rectangle((zone[0], zone[0]), span, span, facecolor="none", edgecolor=PAPER_MUTED, lw=0.75)
    )
    detail.plot(
        qq.gpd_excess,
        qq.observed_excess,
        color=PAPER_BLUE_DARK,
        lw=0.95,
        marker="o",
        ms=2.75,
    )
    label_at(ax, 1 - width / 2, 1.13, "Upper tail", ha="center", fontsize=9.5)
    label_at(ax, 0.5, -0.34, "GPD quantile", ha="center", fontsize=10.5)
    ax.annotate(
        "",
        xy=(1 - width - 0.015, 0.94),
        xytext=(width, 0.94),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "lw": 0.85, "color": PAPER_MUTED},
    )


def reselection(ax, boot, evt):
    panel_title(ax, "d", "Bootstrap thresholds")
    low, _, high = evt["parameter_ci95"]["u"]
    u = evt["fit"]["u"]
    ax.axvspan(low, high, ymax=0.79, fc=PAPER_ORANGE_LIGHT, alpha=0.49, lw=0)
    counts, _, _ = ax.hist(
        boot.u, bins=np.linspace(0.18, 0.81, 22), color=PAPER_BLUE_DARK, lw=0, rwidth=0.90
    )
    assert counts.sum() == len(boot) == evt["bootstrap_replicates"]
    ax.axvline(u, ymax=0.79, color=PAPER_INK, ls=DASH, lw=1)
    ax.set(
        xlabel="Candidate threshold",
        ylabel="Refits",
        **THRESHOLD_AXIS,
        ylim=(0, 90),
        yticks=[0, 25, 50, 75],
    )
    ax.legend(
        handles=[Patch(fc=PAPER_ORANGE_LIGHT, alpha=0.66, label=f"95% CI  {low:.3f}–{high:.3f}")],
        loc="upper left",
        borderaxespad=0.08,
        handlelength=1,
        handletextpad=0.4,
    )


def by_recording(ax, rates, evt):
    panel_title(ax, "g", "Variation across recordings")
    held = rates.index.isin(evt["heldout_recordings"])
    for take, col, edge, label in [
        (~held, PAPER_BLUE_DARK, PAPER_BLUE_DARK, "Fit"),
        (held, PAPER_ORANGE_MID, PAPER_ORANGE_DARK, "Held out"),
    ]:
        ax.bar(
            rates.index[take],
            100 * rates[take],
            width=0.83,
            fc=col,
            lw=0.35,
            ec=edge,
            label=f"{label} ({take.sum()})",
        )
    pool = 100 * evt["fit"]["tail_fraction"]
    ax.axhline(pool, c=PAPER_INK, lw=0.85, ls=DASH, label=f"Fit rate  {pool:.2f}%")
    ax.set(
        xlabel="Recording ID",
        ylabel="Above $u$ (%)",
        ylim=(0, 10.4),
        yticks=[0, 2, 4, 6, 8],
        xlim=(0, 61),
        xticks=[1, 10, 20, 30, 40, 50, 60],
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        loc="upper center",
        ncol=3,
        handlelength=1.00,
        handletextpad=0.36,
        borderaxespad=0.12,
        columnspacing=0.70,
    )


def heldout_calibration(ax, cal):
    panel_title(ax, "h", "Held-out calibration")
    x = 100 * cal.target_probability.to_numpy()
    y = 100 * cal.observed_probability.to_numpy()
    ax.fill_between(
        x,
        100 * cal.observed_ci95_lower,
        100 * cal.observed_ci95_upper,
        fc=PAPER_BLUE_LIGHT,
        lw=0,
        alpha=0.54,
        label="95% CI",
    )
    ax.plot([0.08, 2.5], [0.08, 2.5], ls=DASH, color=PAPER_ORANGE_DARK, lw=1.25, label="Ideal")
    ax.plot(x, y, color=PAPER_BLUE_DARK, marker="o", ms=5.1, mec="white", mew=0.6, lw=1.5)
    ax.set(
        xlabel="Target exceedance (%)",
        ylabel="Observed (%)",
        xscale="log",
        yscale="log",
        xlim=(0.08, 2.5),
        ylim=(0.01, 3.9),
    )
    ax.set_xticks(x, [f"{t:g}" for t in x])
    ax.set_yticks([0.01, 0.05, 0.2, 1, 3], ["0.01", "0.05", "0.2", "1", "3"])
    ax.minorticks_off()
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, 0.924),
        handlelength=1.16,
        handletextpad=0.35,
        labelspacing=0.21,
        borderaxespad=0.16,
    )
    label_at(ax, 0.55, 0.152, f"MAE  {abs(y - x).mean():.4f} pp", fontsize=9.5)
    for target, offset in ((0.1, (22, -15.5)), (1.0, (-23, -21))):
        where = np.isclose(x, target)
        obs = y[where].item()
        count = cal.loc[where, "heldout_exceedances"].item()
        ax.annotate(
            f"{count} ({obs:.3f}%)",
            xy=(target, obs),
            xytext=offset,
            textcoords="offset points",
            fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": PAPER_MUTED, "lw": 0.7, "shrinkB": 3.5},
        )


def evt_figure(calibration=None):
    """Align four threshold diagnostics with tail fit and held-out calibration."""
    evt, values, scan, qq, boot, band, rates, cal = evt_inputs()
    fit = evt["fit"]
    if calibration is not None:
        np.testing.assert_allclose(
            [calibration.pot_u, calibration.gpd_xi, calibration.gpd_beta],
            [fit["u"], fit["xi"], fit["beta"]],
        )
        assert (calibration.fit_windows, calibration.test_windows) == (
            len(values),
            evt["heldout_events"],
        )
    plt = manuscript_pyplot()
    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 7.27), dpi=PAPER_FIGURE_DPI)
    grid = fig.add_gridspec(
        4, 2, left=0.093, right=0.975, top=0.899, bottom=0.076, wspace=0.326, hspace=0.77
    )
    axes = [fig.add_subplot(grid[i, j]) for j in range(2) for i in range(4)]
    for ax, title in [(axes[0], "Threshold diagnostics"), (axes[4], "Tail fit and validation")]:
        bounds = ax.get_position()
        fig.text(bounds.x0, 0.956, title, color=PAPER_BLUE_DARK, weight="bold", fontsize=12.5)
        fig.add_artist(
            plt.Line2D(
                [bounds.x0, bounds.x1],
                [0.943, 0.943],
                transform=fig.transFigure,
                lw=0.9,
                color=PAPER_GRID,
            )
        )
    for ax, sample in [
        (axes[0], f"{len(evt['fit_recordings'])} highD recordings"),
        (axes[3], f"{len(boot)} refits"),
        (axes[4], f"{fit['tail_events']:,} of {len(values):,} windows"),
        (axes[7], f"{evt['heldout_events']:,} windows"),
    ]:
        ax.set_title(sample, loc="right", fontsize=9.5, pad=6)
    threshold_profiles(axes[:3], scan, fit)
    reselection(axes[3], boot, evt)
    tail_fit(axes[4], values, fit, band)
    tail_quantiles(axes[5], qq)
    by_recording(axes[6], rates, evt)
    heldout_calibration(axes[7], cal)
    save(fig, axes, "evt_reliability")


def density(axis, real, generated, xlabel):
    """Common complete-support bins, without KDE smoothing or tail clipping."""
    combined = np.r_[real, generated]
    if not np.isfinite(combined).all():
        raise ValueError("Non-finite conditions require an explicit exclusion rule")
    bins = np.linspace(combined.min(), combined.max(), 31)
    for values, color, name, linestyle in [
        (real, PAPER_ORANGE_DARK, "highD tail", "-"),
        (generated, PAPER_BLUE_DARK, "Ours", "--"),
    ]:
        counts, _ = np.histogram(values, bins=bins, density=True)
        axis.stairs(counts, bins, fill=True, color=color, alpha=0.26, lw=0)
        axis.stairs(counts, bins, color=color, lw=1.2, ls=linestyle, label=name)
    axis.set(xlabel=xlabel, ylabel="Density", xlim=(bins[0], bins[-1]))
    axis.set_ylim(bottom=0)


def pca_panel(axis, name, metadata):
    table = pd.read_csv(RESULTS / f"{name}_pca.csv")
    scores = [
        table.loc[table.population.eq(pop), ["PC1", "PC2", "PC3"]].to_numpy()
        for pop in ("highD_tail", "joint_prior")
    ]
    if [len(group) for group in scores] != [metadata["real_n"], metadata["generated_n"]]:
        raise ValueError(f"Unexpected PCA support for {name}")
    points = np.concatenate(scores)
    low, high = points.min(axis=0), points.max(axis=0)
    span = high - low
    limits = list(zip(low - 0.07 * span, high + 0.07 * span))
    # Interleave populations in a single depth-sorted artist. This prevents the
    # last-drawn population from systematically covering the first population.
    order = np.argsort(np.concatenate([np.arange(len(s)) / len(s) for s in scores]), kind="stable")
    colors = np.repeat(
        [to_rgba(PAPER_ORANGE_DARK, 0.32), to_rgba(PAPER_BLUE_DARK, 0.32)],
        [len(scores[0]), len(scores[1])],
        axis=0,
    )
    axis.scatter(
        *points[order].T,
        c=colors[order],
        s=4.5,
        linewidths=0,
        depthshade=False,
        rasterized=True,
    )
    ratio = metadata["explained_variance_ratio"]
    axis.set(
        xlim=limits[0],
        ylim=limits[1],
        zlim=limits[2],
        xlabel=f"PC1 ({ratio[0]:.1%})",
        ylabel=f"PC2 ({ratio[1]:.1%})",
        zlabel=f"PC3 ({ratio[2]:.1%})",
    )
    axis.patch.set_visible(False)
    axis.view_init(elev=22, azim=-58)
    axis.set_proj_type("ortho")
    axis.set_box_aspect((1, 1, 0.8), zoom=1.0)
    for coordinate in [axis.xaxis, axis.yaxis, axis.zaxis]:
        coordinate.set_major_locator(MaxNLocator(nbins=3, integer=True))
        coordinate.set_tick_params(labelsize=9.3, pad=1.5)
        coordinate.label.set_fontsize(9.5)
        coordinate.labelpad = 10.75
        coordinate.pane.fill = False
        coordinate.pane.set_edgecolor(PAPER_GRID)
        coordinate._axinfo["grid"].update(color=PAPER_GRID, linewidth=0.35)
        coordinate.line.set_color(PAPER_MUTED)
        coordinate.line.set_linewidth(0.6)
    axis.set_yticks([t for t in axis.get_yticks() if t != 0 and limits[1][0] <= t <= limits[1][1]])


def prior_figure():
    with np.load(ROOT / "natural_dataset/highD/prepared/scenario_conditions/dataset.npz") as data:
        rows = data["is_evt_tail"].astype(bool)
        real_c0, real_mask = data["features"][rows], data["slot_mask"][rows]
    with np.load(ROOT / "results/normalizing_flow/highD/samples/generated_samples.npz") as data:
        generated_c0, generated_mask = data["c0"], data["slot_mask"]
    fit = json.loads(
        (ROOT / "results/normalizing_flow/highD/reports/evaluation_summary.json").read_text()
    )
    fig, axes = prior_canvas()

    axis = axes[0]
    occupancy = np.arange(7)
    real = np.bincount(real_mask.sum(1), minlength=7) / len(real_mask)
    generated = np.bincount(generated_mask.sum(1), minlength=7) / len(generated_mask)
    axis.bar(
        occupancy - 0.18,
        real * 100,
        width=0.36,
        color=PAPER_ORANGE_DARK,
        alpha=0.8,
        label="highD tail",
    )
    axis.bar(
        occupancy + 0.18,
        generated * 100,
        width=0.36,
        color=PAPER_BLUE_DARK,
        alpha=0.75,
        label="Ours",
    )
    axis.set(
        xlabel="Number of NPCs",
        ylabel="Scene fraction (%)",
        xticks=[0, 2, 4, 6],
        ylim=(0, 72),
    )
    axis.grid(False)
    fig.legend(*axis.get_legend_handles_labels(), loc="upper center", ncols=2)
    axes[4].set_title("Initial state", pad=5)
    axes[5].set_title("Motion knots", pad=5)

    # Choose the same-front features by traffic meaning, not by fit error.
    density(
        axes[1],
        real_c0[real_mask[:, 0], 2],
        generated_c0[generated_mask[:, 0], 2],
        "Front gap (m)",
    )
    density(
        axes[2],
        real_c0[real_mask[:, 0], 4],
        generated_c0[generated_mask[:, 0], 4],
        "Relative speed (m/s)",
    )

    axis = axes[3]
    feature_ks = [
        np.array([row["ks"] for row in fit["distribution"][name]["per_feature"]])
        for name in ("c0", "k")
    ]
    upper = 1.07 * max(values.max() for values in feature_ks)
    for values, label, color, line in zip(
        feature_ks,
        ("Initial state", "Motion knots"),
        (PAPER_ORANGE_DARK, PAPER_BLUE_DARK),
        ("-", "--"),
        strict=True,
    ):
        axis.step(
            np.r_[0, np.sort(values), upper],
            np.r_[np.arange(len(values) + 1) / len(values), 1],
            where="post",
            color=color,
            linestyle=line,
            label=label,
        )
    axis.set(
        xlabel="Marginal KS distance",
        ylabel="Feature fraction",
        xlim=(0, upper),
        ylim=(0, 1.05),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    axis.grid(False)
    axis.legend(
        loc="lower right", handlelength=0.9, borderaxespad=0.1, handletextpad=0.2, labelspacing=0.2
    )

    metadata = json.loads((RESULTS / "reference_pca.json").read_text())
    for axis, name in zip(axes[4:], ("initial_conditions", "motion_knots"), strict=True):
        pca_panel(axis, name, metadata[name])
    save(fig, axes, "joint_prior_reliability")


if __name__ == "__main__":
    evt_figure()
    prior_figure()
