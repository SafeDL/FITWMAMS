"""Tail-reference and joint-prior figures from frozen evidence only.

Adapt the supplied reference's diagnostic sequence and blue–orange visual grammar;
use strict Times New Roman, shared reference PCA axes and external captions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.mathtext import MathTextParser
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullLocator
from scipy.stats import genpareto, ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ads.common.instances import file_hash
from process_dataset.src.risk_construction import RESULTS, write_json
from process_dataset.src.risk_figure_data import prior_evidence, reference_pca, text_qa
from tools.figure_paths import save_research_figure
from tools.figure_qa import require_panel_alignment
from tools.plot_style import PAPER_FIGURE_DPI

OUTPUT = ROOT / "figures/evt/highD/risk_validation"
REAL, MODEL, GREY = "#4C78A8", "#F58518", "#333333"
FONT_FAMILY = "Times New Roman"
FONT_RECORD = {}


def style():
    """Register genuine Times faces; fail instead of silently substituting."""
    font_dir = Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman"
    for path in font_dir.glob("*.TTF"):
        font_manager.fontManager.addfont(str(path))
    for name, weight, slant in [
        ("regular", "normal", "normal"),
        ("bold", "bold", "normal"),
        ("italic", "normal", "italic"),
    ]:
        prop = font_manager.FontProperties(
            family=FONT_FAMILY, weight=weight, style=slant
        )
        path = Path(font_manager.findfont(prop, fallback_to_default=False))
        if font_manager.FontProperties(fname=path).get_name() != FONT_FAMILY:
            raise RuntimeError("Install Times New Roman before rendering these figures")
        FONT_RECORD[name] = {"family": FONT_FAMILY, "sha256": file_hash(path)}
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.serif": [FONT_FAMILY],
            "font.size": 8.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT_FAMILY,
            "mathtext.it": f"{FONT_FAMILY}:italic",
            "mathtext.bf": f"{FONT_FAMILY}:bold",
            "mathtext.sf": FONT_FAMILY,
            "mathtext.tt": FONT_FAMILY,
            "mathtext.cal": FONT_FAMILY,
            "axes.unicode_minus": False,
            "axes.labelsize": 8.5,
            "axes.labelpad": 2.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.borderaxespad": 0.35,
            "legend.labelspacing": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": GREY,
            "lines.linewidth": 1.45,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": None,
            "savefig.pad_inches": 0,
        }
    )


def canvas(*, prior=False):
    """Two rows of three cells; square prior cells align 2-D and 3-D axes."""
    if prior:
        width, height = 7.2, 4.3
        left, right, bottom, top = 0.085, 0.91, 0.135, 0.945
        column_gap = 0.45
        column_width = width * (right - left) / (3 + 2 * column_gap)
        # Axes3D uses a square rectangle. Derive the row gap so all six
        # rendered plot rectangles have the same physical width and height.
        row_gap = height * (top - bottom) / column_width - 2
        fig = plt.figure(figsize=(width, height), dpi=PAPER_FIGURE_DPI)
        grid = fig.add_gridspec(
            2,
            3,
            left=left,
            right=right,
            bottom=bottom,
            top=top,
            hspace=row_gap,
            wspace=column_gap,
        )
        axes = [
            fig.add_subplot(
                grid[row, col], projection="3d" if row == 1 and col > 0 else None
            )
            for row in range(2)
            for col in range(3)
        ]
    else:
        fig = plt.figure(figsize=(7.2, 3.95), dpi=PAPER_FIGURE_DPI)
        grid = fig.add_gridspec(
            2,
            6,
            left=0.085,
            right=0.985,
            bottom=0.12,
            top=0.94,
            hspace=0.42,
            wspace=0.8,
        )
        axes = [
            fig.add_subplot(grid[row, col : col + 2])
            for row in range(2)
            for col in (0, 2, 4)
        ]
    for axis in axes:
        axis.tick_params(direction="out", length=3, width=0.75, pad=2)
        if axis.name != "3d":
            axis.set_axisbelow(True)
            axis.grid(color="#E6E6E6", lw=0.4, alpha=0.6)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
    return fig, axes


def label(axis, letter):
    axis.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-34, 5),
        textcoords="offset points",
        fontsize=10,
        fontweight="bold",
        annotation_clip=False,
    )


def finish(fig, axes, name, contract):
    panel_ids = list("abcdefghijklmnopqrstuvwxyz"[: len(axes)])
    for axis, letter in zip(axes, panel_ids):
        label(axis, letter)
    alignment = require_panel_alignment(
        fig,
        axes=axes,
        panel_ids=panel_ids,
        require_panel_labels=True,
        strict=True,
    )
    qa = text_qa(fig)
    families = {
        font_manager.FontProperties(
            fname=font_manager.findfont(
                item.get_fontproperties(), fallback_to_default=False
            )
        ).get_name()
        for item in fig.findobj(Text)
        if item.get_visible() and item.get_text().strip()
    }
    if families != {FONT_FAMILY}:
        raise ValueError(f"Unexpected font families: {families}")
    parser = MathTextParser("path")
    math_glyphs = [
        glyph
        for item in fig.findobj(Text)
        if item.get_visible() and "$" in item.get_text()
        for glyph in parser.parse(
            item.get_text(), dpi=fig.dpi, prop=item.get_fontproperties()
        ).glyphs
    ]
    math_families = {glyph[0].family_name for glyph in math_glyphs}
    math_minimum_pt = min((glyph[1] for glyph in math_glyphs), default=None)
    if math_families - {FONT_FAMILY}:
        raise ValueError(f"Unexpected mathematical glyph families: {math_families}")
    if math_minimum_pt is not None and math_minimum_pt < 5:
        raise ValueError(f"Mathematical glyphs are too small: {math_minimum_pt} pt")
    qa.update(
        {
            "resolved_text_font_families": sorted(families),
            "rendered_math_glyph_font_families": sorted(math_families),
            "minimum_math_glyph_size_pt": math_minimum_pt,
            "axes_titles": [axis.get_title() for axis in fig.axes if axis.get_title()],
            "figure_title": bool(fig._suptitle and fig._suptitle.get_text()),
            "explanatory_figure_text": [
                item.get_text() for item in fig.texts if item.get_text().strip()
            ],
        }
    )
    if qa["axes_titles"] or qa["figure_title"] or qa["explanatory_figure_text"]:
        raise ValueError("Keep titles and explanatory prose in the external caption")
    if qa["text_overlap_candidates"]:
        raise ValueError(qa["text_overlap_candidates"])
    path = save_research_figure(fig, OUTPUT / f"{name}.png")
    plt.close(fig)
    contract.update(
        image=str(path.relative_to(ROOT)),
        sha256=file_hash(path),
        quality={"alignment": alignment, "text": qa},
        size_inches=list(fig.get_size_inches()),
        dpi=PAPER_FIGURE_DPI,
    )
    return contract


def evt_figure(evt, raw, boot, scan):
    fit = evt["fit"]
    u, xi, beta = (fit[key] for key in ("u", "xi", "beta"))
    values = raw.loc[
        raw.recording_id.isin(evt["fit_recordings"]), "event_risk"
    ].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite risks require an explicit exclusion rule")
    tail = np.sort(values[values > u])
    fig, axes = canvas()

    axis = axes[0]
    bins = np.linspace(values.min(), values.max(), 61)
    counts, _ = np.histogram(values, bins=bins)
    occupied = counts > 0
    floor = 0.5
    axis.bar(
        bins[:-1][occupied], counts[occupied] - floor, bottom=floor,
        width=np.diff(bins)[occupied], align="edge", color=REAL,
        alpha=0.82, edgecolor="white", linewidth=0.25,
    )
    grid = np.linspace(u, values.max(), 400)
    axis.axvline(u, color=GREY, ls="--", lw=0.9)
    axis.set(
        yscale="log",
        xlabel="Event risk R",
        ylabel="Event count",
        ylim=(floor, len(values) * 1.3),
    )
    axis.yaxis.set_minor_locator(NullLocator())
    axis.grid(False)
    axis.annotate("Selected u", (u, .96), xycoords=axis.get_xaxis_transform(),
                  xytext=(-4, 0), textcoords="offset points", ha="right", va="top", fontsize=7.5)

    scan = scan.sort_values("u")
    thresholds = scan.u.to_numpy()
    mean_excess = np.array(
        [np.mean(values[values > threshold] - threshold) for threshold in thresholds]
    )
    axis = axes[1]
    axis.plot(thresholds, mean_excess, color=REAL)
    axis.axvline(u, color=GREY, ls="--", lw=0.9)
    tail_thresholds = thresholds[thresholds >= u]
    axis.plot(
        tail_thresholds,
        (beta + xi * (tail_thresholds - u)) / (1 - xi),
        color=MODEL,
        ls="--",
        label="GPD",
    )
    axis.set(xlabel="Threshold u", ylabel="Mean excess risk")
    axis.legend(loc="lower left", handlelength=1.2)

    axis = axes[2]
    axis.plot(thresholds, scan.xi, color=REAL)
    axis.axvline(u, color=GREY, ls="--", lw=0.9)
    axis.axhline(xi, color=MODEL, ls=":", lw=0.9)
    axis.plot(u, xi, "o", color=MODEL, ms=4.6)
    axis.set(xlabel="Threshold u", ylabel="GPD shape ξ")

    axis = axes[3]
    empirical = (len(tail) - np.arange(len(tail))) / len(values)
    axis.semilogy(tail, empirical, ".", ms=2.9, color=REAL, alpha=0.6, label="Observed")
    survival = fit["tail_fraction"] * genpareto.sf(grid - u, xi, scale=beta)
    # Match the frozen estimator: each threshold-reselected draw uses empirical
    # survival below its own threshold and its GPD branch above that threshold.
    survival_draws = []
    record_values = [
        np.sort(raw.loc[raw.recording_id.eq(recording), "event_risk"].to_numpy())
        for recording in evt["fit_recordings"]
    ]
    for draw in boot.itertuples():
        indices = json.loads(draw.sampled_recording_indices)
        weights = np.bincount(indices, minlength=len(record_values))
        size = sum(
            weight * len(record) for weight, record in zip(weights, record_values)
        )
        empirical_draw = (
            sum(
                weight * (len(record) - np.searchsorted(record, grid, side="right"))
                for weight, record in zip(weights, record_values)
            )
            / size
        )
        modeled = draw.tail_fraction * genpareto.sf(
            np.maximum(grid - draw.u, 0), draw.xi, scale=draw.beta
        )
        survival_draws.append(np.where(grid > draw.u, modeled, empirical_draw))
    low, high = np.percentile(survival_draws, [2.5, 97.5], axis=0)
    pd.DataFrame(
        {
            "event_risk": grid,
            "fitted_survival": survival,
            "ci95_lower": low,
            "ci95_upper": high,
        }
    ).to_csv(RESULTS / "tail_survival_band.csv", index=False)
    axis.fill_between(
        grid, low, high, color=MODEL, alpha=0.18, linewidth=0, label="95% CI"
    )
    axis.plot(grid, survival, color=MODEL, label="POT–GPD")
    survival_floor = 0.5 * min(
        float(survival[survival > 0].min()), float(empirical.min())
    )
    axis.set(
        xlabel="Event risk R",
        ylabel="Exceedance probability",
        ylim=(survival_floor, fit["tail_fraction"] * 1.6),
    )
    axis.grid(False)
    axis.legend(loc="lower left", handlelength=1.2, fontsize=7)
    axis.yaxis.set_minor_locator(NullLocator())

    axis = axes[4]
    by_recording = (
        raw.loc[raw.recording_id.isin(evt["fit_recordings"])]
        .assign(exceeds_threshold=lambda rows: rows.event_risk > u)
        .groupby("recording_id", sort=True)
        .agg(
            event_count=("event_risk", "size"), tail_count=("exceeds_threshold", "sum")
        )
        .reset_index()
    )
    by_recording["tail_fraction"] = by_recording.tail_count / by_recording.event_count
    by_recording.to_csv(RESULTS / "fit_recording_tail_fractions.csv", index=False)
    axis.bar(
        by_recording.recording_id,
        by_recording.tail_fraction * 100,
        width=0.75,
        color=REAL,
    )
    axis.axhline(
        fit["tail_fraction"] * 100,
        color=MODEL,
        ls="--",
        lw=1,
        label="Pooled rate",
    )
    axis.set(
        xlabel="Recording ID",
        ylabel="Tail events (%)",
        xlim=(0, 61),
        ylim=(0, by_recording.tail_fraction.max() * 100 * 1.12),
        xticks=[0, 20, 40, 60],
    )
    axis.legend(loc="upper right", handlelength=1.3)

    axis = axes[5]
    low_u, _, high_u = evt["parameter_ci95"]["u"]
    axis.axvspan(
        low_u, high_u, color=MODEL, alpha=0.12, linewidth=0, zorder=0, label="95% CI"
    )
    axis.hist(
        boot.u,
        bins=np.linspace(boot.u.min() - 0.01, boot.u.max() + 0.01, 23),
        color=REAL,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.35,
    )
    axis.axvline(u, color=GREY, ls="--", lw=0.9, label="Fit u")
    axis.set(xlabel="Reselected threshold u", ylabel="Bootstrap count")
    axis.grid(False)
    axis.legend(loc="upper left", handlelength=1.3)

    return finish(
        fig,
        axes,
        "evt_reliability",
        {
            "question": "Do the selected event tail and its fitted probability reference support tail-based condition construction?",
            "archetype": "Compact six-panel diagnostic grid",
            "panels": [
                "Risk population and selected threshold, without repeated GPD overlay",
                "Mean excess at every scanned threshold",
                "Shape profile at every scanned threshold",
                "Tail survival with recording-bootstrap band",
                "Tail-event fraction in each of the 51 fit recordings",
                "Full threshold-reselection uncertainty",
            ],
            "panel_roles": [
                "Locate the selected tail within the event population",
                "Check the mean-excess behavior used for tail modeling",
                "Show parameter sensitivity to the candidate threshold",
                "Check the fitted tail probabilities against observations",
                "Describe source-recording heterogeneity at the fixed threshold",
                "Quantify uncertainty in threshold reselection",
            ],
            "boundary": "This figure shows in-sample tail adequacy and threshold uncertainty. Independent calibration remains in the numerical report; threshold uncertainty is wide, with no stable-threshold or superiority claim.",
            "removed_panels": "Previous g (held-out calibration) and h (return levels) omitted from the main image at user request. All numerical results and protocols retained.",
            "redundancy_revision": "Survival is the sole distribution-fit panel. QQ was replaced by source-recording heterogeneity; the full-population histogram no longer repeats the GPD fit.",
            "fit_events": len(values),
            "tail_events": len(tail),
            "threshold_candidates": len(scan),
            "recording_heterogeneity": {
                "recordings_displayed": len(by_recording),
                "events_displayed": int(by_recording.event_count.sum()),
                "tail_events_displayed": int(by_recording.tail_count.sum()),
                "threshold": u,
                "pooled_tail_fraction": fit["tail_fraction"],
                "source_data": "fit_recording_tail_fractions.csv",
                "scope": "Descriptive fractions at one fixed threshold in the fit population; not held-out probability calibration or confidence intervals.",
            },
            "bootstrap_replicates_displayed": len(boot),
            "intervals": "Pointwise percentile 95%; whole recording resampling. Survival below a bootstrap draw's reselected threshold uses its empirical branch. Held-out calibration is reported separately in evt_validation.json and tail_calibration.csv.",
            "survival_display": {
                "log_axis_lower_limit": survival_floor,
                "all_empirical_and_fitted_points_in_view": True,
                "ci_lower_min": float(low.min()),
                "zero_bound_handling": "The bounded-tail bootstrap band reaches zero near the upper endpoint. Zero cannot appear on a log axis; complete interval values retained in tail_survival_band.csv.",
            },
        },
    )


def density(axis, real, generated, xlabel):
    """Common complete-support bins, without KDE smoothing or tail clipping."""
    combined = np.r_[real, generated]
    if not np.isfinite(combined).all():
        raise ValueError("Non-finite conditions require an explicit exclusion rule")
    bins = np.linspace(combined.min(), combined.max(), 31)
    for values, color, name, linestyle in [
        (real, REAL, "highD tail", "-"),
        (generated, MODEL, "Joint prior", "--"),
    ]:
        counts, _ = np.histogram(values, bins=bins, density=True)
        axis.stairs(counts, bins, fill=True, color=color, alpha=0.26, lw=0)
        axis.stairs(counts, bins, color=color, lw=1.2, ls=linestyle, label=name)
    axis.set(xlabel=xlabel, ylabel="Density", xlim=(bins[0], bins[-1]))
    axis.set_ylim(bottom=0)
    return {
        "ks": float(ks_2samp(real, generated).statistic),
        "real_n": len(real),
        "generated_n": len(generated),
        "bins": bins.tolist(),
        "complete_support": True,
    }


def pca_panel(axis, scores, metadata):
    """All points in one reference-defined 3-D space; no crop or downsampling."""
    points = np.concatenate(scores)
    low, high = points.min(axis=0), points.max(axis=0)
    span = high - low
    limits = list(zip(low - 0.07 * span, high + 0.07 * span))
    # Interleave populations in a single depth-sorted artist. This prevents the
    # last-drawn population from systematically covering the first population.
    order = np.argsort(
        np.concatenate([np.arange(len(s)) / len(s) for s in scores]), kind="stable"
    )
    colors = np.repeat(
        [matplotlib.colors.to_rgba(REAL, 0.32), matplotlib.colors.to_rgba(MODEL, 0.32)],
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
    axis.view_init(elev=22, azim=-58)
    axis.set_proj_type("ortho")
    axis.set_box_aspect((1, 1, 0.8), zoom=1.0)
    for coordinate in [axis.xaxis, axis.yaxis, axis.zaxis]:
        coordinate.set_major_locator(MaxNLocator(nbins=3, integer=True))
        coordinate.set_tick_params(labelsize=7.5, pad=0)
        coordinate.label.set_fontsize(8)
        coordinate.labelpad = 5.5
        coordinate.pane.fill = False
        coordinate.pane.set_edgecolor("#D8D8D8")
        coordinate._axinfo["grid"].update(color="#E1E1E1", linewidth=0.35)
        coordinate.line.set_color("#777777")
        coordinate.line.set_linewidth(0.6)
    metadata["view"] = {"elevation": 22, "azimuth": -58, "projection": "orthographic"}
    metadata["display_limits"] = limits
    metadata["all_projected_points_in_view"] = bool(
        np.all(points >= np.array(limits)[:, 0])
        and np.all(points <= np.array(limits)[:, 1])
    )
    metadata["rendering"] = (
        "All rows, equal alpha and size, interleaved populations in one depth-sorted scatter; no point selection or data-dependent camera search"
    )


def prior_figure():
    with np.load(
        ROOT / "natural_dataset/highD/prepared/scenario_conditions/dataset.npz"
    ) as data:
        rows = data["is_evt_tail"].astype(bool)
        real_c0, real_mask, real_k, real_kvalid, real_c0valid = [
            data[key][rows]
            for key in [
                "features",
                "slot_mask",
                "trajectory_constraint",
                "trajectory_constraint_valid",
                "feature_valid",
            ]
        ]
    with np.load(ROOT / "results/normalizing_flow/highD/samples/generated_samples.npz") as data:
        generated_c0, generated_mask, generated_k, generated_kvalid = [
            data[key]
            for key in [
                "c0",
                "slot_mask",
                "trajectory_constraint",
                "trajectory_constraint_valid",
            ]
        ]
    fit = json.loads(
        (ROOT / "results/normalizing_flow/highD/reports/evaluation_summary.json").read_text()
    )
    fig, axes = canvas(prior=True)

    axis = axes[0]
    occupancy = np.arange(7)
    real = np.bincount(real_mask.sum(1), minlength=7) / len(real_mask)
    generated = np.bincount(generated_mask.sum(1), minlength=7) / len(generated_mask)
    axis.bar(
        occupancy - 0.18,
        real * 100,
        width=0.36,
        color=REAL,
        alpha=0.8,
        label="highD tail",
    )
    axis.bar(
        occupancy + 0.18,
        generated * 100,
        width=0.36,
        color=MODEL,
        alpha=0.75,
        label="Joint prior",
    )
    axis.set(
        xlabel="Number of NPCs",
        ylabel="Scene fraction (%)",
        xticks=[0, 2, 4, 6],
        ylim=(0, 64),
    )
    axis.grid(False)
    axis.legend(loc="upper right", handlelength=1)

    # Choose the same-front features by traffic meaning, not by fit error.
    gap = density(
        axes[1],
        real_c0[real_mask[:, 0], 2],
        generated_c0[generated_mask[:, 0], 2],
        "Initial front gap (m)",
    )
    relative_speed = density(
        axes[2],
        real_c0[real_mask[:, 0], 4],
        generated_c0[generated_mask[:, 0], 4],
        "Initial relative speed (m/s)",
    )

    axis = axes[3]
    feature_ks = [
        np.array([row["ks"] for row in fit["distribution"][name]["per_feature"]])
        for name in ("c0", "k")
    ]
    upper = 1.07 * max(values.max() for values in feature_ks)
    for values, label, color, line in zip(
        feature_ks, ("Initial state", "Motion knots"), (REAL, MODEL), ("-", "--"), strict=True
    ):
        axis.step(np.r_[0, np.sort(values), upper], np.r_[np.arange(len(values) + 1) / len(values), 1],
                  where="post", color=color, linestyle=line, label=label)
    axis.set(
        xlabel="Marginal KS distance",
        ylabel="Fraction of dimensions",
        xlim=(0, upper), ylim=(0, 1.05), yticks=[0, .25, .5, .75, 1],
    )
    axis.grid(False)
    axis.legend(loc="lower right", handlelength=1.3)

    generated_c0valid = np.column_stack(
        [
            np.ones((len(generated_c0), 2), dtype=bool),
            np.repeat(generated_mask, 4, axis=1),
        ]
    )
    pca = {}
    for axis, name, real, generated, valid, generated_valid in [
        (
            axes[4],
            "initial_conditions",
            real_c0,
            generated_c0,
            real_c0valid,
            generated_c0valid,
        ),
        (
            axes[5],
            "motion_knots",
            real_k.reshape(len(real_k), -1),
            generated_k.reshape(len(generated_k), -1),
            real_kvalid.reshape(len(real_k), -1),
            generated_kvalid.reshape(len(generated_k), -1),
        ),
    ]:
        scores, metadata = reference_pca(
            real, generated, valid, generated_valid, name=name
        )
        pca_panel(axis, scores, metadata)
        pca[name] = metadata
    write_json(RESULTS / "reference_pca.json", pca)

    return finish(
        fig,
        axes,
        "joint_prior_reliability",
        {
            "question": "How closely do the sampled initial states and sparse knots represent the observed tail-condition population?",
            "archetype": "Two-row three-column diagnostic grid, with KS and two reference-fitted 3-D PCA projections on the lower row",
            "panels": [
                "NPC occupancy",
                "Predefined front gap",
                "Predefined front relative speed",
                "All 26 initial and 36 knot KS distances",
                "All initial states in reference-fitted 3-D PCA",
                "All sparse knots in reference-fitted 3-D PCA",
            ],
            "fit_scope": "All-tail training-target fit, not recording generalization or full dependence preservation.",
            "same_front_gap": gap,
            "same_front_relative_speed": relative_speed,
            "feature_ks_counts": [len(v) for v in feature_ks],
            "feature_ks_summary": "Empirical cumulative fraction across all dimensions in each block.",
            "pca": pca,
            "removed_panels": "Previous e/f (one-slot knot quantiles and acceptance bars) replaced; previous g/h representative layouts omitted. All pre-existing validity statistics and sample evidence retained.",
            "diffusion_plan_scope": "The plotted objects are Flow C0 and sparse K conditions, not generated continuous diffusion plans.",
        },
    )


def main():
    style()
    evt = json.loads((RESULTS / "evt_validation.json").read_text())
    if evt["bootstrap_status"] != "complete":
        raise ValueError("Reuse completed EVT diagnostics before plotting")
    evidence = prior_evidence()
    contract = {
        "purpose": "Establish tail-reference adequacy and sampleable multi-vehicle conditions using frozen results.",
        "reference_adaptation": "Style and diagnostic organization only; no old event types, outputs or conclusions transferred.",
        "pdf_generated": False,
        "new_training_or_world_executions": 0,
        "export_contract": f"{PAPER_FIGURE_DPI} dpi PNG only; genuine Times New Roman, no titles or explanatory paragraphs.",
        "plotting_source": str(Path(__file__).resolve().relative_to(ROOT)),
        "support_source": "process_dataset/src/risk_figure_data.py",
        "style": {
            "titles": False,
            "explanatory_paragraphs": False,
            "font": FONT_FAMILY,
            "verified_font_faces": FONT_RECORD,
            "colors": {"observed": REAL, "model": MODEL, "reference": GREY},
            "panel_labels": "Bold lowercase, a–f",
            "statistics_detail": "External caption and source JSON",
            "layout": "Compact two-row three-column grid; square prior cells align 2-D and 3-D axes",
            "line_width_pt": 1.45,
            "pca_marker_area_pt2": 4.5,
            "pca_box_zoom": 1.0,
        },
        "figures": [],
        "visual_review": "pending",
    }
    contract["figures"].append(
        evt_figure(
            evt,
            pd.read_csv(
                ROOT / "results/evt/highD/natural_segments.csv",
                usecols=["recording_id", "event_risk"],
            ),
            pd.read_csv(RESULTS / "recording_bootstrap.csv"),
            pd.read_csv(RESULTS / "evaluation_threshold_scan.csv"),
        )
    )
    contract["figures"].append(prior_figure())
    sources = [
        RESULTS / name
        for name in [
            "evt_validation.json",
            "evaluation_threshold_scan.csv",
            "recording_bootstrap.csv",
            "tail_calibration.csv",
        ]
    ]
    sources.extend(
        ROOT / name
        for name in [
            "results/evt/highD/natural_segments.csv",
            "results/normalizing_flow/highD/samples/generated_samples.npz",
            "results/normalizing_flow/highD/reports/evaluation_summary.json",
            "natural_dataset/highD/prepared/scenario_conditions/dataset.npz",
        ]
    )
    contract["source_files"] = [str(path.relative_to(ROOT)) for path in sources]
    write_json(RESULTS / "reliability_figure_contract.json", contract)
    pd.DataFrame(
        [
            {
                "component": "EVT calibration",
                "measure": "heldout mean absolute probability error (percentage points)",
                "value": evt["mean_absolute_calibration_error"]["pot_gpd"] * 100,
            },
            {
                "component": "EVT threshold",
                "measure": "recording bootstrap 95% interval",
                "value": str(evt["parameter_ci95"]["u"][::2]),
            },
            {
                "component": "Initial states",
                "measure": "all-tail mean marginal KS",
                "value": evidence["fit"]["c0_mean_ks"],
            },
            {
                "component": "Sparse knots",
                "measure": "all-tail mean marginal KS",
                "value": evidence["fit"]["knot_mean_ks"],
            },
        ]
    ).to_csv(RESULTS / "reliability_summary.csv", index=False)
    print(
        json.dumps(
            {
                "figures": [item["image"] for item in contract["figures"]],
                "font": FONT_FAMILY,
                "new_world_executions": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
