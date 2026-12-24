"""Plot the frozen POT tail and recording-level Test calibration for each domain."""

import json

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from process_dataset.comparison.plot_cross_topology_evt_calibration import DOMAINS
from process_dataset.shared.recording_split import SEED
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

EVT_ROOT = PROJECT_ROOT / "results/evt"


def test_evidence(dataset, directory):
    if dataset == "highD":
        report = json.loads((directory / "risk_validation/evt_validation.json").read_text())
        fit = report["fit"]
        values = pd.read_csv(directory / "natural_segments.csv", usecols=["recording_id", "event_risk"])
        held_out = values.loc[values.recording_id.isin(report["heldout_recordings"])]
        by_recording = pd.read_csv(directory / "risk_validation/tail_calibration_by_recording.csv")
        by_recording = by_recording.loc[by_recording.method.eq("pot_gpd")].rename(
            columns={"target_probability": "target_rate", "events": "windows"}
        )
        fit["calibration_values"] = values.loc[
            values.recording_id.isin(report["fit_recordings"]), "event_risk"
        ].to_numpy()
        fit["threshold_candidates"] = pd.read_csv(directory / "risk_validation/evaluation_threshold_scan.csv")
        return held_out, fit, fit["tail_fraction"], by_recording

    fit = json.loads((directory / "evt_train_val.json").read_text())
    columns = ["recording_id", "split", "event_risk"]
    paths = (
        [directory / "events.csv"] if dataset == "rounD" else sorted((directory / "execution").glob("*.csv"))
    )
    values = pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)
    by_recording = pd.read_csv(directory / "evt_test_by_recording.csv")
    return (
        values.loc[values.split.eq("test")],
        fit,
        fit["exceedance_rate"],
        by_recording,
    )


def recording_band(test, grid):
    """Pointwise recording bootstrap at fixed training thresholds, including zero counts."""
    groups = [np.sort(group.event_risk.to_numpy()) for _, group in test.groupby("recording_id")]
    n = np.array([len(v) for v in groups])
    hits = np.stack([len(v) - v.searchsorted(grid, side="right") for v in groups])
    rng = np.random.default_rng(SEED)
    draw = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=10000)
    weights, frequency = np.unique(draw, axis=0, return_counts=True)
    rates = (weights @ hits) / (weights @ n)[:, None]
    return np.quantile(np.repeat(rates, frequency, axis=0), [0.025, 0.975], axis=0)


def label_axes(axes, labels):
    for ax, label in zip(axes, labels, strict=True):
        style_axes(ax, grid=False)
        ax.set_title(label, fontsize=9, pad=7)


def render(dataset, calibration, plt):
    directory = EVT_ROOT / dataset
    test, fit, tail_fraction, counts = test_evidence(dataset, directory)
    risk = np.sort(test.event_risk.to_numpy())
    levels = calibration.risk_level.to_numpy()
    exceeds = len(risk) - risk.searchsorted(levels, side="right")
    counts_by_level = counts.groupby("target_rate").exceedances.sum().reindex(calibration.target_rate)
    if (
        not np.isfinite(risk).all()
        or not np.array_equal(exceeds, calibration.exceedances)
        or not np.array_equal(exceeds, counts_by_level)
        or len(risk) != calibration.test_windows.iloc[0]
    ):
        raise ValueError(f"{dataset} Test risk traces disagree with the frozen EVT counts")

    threshold = fit["u"]
    tail = np.unique(risk[risk > threshold])
    grid = np.unique(np.r_[threshold, tail, levels])
    p_fit = tail_fraction * genpareto.sf(grid - threshold, fit["xi"], scale=fit["beta"])
    test_probability = (len(risk) - risk.searchsorted(grid, side="right")) / len(risk)
    grid_data = pd.DataFrame(
        {
            "event_risk": grid,
            "test_survival": test_probability,
            "pot_survival": p_fit,
            "test_windows": len(risk),
        }
    )
    nominal = counts.loc[np.isclose(counts.target_rate, 0.01)].sort_values("recording_id")
    relative = nominal.exceedances.to_numpy() / nominal.windows.to_numpy()
    lower, upper = recording_band(test, grid)
    grid_data["recording_lo95"] = lower
    grid_data["recording_hi95"] = upper
    fig, (left, right) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.77))
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.185, top=0.86, wspace=0.32)
    label_axes([left, right], [f"{dataset} held-out tail", "Variation across recordings"])
    floor = 0.35 / len(risk)
    left.fill_between(
        grid,
        100 * np.maximum(lower, floor),
        upper * 100,
        step="post",
        where=upper > floor,
        color=REAL_COLOR,
        alpha=0.21,
        linewidth=0,
    )
    left.step(
        grid,
        np.where(test_probability > 0, test_probability * 100, np.nan),
        where="post",
        color=REAL_COLOR,
        label="Observed",
        lw=1.3,
    )
    left.plot(
        grid,
        np.where(p_fit > 0, p_fit * 100, np.nan),
        color=GENERATED_COLOR,
        label="Fitted POT",
        linestyle="--",
        lw=1.25,
    )
    left.set(
        yscale="log",
        xlabel="Envelope risk",
        ylabel="Exceedance (%)",
        ylim=(100 * floor, 145 * max(upper.max(), p_fit.max())),
        xlim=(threshold, grid[-1]),
    )
    left.legend(loc="lower left", fontsize=8.2)
    x = np.arange(len(nominal))
    right.bar(x, 100 * relative, width=0.65, color=REAL_COLOR)
    right.axhline(1.0, color=GENERATED_COLOR, ls="--", lw=1.05, label="Target 1%")
    right.set(
        xticks=x,
        xticklabels=nominal.recording_id.map("{:02d}".format),
        xlabel="Held-out recording ID",
        ylabel="Observed exceedance (%)",
        ylim=(0.0, max(1.0, 100 * relative.max()) * 1.31),
    )
    right.tick_params(axis="x", labelsize=8.2)
    right.legend(loc="upper left", fontsize=8.2)
    path, _ = save_audited_panels(fig, [left, right], directory / "heldout_tail_diagnostics.png")
    grid_data.to_csv(directory / "heldout_tail_survival.csv", index=False)
    plt.close(fig)
    return path


def render_fit_diagnostics(directory, plt):
    """The same six diagnostics in all domains, always fitted on Train + Val."""
    dataset = directory.name
    _, fit, tail_rate, _ = test_evidence(dataset, directory)
    values = np.sort(np.asarray(fit["calibration_values"]))
    threshold = fit["u"]
    excess = values[values > threshold] - threshold
    if not np.isclose(len(excess) / len(values), tail_rate):
        raise ValueError(f"Inconsistent tail fraction for {dataset}")
    q = (np.arange(len(excess)) + 0.5) / len(excess)
    distribution = genpareto(fit["xi"], scale=fit["beta"])
    qq = pd.DataFrame({"gpd_excess": distribution.ppf(q), "observed_excess": excess})
    candidates = pd.DataFrame(fit["threshold_candidates"]).sort_values("u")
    candidates["mean_residual_life"] = [np.mean(values[values > u] - u) for u in candidates.u]
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_DOUBLE_WIDTH, 4.74))
    fig.subplots_adjust(left=0.087, right=0.981, bottom=0.105, top=0.915, wspace=0.45, hspace=0.59)
    label_axes(
        axes.flat,
        [
            f"{dataset} risk distribution",
            "Tail survival",
            "Mean excess",
            "Shape stability",
            "Quantile agreement",
            "Return level stability",
        ],
    )
    histogram, survival, residual, shape, quantile, level = axes.flat
    bins = np.unique(np.r_[np.linspace(0, values.max(), 54), threshold])
    counts, _ = np.histogram(values, bins=bins)
    histogram.bar(
        bins[:-1],
        counts,
        align="edge",
        width=0.94 * np.diff(bins),
        log=True,
        color=np.where(bins[:-1] >= threshold, GENERATED_COLOR, REAL_COLOR),
    )
    histogram.set(
        xlabel="Envelope risk", ylabel="Windows", xlim=(0, values.max()), ylim=(0.7, counts.max() * 3)
    )
    histogram.text(
        0.96,
        0.95,
        f"n = {len(values):,}\nTail {100 * tail_rate:.2f}%",
        transform=histogram.transAxes,
        va="top",
        ha="right",
        fontsize=8.2,
    )
    x = np.unique(np.r_[threshold, excess + threshold])
    empirical = (len(values) - values.searchsorted(x, side="right")) / len(values)
    survival.step(x[:-1], 100 * empirical[:-1], where="post", color=REAL_COLOR, label="Empirical", lw=1.1)
    fitted = 100 * tail_rate * distribution.sf(x - threshold)
    within = fitted >= 40 / len(values)
    survival.plot(x[within], fitted[within], color=GENERATED_COLOR, ls="--", label="GPD", lw=1.35)
    survival.set(
        xlabel="Envelope risk",
        ylabel="Exceedance (%)",
        yscale="log",
        ylim=(40 / len(values), 155 * tail_rate),
        xlim=(threshold, x.max()),
    )
    survival.legend(fontsize=8.2, loc="lower left", handlelength=1.6)
    for axis, field, ylabel in [
        (residual, "mean_residual_life", "Mean excess"),
        (shape, "xi", "GPD shape"),
        (level, "z1000", "0.1% risk level"),
    ]:
        axis.plot(candidates.u, candidates[field], color=REAL_COLOR, lw=1.12)
        axis.axvline(threshold, color=GENERATED_COLOR, linestyle="--", linewidth=1.05)
        axis.set(xlabel="Candidate threshold", ylabel=ylabel)
        axis.locator_params(axis="both", nbins=4)
        axis.ticklabel_format(axis="y", useOffset=False)
    shape.margins(y=0.23)
    shape.legend([shape.lines[1]], [f"u = {threshold:.3f}"], loc="best", fontsize=8.2, handlelength=1.3)
    limit = float(qq.max().max()) * 1.035
    quantile.plot([0, limit], [0, limit], color=GENERATED_COLOR, ls="--", lw=1.12)
    quantile.plot(qq.gpd_excess, qq.observed_excess, color=REAL_COLOR, lw=1.18)
    quantile.set(xlabel="GPD excess quantile", ylabel="Observed quantile", xlim=(0, limit), ylim=(0, limit))
    quantile.locator_params(nbins=4)
    path, _ = save_audited_panels(fig, list(axes.flat), directory / "pot_fit_diagnostics.png")
    qq.to_csv(directory / "pot_fit_qq.csv", index=False)
    candidates.to_csv(directory / "pot_threshold_diagnostics.csv", index=False)
    plt.close(fig)
    return path


if __name__ == "__main__":
    aggregate = pd.read_csv(EVT_ROOT / "dataset_comparison/calibration.csv")
    pyplot = manuscript_pyplot()
    for domain in DOMAINS:
        print(render(domain, aggregate.loc[aggregate.dataset.eq(domain)], pyplot))
        print(render_fit_diagnostics(EVT_ROOT / domain, pyplot))
