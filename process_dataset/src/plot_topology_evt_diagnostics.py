"""Plot the frozen POT tail and recording-level Test calibration for each domain."""

import json

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from process_dataset.src.plot_cross_topology_evt_calibration import DOMAINS
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    REFERENCE_COLOR,
    manuscript_pyplot,
    style_axes,
)

EVT_ROOT = PROJECT_ROOT / "results/evt"


def test_evidence(dataset, directory):
    if dataset == "highD":
        report = json.loads(
            (directory / "risk_validation/evt_validation.json").read_text()
        )
        fit = report["fit"]
        values = pd.read_csv(
            directory / "natural_segments.csv", usecols=["recording_id", "event_risk"]
        )
        held_out = values.loc[values.recording_id.isin(report["heldout_recordings"])]
        by_recording = pd.read_csv(
            directory / "risk_validation/tail_calibration_by_recording.csv"
        )
        by_recording = by_recording.loc[by_recording.method.eq("pot_gpd")].rename(
            columns={"target_probability": "target_rate", "events": "windows"}
        )
        return held_out, fit, fit["tail_fraction"], by_recording

    fit = json.loads((directory / "evt_train_val.json").read_text())
    columns = ["recording_id", "split", "event_risk"]
    paths = (
        [directory / "events.csv"]
        if dataset == "rounD"
        else sorted((directory / "execution").glob("*.csv"))
    )
    values = pd.concat(
        [pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True
    )
    by_recording = pd.read_csv(directory / "evt_test_by_recording.csv")
    return (
        values.loc[values.split.eq("test")],
        fit,
        fit["exceedance_rate"],
        by_recording,
    )


def render(dataset, calibration, plt):
    directory = EVT_ROOT / dataset
    test, fit, tail_fraction, counts = test_evidence(dataset, directory)
    risk = np.sort(test.event_risk.to_numpy())
    levels = calibration.risk_level.to_numpy()
    exceeds = len(risk) - risk.searchsorted(levels, side="right")
    counts_by_level = (
        counts.groupby("target_rate").exceedances.sum().reindex(calibration.target_rate)
    )
    if (
        not np.isfinite(risk).all()
        or not np.array_equal(exceeds, calibration.exceedances)
        or not np.array_equal(exceeds, counts_by_level)
        or len(risk) != calibration.test_windows.iloc[0]
    ):
        raise ValueError(
            f"{dataset} Test risk traces disagree with the frozen EVT counts"
        )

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
    nominal = counts.loc[np.isclose(counts.target_rate, 0.01)].sort_values(
        "recording_id"
    )
    relative = nominal.exceedances.to_numpy() / nominal.windows.to_numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.85))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.18, top=0.86, wspace=0.34)
    for axis in (left, right):
        style_axes(axis, grid=True, axis="y")
    left.step(
        grid,
        np.where(test_probability > 0, test_probability * 100, np.nan),
        where="post",
        color=REAL_COLOR,
        label="Held-out windows",
    )
    left.plot(
        grid,
        np.where(p_fit > 0, p_fit * 100, np.nan),
        color=GENERATED_COLOR,
        linestyle="--",
        label="Train + Val POT",
    )
    left.set(yscale="log", xlabel="Source envelope-risk score", ylabel="Exceedance (%)")
    left.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.026),
        ncols=2,
        fontsize=7.5,
        borderaxespad=0.0,
    )
    x = np.arange(len(nominal))
    right.bar(x, 100 * relative, width=0.72, color=REAL_COLOR)
    right.axhline(
        1.0, color=REFERENCE_COLOR, linestyle="--", linewidth=0.75, label="Nominal 1%"
    )
    right.set(
        xticks=x,
        xticklabels=nominal.recording_id.map("{:02d}".format),
        xlabel="Held-out recording",
        ylabel="Exceedance at fitted 1% level (%)",
    )
    right.tick_params(axis="x", labelsize=7)
    right.legend(loc="lower left", bbox_to_anchor=(0.0, 1.026), borderaxespad=0.0)
    path, qa = save_audited_panels(
        fig, [left, right], directory / "heldout_tail_diagnostics.png"
    )
    grid_data.to_csv(directory / "heldout_tail_survival.csv", index=False)
    (directory / "heldout_tail_figure_qa.json").write_text(
        json.dumps(qa, indent=2) + "\n"
    )
    plt.close(fig)
    return path


def render_fit_diagnostics(directory, plt):
    """Use the saved fitting population and threshold scan without refitting."""
    fit = json.loads((directory / "evt_train_val.json").read_text())
    values = np.asarray(fit["calibration_values"])
    threshold = fit["u"]
    excess = values[values > threshold] - threshold
    q = (np.arange(len(excess)) + 0.5) / len(excess)
    theoretical = genpareto.ppf(q, fit["xi"], scale=fit["beta"])
    qq = pd.DataFrame({"gpd_excess": theoretical, "observed_excess": np.sort(excess)})
    candidates = pd.DataFrame(fit["threshold_candidates"]).sort_values("u")
    candidates["mean_residual_life"] = [
        np.mean(values[values > u] - u) for u in candidates.u
    ]
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.45))
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.11, top=0.86, wspace=0.38, hspace=0.45
    )
    ax = axes[0, 0]
    limit = float(qq.max().max()) * 1.03
    ax.plot(
        [0.0, limit],
        [0.0, limit],
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=0.85,
        label="Quantile agreement",
    )
    ax.plot(qq.gpd_excess, qq.observed_excess, color=REAL_COLOR, linewidth=1.2)
    ax.set(
        xlabel="Fitted GPD excess quantile",
        ylabel="Empirical excess quantile",
        xlim=(0.0, limit),
        ylim=(0.0, limit),
    )
    for ax, metric, label in zip(
        axes.flat[1:],
        ("mean_residual_life", "xi", "z1000"),
        ("Mean excess", "GPD shape", "1,000-window return level"),
        strict=True,
    ):
        ax.plot(candidates.u, candidates[metric], color=REAL_COLOR, linewidth=1.2)
        ax.axvline(
            threshold,
            color=GENERATED_COLOR,
            linestyle="--",
            linewidth=0.95,
            label="Selected threshold",
        )
        ax.set(xlabel="Candidate risk threshold", ylabel=label)
    for ax in axes.flat:
        style_axes(ax)
    fig.legend(
        handles=[
            axes[0, 0].get_legend_handles_labels()[0][0],
            axes[0, 1].get_legend_handles_labels()[0][0],
        ],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
        ncols=2,
    )
    path, qa = save_audited_panels(
        fig, list(axes.flat), directory / "pot_fit_diagnostics.png"
    )
    qq.to_csv(directory / "pot_fit_qq.csv", index=False)
    candidates.to_csv(directory / "pot_threshold_diagnostics.csv", index=False)
    (directory / "pot_fit_figure_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    plt.close(fig)
    return path


if __name__ == "__main__":
    aggregate = pd.read_csv(EVT_ROOT / "dataset_comparison/calibration.csv")
    pyplot = manuscript_pyplot()
    for domain in DOMAINS:
        print(render(domain, aggregate.loc[aggregate.dataset.eq(domain)], pyplot))
        if domain != "highD":
            print(render_fit_diagnostics(EVT_ROOT / domain, pyplot))
