"""Visualize fitted tails and held-out calibration without refitting a model."""

import json

import numpy as np
import pandas as pd

from process_dataset.comparison.refit_evt import DEST, DOMAINS, ROOT, windows
from process_dataset.highD.plot_natural_tail import export, risk_figure
from process_dataset.highD.plot_risk_construction import evt_figure
from process_dataset.rounD.risk_comparison import METHODS, OUTPUT, SOURCE
from tools.evt import GPDTailModel, empirical_survival
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_LIGHT,
    PAPER_INK,
    manuscript_pyplot,
    style_axes,
)
from tools.plot_style import (
    PAPER_BLUE_DARK as BLUE,
)
from tools.plot_style import (
    PAPER_ORANGE_DARK as ORANGE,
)

LABELS = ("Random", "TTC", "Distance", "Peak", "Peak +\nexposure")


def save(fig, axes, path):
    output, _ = save_audited_panels(fig, list(axes.flat), path)
    manuscript_pyplot().close(fig)
    print(output)


def plot_exceedance_rates(axis, target, observed):
    positions = np.arange(len(target))
    axis.bar(positions - 0.18, target, width=0.34, color=ORANGE, label="Nominal")
    axis.bar(positions + 0.18, observed, width=0.34, color=BLUE, label="Observed")
    axis.set_xticks(positions, [f"{rate:g}" for rate in target])


def held_and_nested():
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.22))
    fig.subplots_adjust(left=0.091, right=0.985, bottom=0.06, top=0.93, wspace=0.32, hspace=0.43)
    held = pd.read_csv(DEST / "refit.csv").set_index(["method", "dataset"]).mae_pp
    selection = pd.read_csv(DEST / "selection.csv").set_index("dataset", verify_integrity=True)
    for domain in DOMAINS:
        rule = selection.loc[domain]
        held.at[("selected", domain)] = held.at[(rule.method, domain)]
        np.testing.assert_allclose(held.at[("selected", domain)], rule.test_mae_pp)
    cv = pd.read_csv(DEST / "nested.csv").set_index(["method", "dataset"]).mean_fold_mae_pp
    for axis, data, domains, methods, title in [
        (
            axes[0, 0],
            held,
            DOMAINS,
            [
                ("frozen", "Frozen", BLUE),
                ("empirical", "Empirical", PAPER_BLUE_LIGHT),
                ("selected", "Selected", ORANGE),
            ],
            "Held recordings",
        ),
        (
            axes[0, 1],
            held,
            ("exiD", "inD"),
            [
                ("pooled_refit", "Pooled POT", BLUE),
                ("local_empirical", "Site ECDF", PAPER_BLUE_LIGHT),
                ("refit", "Site POT", ORANGE),
            ],
            "Site effects, held recordings",
        ),
        (
            axes[1, 0],
            cv,
            DOMAINS,
            [
                ("stability", "Stability", BLUE),
                ("empirical", "Empirical", PAPER_BLUE_LIGHT),
                ("selected", "Selected", ORANGE),
            ],
            "Nested validation (5 folds)",
        ),
        (
            axes[1, 1],
            cv,
            ("exiD", "inD"),
            [
                ("pooled", "Pooled POT", BLUE),
                ("local_empirical", "Site ECDF", PAPER_BLUE_LIGHT),
                ("local", "Site POT", ORANGE),
            ],
            "Site effects, nested validation",
        ),
    ]:
        x = np.arange(len(domains))
        for j, (key, label, color) in enumerate(methods):
            values = [data.at[(key, d)] for d in domains]
            bars = axis.bar(x + (j - 1) * 0.26, values, width=0.245, color=color, label=label)
            if len(domains) == 2:
                axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=9.5)
        axis.set_xticks(x, domains)
        axis.set_title(title, fontsize=10.5, pad=7)
        axis.set(ylabel="Mean absolute error (pp)", ylim=(0, 0.39))
        axis.legend(loc="upper center", ncol=3, handlelength=1, columnspacing=0.6, fontsize=9.5)
        style_axes(axis, grid=False)
    save(fig, axes, DEST / "refit.png")


def label_axes(axes, labels):
    for ax, label in zip(axes, labels, strict=True):
        style_axes(ax, grid=False)
        ax.set_title(label, fontsize=10.5, pad=7)


def highd_held_out(calibration):
    """Keep the original recording bootstrap and its zero bounds in the source table."""
    plt = manuscript_pyplot()
    dataset = "highD"
    directory = ROOT / dataset
    counts = pd.read_csv(directory / "risk_validation/tail_calibration_by_recording.csv")
    counts = counts.loc[counts.method.eq("pot_gpd")].rename(
        columns={"target_probability": "target_rate", "events": "windows"}
    )
    nominal = counts.loc[np.isclose(counts.target_rate, 0.01)].sort_values("recording_id")
    relative = nominal.exceedances.to_numpy() / nominal.windows.to_numpy()
    survival = pd.read_csv(directory / "heldout_tail_survival.csv")
    grid = survival.event_risk.to_numpy()
    test_probability = survival.test_survival.to_numpy()
    p_fit = survival.pot_survival.to_numpy()
    lower, upper = (
        survival.recording_lo95.to_numpy(),
        survival.recording_hi95.to_numpy(),
    )
    threshold = calibration.pot_u
    if nominal.windows.sum() != calibration.test_windows or not np.isclose(grid[0], threshold):
        raise ValueError(f"{dataset} frozen calibration records disagree")
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.88))
    left, right = axes
    fig.subplots_adjust(left=0.10, right=0.975, bottom=0.185, top=0.86, wspace=0.32)
    label_axes([left, right], [f"{dataset} held-out tail", "Variation across recordings"])
    floor = 0.35 / calibration.test_windows
    left.fill_between(
        grid,
        100 * np.maximum(lower, floor),
        upper * 100,
        step="post",
        where=upper > floor,
        color=BLUE,
        alpha=0.21,
        label="95% CI",
        linewidth=0,
    )
    left.step(
        grid,
        np.where(test_probability > 0, test_probability * 100, np.nan),
        where="post",
        color=BLUE,
        label="Observed",
        lw=1.3,
    )
    left.plot(
        grid,
        np.where(p_fit > 0, p_fit * 100, np.nan),
        color=ORANGE,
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
    left.legend(loc="lower left", handlelength=1.4, labelspacing=0.2)
    x = np.arange(len(nominal))
    right.bar(x, 100 * relative, width=0.65, color=BLUE)
    right.axhline(1.0, color=ORANGE, ls="--", lw=1.05, label="Target 1%")
    right.set(
        xticks=x,
        xticklabels=nominal.recording_id.map("{:02d}".format),
        xlabel="Held-out recording ID",
        ylabel="Observed exceedance (%)",
        ylim=(0.0, max(1.0, 100 * relative.max()) * 1.31),
    )
    right.legend(loc="upper left", fontsize=9.5)
    save(fig, axes, directory / "heldout_tail_diagnostics.png")


def population(domain):
    frame = windows(domain)
    directory = ROOT / domain
    model = GPDTailModel.from_dict(json.loads((directory / "evt_population.json").read_text()))
    np.testing.assert_allclose(
        np.sort(frame.event_risk), model.calibration_values, rtol=0, atol=1e-14
    )
    levels = np.array([model.return_level(100), model.return_level(1000)])
    assert model.u < levels[0] < levels[1] < frame.event_risk.max() <= 1.6
    np.testing.assert_allclose(model.survival(levels), [0.01, 0.001])
    np.testing.assert_allclose(frame.event_risk.gt(model.u).mean(), model.exceedance_rate)
    return frame, model, levels


def reliability(domain):
    """Reconcile the three archived development fits with disjoint recording tests."""
    directory = ROOT / domain
    frame = windows(domain)
    held = frame.split.eq("test")
    model = GPDTailModel.from_dict(json.loads((directory / "evt_train_val.json").read_text()))
    values = np.sort(frame.loc[~held, "event_risk"])
    np.testing.assert_allclose(values, model.calibration_values, rtol=0, atol=1e-14)
    test = frame.loc[held, "event_risk"]
    u = model.u
    scan = pd.read_csv(directory / "pot_threshold_diagnostics.csv").sort_values("u")
    qq = pd.read_csv(directory / "pot_fit_qq.csv")
    cal = pd.read_csv(directory / "evt_test_calibration.csv").sort_values("target_rate")
    curve = pd.read_csv(directory / "heldout_tail_survival.csv")
    by_id = pd.read_csv(directory / "evt_test_by_recording.csv")
    counts = by_id.loc[by_id.target_rate.eq(0.01)].sort_values("recording_id")
    np.testing.assert_allclose(qq.observed_excess, values[values > u] - u)
    np.testing.assert_allclose(cal.risk_level, [model.return_level(1 / x) for x in cal.target_rate])
    np.testing.assert_array_equal(cal.exceedances, [(test > t).sum() for t in cal.risk_level])
    assert counts.windows.sum() == len(test) and np.isclose(curve.event_risk.iloc[0], u)
    cut = cal.loc[cal.target_rate.eq(0.01), "risk_level"].item()
    observed = (test > cut).groupby(frame.loc[held, "recording_id"]).agg(["size", "sum"])
    np.testing.assert_array_equal(counts.recording_id, observed.index)
    np.testing.assert_array_equal(counts[["windows", "exceedances"]], observed)
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(4, 2, figsize=(IEEE_DOUBLE_WIDTH, 7.75))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.90, bottom=0.069, wspace=0.35, hspace=0.84)
    for ax, label in zip(
        axes[0], [f"{domain}  ·  Threshold and fit", "Tail fit and validation"], strict=True
    ):
        pos = ax.get_position()
        fig.text(pos.x0, 0.952, label, color=BLUE, weight="bold", fontsize=12.5)
        fig.add_artist(
            plt.Line2D(
                [pos.x0, pos.x1],
                [0.94] * 2,
                transform=fig.transFigure,
                lw=0.9,
                color=PAPER_BLUE_LIGHT,
            )
        )

    titles = (
        "Mean excess",
        "GPD shape",
        "0.1% risk level",
        "Excess quantiles",
        "Fitted tail",
        "Held-out tail",
        "By recording",
        "Calibration",
    )
    details = (
        f"$u$ = {u:.3f}",
        rf"$\xi$ = {model.xi:.3f}",
        f"{model.return_level(1000):.3f} at $u$",
        f"{len(qq):,} exceedances",
        f"n = {len(values):,}",
        f"n = {len(test):,}",
        "Target 1%",
        "95% pointwise CI",
    )
    for letter, ax, title, label in zip("abcdefgh", axes.T.flat, titles, details, strict=True):
        style_axes(ax, grid=False)
        ax.set_title(f"({letter})  {title}", loc="left", pad=6, weight="bold")
        ax.set_title(label, loc="right", pad=6, fontsize=10)
        ax.locator_params(nbins=4)
        ax.ticklabel_format(useOffset=False)
    for ax, key in zip(axes[:3, 0], ("mean_residual_life", "xi", "z1000"), strict=True):
        ax.plot(scan.u, scan[key], color=BLUE, lw=1.45)
        ax.axvline(u, color=PAPER_INK, lw=0.9, ls="--")
        chosen = scan.loc[np.isclose(scan.u, u), key].item()
        ax.plot(u, chosen, "o", color=ORANGE, ms=5, mec="white", mew=0.55)
        ax.set(xlabel="Candidate threshold", xlim=(scan.u.min(), scan.u.max()))
    a = axes[3, 0]
    limit = qq.max().max() * 1.04
    a.plot([0, limit], [0, limit], color=ORANGE, ls="--", lw=1.25)
    a.plot(qq.gpd_excess, qq.observed_excess, color=BLUE, lw=1.35)
    a.set(xlabel="GPD excess", ylabel="Observed excess", xlim=(0, limit), ylim=(0, limit))
    fit, hold, bars, calibration = axes[:, 1]
    x = np.unique(np.r_[u, values[values > u]])
    fit.stairs(
        100 * empirical_survival(values, x[:-1]),
        x,
        color=BLUE,
        lw=1.4,
        baseline=None,
        label="Observed",
    )
    keep = model.survival(x) > 0.35 / len(values)
    fit.plot(
        x[keep], 100 * model.survival(x[keep]), ls="--", lw=1.35, color=ORANGE, label="POT–GPD"
    )
    grid = curve.event_risk
    floor = 0.35 / len(test)
    hold.fill_between(
        grid,
        100 * curve.recording_lo95.clip(lower=floor),
        100 * curve.recording_hi95,
        where=curve.recording_hi95 > floor,
        step="post",
        color=PAPER_BLUE_LIGHT,
        alpha=0.58,
        lw=0,
        label="95% CI",
    )
    hold.step(grid, curve.test_survival.replace(0, np.nan) * 100, where="post", color=BLUE, lw=1.4)
    hold.plot(grid, curve.pot_survival.replace(0, np.nan) * 100, color=ORANGE, ls="--", lw=1.35)
    for ax, n in ((fit, len(values)), (hold, len(test))):
        ax.set(
            yscale="log",
            ylabel="Exceedance (%)",
            xlabel="Window risk",
            xlim=(u, max(x[-1], grid.max())),
        )
        ax.set_ylim(bottom=35 / n)
        ax.minorticks_off()
        ax.legend(loc="lower left", handlelength=1.3, borderaxespad=0.12, labelspacing=0.18)
    rates = 100 * counts.exceedances / counts.windows
    bars.bar(np.arange(len(counts)), rates, color=BLUE, width=0.72)
    bars.axhline(1, color=ORANGE, ls="--", lw=1.1)
    bars.set(
        xticks=np.arange(len(counts)),
        xticklabels=counts.recording_id,
        ylabel="Observed (%)",
        xlabel="Held-out recording ID",
        ylim=(0, max(rates.max(), 1) * 1.14),
    )
    if len(counts) > 10:
        bars.tick_params(axis="x", labelrotation=0)
        bars.set_xlim(-0.65, len(counts) - 0.35)
    t = cal.target_rate * 100
    calibration.fill_between(
        t,
        cal.observed_ci95_lower * 100,
        cal.observed_ci95_upper * 100,
        color=PAPER_BLUE_LIGHT,
        alpha=0.6,
        lw=0,
    )
    calibration.plot([0, 2], [0, 2], color=ORANGE, ls="--", lw=1.15)
    calibration.plot(t, cal.observed_rate * 100, color=BLUE, marker="o", ms=4, lw=1.4)
    calibration.set(
        xlabel="Target exceedance (%)",
        ylabel="Observed (%)",
        xlim=(0, 2.05),
        ylim=(0, 4.1),
        xticks=[0, 0.5, 1, 1.5, 2],
    )
    export(fig, "evt_reliability", directory)
    plt.close(fig)


def curved_figures(domain):
    risk_figure(*population(domain), domain)
    reliability(domain)


def plot_recall(ax, scores, maneuver, endpoint, label):
    subset = scores.loc[scores.maneuver.eq(maneuver)]
    x = np.arange(len(METHODS))
    for scope, offset, color, name in (
        ("population", -0.18, BLUE, "All recordings"),
        ("heldout", 0.18, ORANGE, "Held-out recordings"),
    ):
        rows = subset.loc[subset.scope.eq(scope)].set_index("method").loc[list(METHODS)]
        ax.bar(
            x + offset,
            100 * rows[f"{endpoint}_recall"],
            width=0.34,
            color=color,
            label=name,
        )
    ax.set_xticks(x, LABELS)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)


def roundabout():
    plt = manuscript_pyplot()
    scores = pd.read_csv(OUTPUT / "risk_comparison.csv")
    calibration = pd.read_csv(SOURCE / "evt_test_calibration.csv").sort_values("target_rate")
    slots = pd.read_csv(OUTPUT / "slot_retention_by_maneuver_neighbor_density.csv")
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.20))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.11, top=0.94, wspace=0.28, hspace=0.39)
    a, b, c, d = axes.ravel()
    plot_recall(a, scores, "entry", "oblique_close", "Oblique entry recall (%)")
    plot_recall(b, scores, "all", "sustained_close", "Sustained proximity recall (%)")
    a.set_ylim(0, a.get_ylim()[1] * 1.22)
    a.legend(
        loc="upper left",
        frameon=False,
        ncols=2,
        fontsize=9.5,
        columnspacing=0.8,
        handlelength=1.1,
    )

    target = 100 * calibration.target_rate.to_numpy()
    observed = 100 * calibration.observed_rate.to_numpy()
    plot_exceedance_rates(c, target, observed)
    c.set_xlabel("Target exceedance (%)")
    c.set_ylabel("Held-out exceedance (%)")
    c.set_ylim(0, 3.8)
    c.set_yticks([0, 1, 2, 3])
    c.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        handlelength=1.2,
        columnspacing=0.9,
        fontsize=9.5,
    )

    groups = ["1–3", "4–6", "7+"]
    x = np.arange(len(groups))
    for maneuver, color, offset in (
        ("entry", BLUE, -0.24),
        ("circulating", ORANGE, 0),
        ("exit", PAPER_INK, 0.24),
    ):
        subset = (
            slots.loc[slots.maneuver.eq(maneuver)].set_index("neighbor_density").reindex(groups)
        )
        d.bar(
            x + offset,
            100 * subset.retention_rate,
            width=0.22,
            color=color,
            label=maneuver.capitalize(),
        )
    d.set_xticks(x, groups)
    d.set_xlabel("Observed neighbors")
    d.set_ylabel("Tail retained in slots (%)")
    d.set_ylim(0, 120)
    d.legend(loc="upper left", ncols=3, handlelength=1.0, columnspacing=0.9, frameon=False)

    for axis in axes.flat:
        style_axes(axis, axis="y")
    save(fig, axes, SOURCE / "source_risk_and_evt.png")


if __name__ == "__main__":
    calibration = pd.read_csv(DEST / "calibration.csv")
    held_and_nested()
    roundabout()
    params = calibration.loc[calibration.dataset.eq("highD")].iloc[0]
    highd_held_out(params)
    evt_figure(params)
    for domain in DOMAINS[1:]:
        curved_figures(domain)
