"""Render manuscript diagnostics for the frozen knot-conditioned tests."""

import argparse
import json

import numpy as np
import pandas as pd

from diffusion.src.curved_reference_evidence import MEAN, SINGLE, ZERO, recording_effect
from diffusion.src.data import HORIZON_STEPS
from diffusion.src.diagnostic_cases import CASE_FILE, DATASETS, diagnostic_pairs
from diffusion.src.reference_case_evidence import (
    CASE_NAMES, CURVED_DATASETS, ROOT, evidence_directory, reference_pairs,
)
from process_dataset.src.recording_split import sha256
from process_dataset.src.risk_construction import INTERVAL_REPLICATES
from tools.dataset_paths import world_directory
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    REFERENCE_COLOR,
    manuscript_pyplot,
    style_axes,
)

SERIES = (
    ("observed", "Recorded", REFERENCE_COLOR, "-"),
    ("pchip", "PCHIP", REAL_COLOR, "--"),
    ("residual", "Residual mean", GENERATED_COLOR, "-"),
)
CASE_TITLES = ("Typical lower-ADE window", "Typical higher-ADE window")


def deployment_fields(dataset):
    if dataset == "highD":
        return dict(residual_scale=1., anchored=False,
                    checkpoint_sha256=sha256(ROOT / "highD/checkpoints/best_background_diffusion.pt"))
    directory = evidence_directory(dataset)
    if dataset == "rounD":
        frozen = world_directory(dataset, "") / "world_assets/frozen.json"
        decoder = json.loads(frozen.read_text())["residual_decoder"]
        scale = decoder["scale"]
        protocol = json.loads((directory / "anchored_test_protocol.json").read_text())
        arm = protocol["candidates"]
        if arm["anchored050"][0] != scale or arm["anchored_supported050"][0] != scale:
            raise ValueError("rounD factual evidence does not use the deployed residual scale")
        if protocol["weight_sha256"] != decoder["weight_sha256"]:
            raise ValueError("rounD factual evidence and deployed decoder use different checkpoints")
        return dict(residual_scale=scale, anchored=True, checkpoint_sha256=decoder["weight_sha256"])
    protocol = json.loads((directory / "reference_test_protocol.json").read_text())
    assets = json.loads((directory / "assets.json").read_text())
    if protocol["decoder"] != assets.get("decoder", {"scale": 1.}) or protocol["checkpoint_sha256"] != assets["sha256"]:
        raise ValueError(f"{dataset} factual evidence does not match the deployed decoder and checkpoint")
    return dict(residual_scale=protocol["decoder"]["scale"], anchored=dataset == "inD", checkpoint_sha256=assets["sha256"])


def paired_results():
    rows = []
    for dataset in DATASETS:
        data = (pd.read_csv(ROOT / "highD/reference_multidraw_pairs.csv")
                if dataset == "highD" else reference_pairs(dataset))
        data = data.set_index("recording_id")
        weight = data.weight
        row = {"dataset": dataset, "windows": len(data), "recordings": data.index.nunique(),
               "draws": int(data.draws.iloc[0]), "ade_weighting": "window" if dataset == "highD" else "observed NPC frame",
               "recording_bootstrap_replicates": INTERVAL_REPLICATES, **deployment_fields(dataset)}
        for name in ("pchip", MEAN, ZERO, SINGLE, "residual_sample_mean", "min_ade_k_m",
                     "pairwise_distance_m", "deployed_mean_ade_m"):
            if name in data:
                column = name if name.endswith("_m") else f"{name}_ade_m"
                row[column] = np.average(data[name], weights=weight)
        for arm in (MEAN, ZERO, SINGLE):
            delta = data[arm] - data.pchip
            effect = recording_effect(delta, weight)
            low, high = effect["interval_95_m"]
            lower = int(delta.lt(-1.e-9).sum())
            higher = int(delta.gt(1.e-9).sum())
            row.update({f"{arm}_difference_m": effect["difference_m"],
                        f"{arm}_lower_95_m": low, f"{arm}_upper_95_m": high,
                        f"{arm}_recordings_improved": effect["recordings_improved"],
                        f"{arm}_windows_lower_ade": lower, f"{arm}_windows_higher_ade": higher,
                        f"{arm}_windows_tied": len(delta) - lower - higher,
                        f"{arm}_lower_ade_fraction": lower / len(delta)})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_paired_accuracy(values, plt):
    fig, (effects, fractions, metrics) = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_WIDTH, 2.95))
    fig.subplots_adjust(left=.085, right=.985, bottom=.31, top=.86, wspace=.38)
    groups = np.arange(len(values))
    delta = 100 * values[f"{MEAN}_difference_m"]
    bars = effects.bar(groups, delta, color=np.where(delta.lt(0), REAL_COLOR, GENERATED_COLOR), width=.65)
    effects.bar_label(bars, labels=[f"{value:+.2f}" for value in delta], padding=3, fontsize=7.3)
    span = max(delta.max(), 0.) - min(delta.min(), 0.)
    effects.set_ylim(min(delta.min(), 0.) - .18 * span, max(delta.max(), 0.) + .18 * span)
    effects.axhline(0, color=REFERENCE_COLOR, linewidth=.75)
    effects.set(ylabel="ADE difference (cm)")
    effects.set_title("Residual mean − PCHIP", fontsize=8.5, loc="left", x=.08, pad=6)

    bottom = np.zeros(len(values))
    for field, color, label in (("lower_ade", REAL_COLOR, "Lower"), ("tied", "#DFDFDF", "Tied"),
                                ("higher_ade", GENERATED_COLOR, "Higher")):
        shares = 100 * values[f"{MEAN}_windows_{field}"] / values.windows
        fractions.bar(groups, shares, bottom=bottom, width=.65, color=color, label=label)
        bottom += shares.to_numpy()
    fractions.set(ylabel="Windows (%)", ylim=(0, 100))
    fractions.set_title("Window-level change", fontsize=8.5, loc="left", x=.08, pad=6)
    fractions.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=3, fontsize=7.2,
                     columnspacing=.9, handlelength=1.2)

    colors = ("#8C9196", REAL_COLOR, "#8FA9C4", GENERATED_COLOR, "#D8B394")
    for i, (column, label, color) in enumerate(zip(
            ("pchip_ade_m", f"{ZERO}_ade_m", f"{MEAN}_ade_m", f"{SINGLE}_ade_m", "min_ade_k_m"),
            ("PCHIP", "Zero latent", "Draw mean", "1-draw", "minADE"), colors, strict=True)):
        metrics.bar(groups + (i - 2) * .165, 100 * values[column], width=.155, label=label, color=color)
    metrics.set(ylabel="NPC ADE (cm)", ylim=(0, None))
    metrics.set_title("Accuracy by draw mode", fontsize=8.5, loc="left", x=.08, pad=6)
    metrics.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, fontsize=7.0,
                   columnspacing=.8, handlelength=1.2)

    for axis in (effects, fractions, metrics):
        axis.set_xticks(groups, values.dataset, fontsize=7.8)
        style_axes(axis, grid=axis is not effects, axis="y")
    return fig, [effects, fractions, metrics]


def plot_case_tracks(dataset, rows, plt):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.90))
    figure.subplots_adjust(
        left=0.10, right=0.985, bottom=0.135, top=0.88, hspace=0.42, wspace=0.33
    )
    handles = [
        Line2D([], [], color=color, linestyle=ls, label=label)
        for _, label, color, ls in SERIES
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4,
            color=REFERENCE_COLOR,
            markerfacecolor="white",
            label="Observed knot frame",
        )
    )
    handles.append(Patch(facecolor=GENERATED_COLOR, alpha=.21, label="8-draw range"))
    figure.legend(
        handles=handles,
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.977),
        columnspacing=1.5,
    )
    for col, (case, title) in enumerate(zip(CASE_NAMES, CASE_TITLES, strict=True)):
        track, error = axes[:, col]
        values = rows.loc[rows.case.eq(case)].sort_values("time_s")
        knots = values.loc[values.observed_knot_frame]
        track.fill_between(values.residual_progress_m, values.sample_offset_min_m, values.sample_offset_max_m,
                           color=GENERATED_COLOR, alpha=.21, linewidth=0)
        error.fill_between(values.time_s, values.sample_error_min_m, values.sample_error_max_m,
                           color=GENERATED_COLOR, alpha=.21, linewidth=0)
        for arm, _, color, ls in SERIES:
            track.plot(
                values[f"{arm}_progress_m"],
                values[f"{arm}_offset_m"],
                color=color,
                linestyle=ls,
                linewidth=1.45,
            )
        track.plot(
            knots.observed_progress_m,
            knots.observed_offset_m,
            linestyle="none",
            marker="o",
            markeredgewidth=0.8,
            markersize=4,
            markerfacecolor="white",
            color=REFERENCE_COLOR,
            zorder=4,
        )
        track.set(xlabel="Distance along route (m)", ylabel="Lateral offset (m)")
        track.margins(0.05, 0.14)
        track.set_title(title, x=0.05, loc="left", pad=9)
        error.vlines(
            knots.time_s,
            0,
            1,
            transform=error.get_xaxis_transform(),
            color="#D0D0D0",
            linewidth=0.55,
        )
        for arm, _, color, ls in SERIES[1:]:
            error.plot(
                values.time_s,
                values[f"{arm}_error_m"],
                color=color,
                linestyle=ls,
                linewidth=1.45,
            )
        error.set(
            xlabel="Time in window (s)",
            ylabel="Position error (m)",
            xlim=(0, HORIZON_STEPS / 25.0),
            ylim=(0, None),
        )
        item = values.iloc[0]
        delta = item.window_residual_ade_m - item.window_pchip_ade_m
        figure.text(
            0.10 + col * 0.49,
            0.025,
            f"{item.window_id} · NPC {item.npc_slot} · Window ΔADE {delta:+.3f} m",
            fontsize=7.5,
        )
    for axis in axes.flat:
        style_axes(axis)
        axis.set_axisbelow(True)
    return figure, list(axes.flat)


def plot_test_diagnostics(dataset, pairs, cases, plt, *, split="test"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    orange = "#B56A36"
    pale_orange = "#EED9C8"
    figure, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.50))
    figure.subplots_adjust(left=.095, right=.985, bottom=.15, top=.91, hspace=.62, wspace=.30)
    summary, distribution, lower, higher = axes.flat
    draws = int(pairs.draws.iloc[0])
    best_label = f"Best of {draws}"
    methods = ("pchip", SINGLE, "min_ade_k_m")
    mean = np.average(pairs[list(methods)], weights=pairs.weight, axis=0) * 100
    columns = summary.bar(np.arange(3), mean, width=.58, color=[REAL_COLOR, orange, pale_orange],
                          edgecolor=[REAL_COLOR, orange, orange], linewidth=.7, zorder=2)
    summary.bar_label(columns, labels=[f"{value:.2f}" for value in mean], padding=3, fontsize=8)
    summary.set(xticks=np.arange(3), xticklabels=("PCHIP", "Diffusion\ndraw 1", f"{best_label}\n(post hoc)"),
                ylabel="Mean ADE (cm)", ylim=(0, max(mean) * 1.28))
    summary.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))

    deltas = 100 * (pairs[list(methods[1:])].to_numpy() - pairs.pchip.to_numpy()[:, None])
    domain = [min(float(deltas.min()), 0.0), max(float(deltas.max()), 0.0)]
    for values, linestyle, label in zip(deltas.T, ("-", "--"), ("Diffusion draw 1", best_label), strict=True):
        ordered = np.sort(values)
        cumulative = np.arange(1, len(ordered) + 1) / len(ordered)
        distribution.step(np.r_[domain[0], ordered, domain[1]], np.r_[0, cumulative, 1],
                          where="post", color=orange, linestyle=linestyle, linewidth=1.4, label=label)
    distribution.axvline(0, color="#777777", linewidth=.8, zorder=1)
    distribution.set(xlabel="ADE change vs. PCHIP (cm)", ylabel="Cumulative windows", ylim=(0, 1.035),
                     yticks=[0, .25, .50, .75, 1])
    distribution.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    distribution.xaxis.set_major_locator(MaxNLocator(6))
    distribution.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncols=2,
                        borderaxespad=0, handlelength=2.1, columnspacing=1.2)

    for axis, case_name in zip((lower, higher), CASE_NAMES, strict=True):
        trace = cases.loc[cases.case.eq(case_name)]
        if trace.empty:
            axis.text(.5, .5, "No matching windows", ha="center", va="center", transform=axis.transAxes)
        else:
            trace = trace.sort_values("time_s")
            axis.fill_between(trace.time_s, 100 * trace.draw_min_error_m, 100 * trace.draw_max_error_m,
                              color=pale_orange, linewidth=0, zorder=2)
            axis.plot(trace.time_s, 100 * trace.pchip_error_m, color=REAL_COLOR, linestyle="--", zorder=3)
            axis.plot(trace.time_s, 100 * trace.draw_error_m, color=orange, zorder=4)
        if dataset == "highD":
            for knot in (2, 4):
                axis.axvline(knot, color="#8C8C8C", linewidth=.7, linestyle=":", zorder=2)
        axis.set(xlabel="Time in window (s)", ylabel="Mean position error (cm)", xlim=(0, 6),
                 xticks=np.arange(7))
    upper = 1 if cases.empty else 106 * cases[["pchip_error_m", "draw_max_error_m"]].max().max()
    for axis in (lower, higher):
        axis.set_ylim(0, upper)
        axis.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))

    for axis, title in zip(axes.flat, ("Reconstruction error", "Paired error distribution",
                                      "Typical improvement", "Typical degradation"), strict=True):
        axis.set_title(title, loc="left", x=.065, pad=7, weight="bold")
        style_axes(axis, grid=axis in (lower, higher), axis="y")

    figure.legend(handles=[Line2D([], [], color=REAL_COLOR, ls="--", label="PCHIP"),
                           Line2D([], [], color=orange, label="Diffusion draw 1"),
                           Patch(facecolor=pale_orange, label=f"Range across {draws} draws")],
                  loc="lower center", bbox_to_anchor=(.53, .022), ncols=3, handlelength=2.4)
    return figure, list(axes.flat)


def render_dataset(dataset, pairs, directory, plt, *, split="test"):
    cases = pd.read_csv(directory / CASE_FILE)
    filename = "evaluation_diagnostics.png" if dataset == "highD" else "sampling_diagnostics.png"
    figure, axes = plot_test_diagnostics(dataset, pairs, cases, plt, split=split)
    destination = directory if dataset == "highD" else ROOT / dataset
    path = save_dataset_figure(figure, axes, destination / filename, directory)
    plt.close(figure)
    print(path)


def save_dataset_figure(figure, axes, target, directory):
    path, report = save_audited_panels(figure, axes, target)
    qa_path = directory / "figure_qa.json"
    reports = json.loads(qa_path.read_text()) if qa_path.is_file() else {}
    reports[target.name] = report
    qa_path.write_text(json.dumps(reports, indent=2) + "\n")
    return path


def render_comparison(plt):
    comparison = ROOT / "dataset_comparison"
    comparison.mkdir(exist_ok=True)
    values = paired_results()
    values.to_csv(comparison / "paired_reference_accuracy.csv", index=False)
    figure, axes = plot_paired_accuracy(values, plt)
    path, report = save_audited_panels(
        figure, axes, comparison / "paired_reference_accuracy.png"
    )
    (comparison / "figure_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append", dest="datasets")
    parser.add_argument("--comparison", action="store_true")
    args = parser.parse_args()
    plt = manuscript_pyplot()
    if not args.comparison:
        for dataset in args.datasets or DATASETS:
            directory = evidence_directory(dataset)
            render_dataset(dataset, diagnostic_pairs(dataset), directory, plt)
            if dataset in CURVED_DATASETS:
                cases = pd.read_csv(directory / "reference_case_frames.csv")
                figure, axes = plot_case_tracks(dataset, cases, plt)
                print(save_dataset_figure(figure, axes, ROOT / dataset / "evaluation_diagnostics.png", directory))
                plt.close(figure)
    if args.comparison or args.datasets is None:
        render_comparison(plt)
