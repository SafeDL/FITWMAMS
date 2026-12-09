"""Render released diffusion training and PCHIP reference comparisons."""

import json

import numpy as np
import pandas as pd

from diffusion.src.curved_reference_evidence import IDENTITY, MEAN, SINGLE, ZERO, METRIC_WEIGHTS, recording_effect, summarize
from diffusion.src.reference_case_evidence import ROOT, evidence_directory, curved_pairs
from process_dataset.src.risk_construction import INTERVAL_REPLICATES
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment, save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    IEEE_SINGLE_WIDTH,
    REAL_COLOR,
    REFERENCE_COLOR,
    manuscript_pyplot,
    style_axes,
)

WORLD = PROJECT_ROOT / "results/hierarchical_world_model"
METRICS = {
    "ade_m": "NPC ADE (m)",
    "fde_m": "NPC FDE (m)",
    "heading_mae_rad": "NPC heading MAE (rad)",
}


def training(dataset, directory, plt):
    if dataset == "rounD":
        assets = WORLD / "rounD/world_assets"
        receipt = json.loads((assets / "reference_diffusion.json").read_text())
        history = assets / "reference_train_val.csv"
        epoch = receipt["selected_epoch"]
    else:
        receipt = json.loads((directory / "assets.json").read_text())
        history = directory / "train_val.csv"
        epoch = receipt["selected"]["epoch"]
    log = pd.read_csv(history).set_index("epoch")
    if len(log) != receipt["epochs"] or log.val_loss.idxmin() != epoch:
        raise ValueError(
            "Training loss history and selected diffusion checkpoint differ"
        )
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_WIDTH, 2.55))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.18, top=0.84)
    steps = log.updates if "updates" in log else log.index
    selected_x = log.at[epoch, "updates"] if "updates" in log else epoch
    ax.plot(steps, log.train_loss, color=REAL_COLOR, label="Train")
    ax.plot(steps, log.val_loss, color=GENERATED_COLOR, label="Validation")
    ax.axvline(
        selected_x,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=0.75,
        label="Selected epoch",
    )
    ax.set(xlabel="Optimizer updates" if "updates" in log else "Training epoch", ylabel="Masked residual loss")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0.0, 1.03), borderaxespad=0.0, fontsize=7.0, columnspacing=0.9, handlelength=1.4)
    style_axes(ax)
    return fig, [ax], "training_curves.png"


def paired_effects(pairs):
    values = pairs.pivot(index=IDENTITY, columns="arm", values=list(METRICS))
    support = pairs.loc[pairs.arm.eq("pchip")].set_index(IDENTITY)
    rows = []
    for arm in (MEAN, ZERO, SINGLE):
        for metric, weight in METRIC_WEIGHTS.items():
            effect = recording_effect(values[metric][arm] - values[metric]["pchip"], support[weight])
            lower, upper = effect["interval_95_m"]
            rows.append({"arm": arm, "metric": metric, "residual_minus_pchip": effect["difference_m"],
                         "lower_95": lower, "upper_95": upper, "recordings": support.index.unique("recording_id").size,
                         "recording_bootstrap_replicates": INTERVAL_REPLICATES})
    return pd.DataFrame(rows)


def reference_reconstruction(dataset, directory, plt):
    from matplotlib.patches import Patch

    roundabout = dataset == "rounD"
    if roundabout:
        baseline_modes = ("pchip", "anchored050", "anchored_supported050")
        labels = ("PCHIP interpolation", "Anchored residual", "Anchored + map fallback")
        summaries = pd.read_csv(directory / "anchored_test_summary.csv").set_index(
            "arm"
        )
        directional = pd.read_csv(directory / "directional_test_summary.csv").set_index(
            "arm"
        )
        if not np.allclose(
            summaries.loc["pchip"], directional.loc["pchip"], atol=1e-10
        ):
            raise ValueError(
                "rounD directional and anchored comparisons have different PCHIP controls"
            )
        modes = (*baseline_modes, "longitudinal_and_soft_lateral")
        labels += ("Directional residual",)
        summary = pd.concat([summaries, directional.drop(index="pchip")]).loc[
            list(modes)
        ]
        last_label = "Trackable windows (%)"
    else:
        modes = ("pchip", MEAN, SINGLE)
        labels = ("PCHIP interpolation", "Residual Diffusion (mean)", "Residual Diffusion (1-draw)")
        pairs = curved_pairs(dataset)
        full = summarize(pairs, ["arm"]).set_index("arm")
        full.to_csv(directory / "reference_test_summary.csv")
        paired_effects(pairs).to_csv(directory / "reference_test_paired_effects.csv", index=False)
        summary = full.loc[list(modes)]
        last_label = "Cumulative windows (%)"

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.35))
    fig.subplots_adjust(
        left=0.095, right=0.985, bottom=0.09, top=0.88, hspace=0.40, wspace=0.32
    )
    colors = (REAL_COLOR, GENERATED_COLOR, "#D8B394", "#8C6B50")[: len(modes)]
    x = np.arange(len(modes))
    panels = [(summary[key].to_numpy(), label) for key, label in METRICS.items()]
    if roundabout:
        panels.append((100 * summary.tracking_window_on_road.to_numpy(), last_label))
    for ax, (values, name) in zip(axes.flat[: len(panels)], panels, strict=True):
        ax.bar(x, values, color=colors, width=0.57)
        ax.set(xticks=[], ylabel=name, ylim=(0, max(values) * 1.24))
        for i, value in enumerate(values):
            fmt = ".1f" if name == last_label else ".3f"
            ax.annotate(
                format(value, fmt),
                (i, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    if not roundabout:
        ax = axes[1, 1]
        for arm, color in zip(modes, colors, strict=True):
            data = np.sort(pairs.loc[pairs.arm.eq(arm), "ade_m"].to_numpy())
            ax.step(
                np.r_[0.0, data],
                np.arange(len(data) + 1) * 100 / len(data),
                where="post",
                color=color,
                linewidth=1.35,
            )
        ax.set(
            xlabel="Per-window NPC ADE (m)",
            ylabel=last_label,
            xlim=(0, 1.),
            ylim=(0, 100),
        )
    for ax in axes.flat:
        style_axes(ax, grid=False)
    if not roundabout:
        style_axes(axes[1, 1], grid=True, axis="y")
    fig.legend(
        handles=[
            Patch(facecolor=c, label=label)
            for c, label in zip(colors, labels, strict=True)
        ],
        ncols=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.975),
        fontsize=7.3,
        columnspacing=1.0,
    )
    return fig, list(axes.flat), "reference_reconstruction.png"


def render(dataset):
    directory = evidence_directory(dataset)
    plt = manuscript_pyplot()
    qa_path = directory / "figure_qa.json"
    reports = json.loads(qa_path.read_text()) if qa_path.is_file() else {}
    for plot in (training, reference_reconstruction):
        fig, axes, name = plot(dataset, directory, plt)
        path, reports[name] = save_audited_panels(fig, axes, ROOT / dataset / name)
        plt.close(fig)
        print(path)
    qa_path.write_text(json.dumps(reports, indent=2) + "\n")


def render_highd_training():
    from diffusion.src.train import plot_training_curves

    directory = evidence_directory("highD")
    history = json.loads((directory / "training.json").read_text())["history"]
    figure, axes = plot_training_curves(history)
    alignment = require_panel_alignment(figure, axes=axes, panel_ids="abcd", strict=True)
    rendering = audit_manuscript_render(figure, "training_curves")
    path = save_research_figure(figure, directory / "training_curves.png")
    qa_path = directory / "figure_qa.json"
    reports = json.loads(qa_path.read_text()) if qa_path.is_file() else {}
    reports[path.name] = {"alignment": alignment, "rendering": rendering}
    qa_path.write_text(json.dumps(reports, indent=2) + "\n")
    manuscript_pyplot().close(figure)
    print(path)


if __name__ == "__main__":
    render_highd_training()
    for dataset in ("exiD", "rounD", "inD"):
        render(dataset)
