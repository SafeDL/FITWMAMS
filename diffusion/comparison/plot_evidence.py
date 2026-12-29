"""Render released diffusion training and PCHIP reference comparisons."""

import json

import numpy as np
import pandas as pd

from diffusion.comparison import distribution_score, plot_diagnostics
from diffusion.comparison.case_evidence import (
    CURVED_DATASETS,
    ROOT,
    curved_pairs,
    evidence_directory,
)
from diffusion.comparison.diagnostic_cases import DATASETS, diagnostic_pairs
from diffusion.exid_ind.evaluation import MEAN, SINGLE
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_paths import save_research_figure
from tools.figure_qa import (
    audit_manuscript_render,
    require_panel_alignment,
    save_audited_panels,
)
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    IEEE_SINGLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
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
        raise ValueError("Training loss history and selected diffusion checkpoint differ")
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_WIDTH, 2.55))
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.205, top=0.84)
    steps = log.updates if "updates" in log else log.index
    selected_x = log.at[epoch, "updates"] if "updates" in log else epoch
    ax.plot(steps, log.train_loss, color=PAPER_BLUE_DARK, label="Train")
    ax.plot(steps, log.val_loss, color=PAPER_ORANGE_DARK, label="Validation", linestyle="--")
    ax.axvline(
        selected_x,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=0.75,
        label="Selected",
    )
    ax.set(
        xlabel="Optimizer updates" if "updates" in log else "Training epoch",
        ylabel="Masked residual loss",
    )
    ax.legend(
        ncols=3,
        loc="lower center",
        bbox_to_anchor=(0.46, 1.03),
        borderaxespad=0.0,
        fontsize=9.5,
        columnspacing=0.7,
        handlelength=1.4,
    )
    style_axes(ax)
    return fig, [ax], "training_curves.png"


def reference_reconstruction(dataset, directory, plt):
    from matplotlib.patches import Patch

    roundabout = dataset == "rounD"
    if roundabout:
        baseline_modes = ("pchip", "anchored050", "anchored_supported050")
        labels = ("PCHIP", "Anchored residual", "Anchored + map fallback")
        summaries = pd.read_csv(directory / "anchored_test_summary.csv").set_index("arm")
        directional = pd.read_csv(directory / "directional_test_summary.csv").set_index("arm")
        if not np.allclose(summaries.loc["pchip"], directional.loc["pchip"], atol=1e-10):
            raise ValueError("rounD directional and anchored comparisons have different PCHIP controls")
        modes = (*baseline_modes, "longitudinal_and_soft_lateral")
        labels += ("Directional residual",)
        summary = pd.concat([summaries, directional.drop(index="pchip")]).loc[list(modes)]
        last_label = "Trackable windows (%)"
    else:
        modes = ("pchip", MEAN, SINGLE)
        labels = ("PCHIP", "Residual diffusion (mean)", "Residual diffusion (one draw)")
        pairs = curved_pairs(dataset)
        summary = pd.read_csv(directory / "reference_test_summary.csv").set_index("arm").loc[list(modes)]
        last_label = "Cumulative windows (%)"

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.52))
    fig.subplots_adjust(
        left=0.108,
        right=0.985,
        bottom=0.12 if not roundabout else 0.05,
        top=0.865,
        hspace=0.35,
        wspace=0.35,
    )
    colors = (PAPER_ORANGE_DARK, PAPER_BLUE_DARK, PAPER_BLUE_LIGHT, PAPER_MUTED)[: len(modes)]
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
                fontsize=9.5,
            )
    if not roundabout:
        ax = axes[1, 1]
        for arm, color, line in zip(modes, colors, ("--", "-", ":"), strict=True):
            data = np.sort(pairs.loc[pairs.arm.eq(arm), "ade_m"].to_numpy())
            ax.step(
                np.r_[0.0, data],
                np.arange(len(data) + 1) * 100 / len(data),
                where="post",
                color=color,
                linewidth=1.35,
                linestyle=line,
            )
        ax.set(
            xlabel="Per-window NPC ADE (m)",
            ylabel=last_label,
            xlim=(0, None),
            ylim=(0, 100),
        )
    for ax in axes.flat:
        style_axes(ax, grid=False)
    if not roundabout:
        style_axes(axes[1, 1], grid=True, axis="y")
    fig.legend(
        handles=[Patch(facecolor=c, label=label) for c, label in zip(colors, labels, strict=True)],
        ncols=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        fontsize=9.5,
        columnspacing=1.0,
    )
    return fig, list(axes.flat), "reference_reconstruction.png"


def render(dataset):
    directory = evidence_directory(dataset)
    plt = manuscript_pyplot()
    for plot in (training, reference_reconstruction):
        fig, axes, name = plot(dataset, directory, plt)
        path, _ = save_audited_panels(fig, axes, ROOT / dataset / name)
        plt.close(fig)
        print(path)


def render_highd_training():
    from diffusion.highD.train import plot_training_curves

    directory = evidence_directory("highD")
    history = json.loads((directory / "training.json").read_text())["history"]
    figure, axes = plot_training_curves(history)
    require_panel_alignment(figure, axes=axes, panel_ids="abcd", strict=True)
    audit_manuscript_render(figure, "training_curves")
    path = save_research_figure(figure, directory / "training_curves.png")
    manuscript_pyplot().close(figure)
    print(path)


def main():
    """Read frozen summaries and frames without rescoring or replaying the decoders."""
    render_highd_training()
    plt = manuscript_pyplot()
    for dataset in DATASETS:
        directory = evidence_directory(dataset)
        plot_diagnostics.render_dataset(dataset, diagnostic_pairs(dataset), directory, plt)
        if dataset in CURVED_DATASETS:
            render(dataset)
            frames = pd.read_csv(directory / "reference_case_frames.csv")
            figure, axes = plot_diagnostics.plot_case_tracks(frames, plt)
            save_audited_panels(figure, axes, ROOT / dataset / "evaluation_diagnostics.png")
            plt.close(figure)
    comparison = ROOT / "dataset_comparison"
    name = "paired_reference_accuracy"
    figure, axes = plot_diagnostics.plot_paired_accuracy(pd.read_csv(comparison / f"{name}.csv"), plt)
    save_audited_panels(figure, axes, comparison / f"{name}.png")
    plt.close(figure)
    distribution_score.plot(pd.read_csv(comparison / "position_scores.csv"))


if __name__ == "__main__":
    main()
