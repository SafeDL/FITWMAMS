"""Render the published rounD qualification and four-mode world comparison."""

import json

import numpy as np
import pandas as pd

from tools.dataset_paths import world_component, world_directory
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_labeled_panels, audit_manuscript_render
from tools.plot_style import IEEE_DOUBLE_WIDTH, manuscript_pyplot, style_axes

POPULATIONS = ("tail", "natural")
POPULATION_LABELS = ("Long tail", "Natural")
MODES = ("log_replay", "always_reference", "always_autonomous", "selective_handover")
MODE_LABELS = ("Log replay", "Always reference", "Always autonomous", "Selective handover")
BLUE, ORANGE = "#4C78A8", "#F58518"
MODE_COLORS = ("#333333", BLUE, "#6C8CA5", ORANGE)
STIMULI = {
    "circulating_brake": "Circulating\nbrake",
    "entry_acceleration": "Entry\nacceleration",
    "spatial_negative": "Negative\ncontrol",
}


def relative_prior_distances(flow):
    marginal, joint = [], []
    for population in POPULATIONS:
        ks = pd.read_csv(flow / f"{population}_marginals.csv").groupby("arm").ks.mean()
        distance = (
            pd.read_csv(flow / f"{population}_tail_coverage.csv")
            .query("topology == 'all'")
            .set_index("arm").joint_sliced_wasserstein
        )
        marginal.append(100 * ks["three_stage"] / ks["single_stage"])
        joint.append(100 * distance["three_stage"] / distance["single_stage"])
    return marginal, joint


def render():
    world = world_directory("rounD")
    evaluation = world / "world_evaluation/causal_response_fixed"
    qualification = json.loads(
        (world / "qualification/qualification_comparison.json").read_text()
    )["results"]
    factual = pd.read_csv(evaluation / "factual_summary.csv").set_index("mode")
    controlled = pd.read_csv(evaluation / "controlled_summary.csv")
    controlled = controlled.loc[controlled["mode"].isin(MODES)]
    windows = controlled.pivot(index="stimulus", columns="mode", values="windows")
    contacts = controlled.pivot(index="stimulus", columns="mode", values="collisions")
    if not (windows.eq(windows[MODES[0]], axis=0).all().all() and (windows > 0).all().all()):
        raise ValueError("The four world modes must cover the same controlled windows")

    plt = manuscript_pyplot()
    plt.rcParams.update({
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.labelsize": 9,
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    })
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.05))
    fig.subplots_adjust(left=.17, right=.98, bottom=.15, top=.9355, wspace=.39, hspace=.63)
    prior, gate, error, response = axes.flat
    x = np.arange(len(POPULATIONS))
    marginal, joint = relative_prior_distances(world_component(world, "normalizing_flow"))
    prior.bar(x - .17, marginal, width=.31, color=BLUE, label="Marginal KS")
    prior.bar(x + .17, joint, width=.31, color=ORANGE, label="Joint distance")
    prior.axhline(100, color=MODE_COLORS[0], lw=.8, ls="--")
    prior.set(xticks=x, xticklabels=POPULATION_LABELS, xlim=(-.55, 1.55), ylim=(0, 128),
              yticks=np.arange(0, 101, 25), ylabel="Distance to source (% of single-stage)")
    prior.legend(loc="upper left", ncols=2, columnspacing=.8, handlelength=1.0)

    rows = [qualification[population] for population in POPULATIONS]
    (replay_count,) = {row["after"]["panel"] for row in rows}
    gate.bar(x - .17, [100 * row["raw_acceptance_rate"] for row in rows],
             width=.31, color=BLUE, label="Qualified per draw")
    gate.bar(x + .17, [100 * row["after"]["world_valid_prefix"] for row in rows],
             width=.31, color=ORANGE, label=f"Valid in {replay_count:,} replays")
    gate.set(
        xticks=x, ylim=(0, 123), yticks=np.arange(0, 101, 25),
        xticklabels=[f"{label}\n{row['raw_attempts']:,} raw draws"
                     for label, row in zip(POPULATION_LABELS, rows, strict=True)],
        ylabel="Background admission and replay (%)",
    )
    gate.legend(loc="upper left", ncols=2, columnspacing=.8, handlelength=1.0)

    y = np.arange(len(MODES))
    error.barh(y, factual.loc[list(MODES), "ade_observed_m"], height=.55, color=MODE_COLORS)
    error.set(yticks=y, yticklabels=MODE_LABELS, xlim=(0, 6.1), ylim=(3.55, -.55),
              xlabel="Background ADE to observations (m)")

    x = np.arange(len(STIMULI))
    rates = (100 * contacts / windows).loc[list(STIMULI)]
    for index, (mode, color) in enumerate(zip(MODES, MODE_COLORS, strict=True)):
        response.bar(x + (index - 1.5) * .2, rates[mode], width=.18, color=color)
    response.set_yscale("symlog", linthresh=2)
    response.set(
        xticks=x,
        xticklabels=[f"{label}\n(n = {windows.at[stimulus, MODES[0]]})"
                     for stimulus, label in STIMULI.items()],
        xlim=(-.6, 2.6), ylim=(0, 48), ylabel="Stimulated target contact (%)",
    )
    ticks = [0, 1, 2, 5, 10, 20, 40]
    response.set_yticks(ticks, [str(tick) for tick in ticks])
    response.tick_params(axis="y", which="minor", length=0)

    for label, axis in zip("abcd", axes.flat, strict=True):
        style_axes(axis, grid=False)
        axis.grid(axis="x" if axis is error else "y", color="#E5E5E5", linewidth=.45)
        axis.tick_params(color="black")
        axis.text(0, 1.025, label, transform=axis.transAxes, va="bottom", weight="bold",
                  fontsize=10, gid=f"panel-label-{label}")
    destination = world / "qualified_generation_and_world.png"
    audit_labeled_panels(fig, list(axes.flat))
    audit_manuscript_render(fig, destination.stem)
    path = save_research_figure(fig, destination)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
