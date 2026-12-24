"""Four-domain handover and driver-style comparisons from frozen source tables."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator
from PIL import Image

from tools.figure_paths import ROOT, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BG_NEUTRAL,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_INK,
    PAPER_ORANGE_MID,
    manuscript_pyplot,
    style_axes,
)

BASE = ROOT / "results/hierarchical_world_model/dataset_comparison"
CONFORMAL = BASE / "conformal_handover"
STYLE = BASE / "style_takeover"
DOMAINS = ["highD", "exiD", "rounD", "inD"]
COLORS = [PAPER_BLUE_LIGHT, PAPER_BLUE_DARK, PAPER_ORANGE_MID]
STATIC = "静态码本逐步耦合二态移交"
MAIN = "路线 Frenet 定向共形反事实移交"
METHODS = ["Static-codebook handover", "Ours"]
EXECUTORS = ["Population-Calibrated Microscopic Driver Baseline", "Ours"]
PLANNERS = [
    "highD\nCaRL",
    "highD\nDiffusion Planner",
    "exiD\nCaRL",
    "rounD\nFlow-Planner",
    "inD\nVectorPlanner",
]
plt = manuscript_pyplot()


def save(fig, folder, name):
    try:
        path = save_research_figure(fig, folder / f"{name}.png")
    finally:
        plt.close(fig)
    with Image.open(path) as image:
        assert image.format == "PNG" and min(image.size) > 500
        assert np.allclose(image.info["dpi"], 300, atol=0.01)
        image.verify()


def bars(axis, table, title, digits=None, *, horizontal=False, colors=COLORS):
    if not np.isfinite(table.values).all() or (table.values < 0).any():
        raise ValueError(f"Expected finite nonnegative values for {title}")
    style_axes(axis, grid=digits is None, axis="x" if horizontal else "y")
    positions = np.arange(len(table))
    width = 0.74 / len(table.columns)
    draw = axis.barh if horizontal else axis.bar
    for index, column in enumerate(table):
        offset = (index - (len(table.columns) - 1) / 2) * width
        group = draw(
            positions + offset,
            table[column],
            width * 0.91,
            color=colors[index],
            label=column,
        )
        if digits is not None:
            axis.bar_label(group, fmt=f"%.{digits}f", padding=2, color=PAPER_INK)
    upper = table.values.max() * (1.17 if digits is not None else 1.09) or 1.0
    if horizontal:
        axis.set_yticks(positions, table.index)
        axis.set_ylim(len(table) - 0.5, -0.5)
        axis.set_xlim(0, upper)
    else:
        axis.set_xticks(positions, table.index)
        axis.set_xlim(-0.5, len(table) - 0.5)
        axis.set_ylim(0, upper)
    axis.set_title(title, loc="left", weight="bold")


def legend(fig, *axes):
    entries = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    fig.legend(
        entries.values(), entries.keys(), loc="outside upper center", ncols=len(entries)
    )


def grouped(folder, name, panels, *, counts=False, horizontal=False, sharey=False):
    rows = len(panels) // 2
    height = 3.05 if horizontal else 2.28 if rows == 1 else 3.95
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, height),
        layout="constrained",
        sharex="col",
        sharey=sharey,
        squeeze=False,
    )
    for axis, (title, table) in zip(axes.flat, panels, strict=True):
        bars(axis, table, title, horizontal=horizontal)
        if counts:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    legend(fig, axes[0, 0])
    save(fig, folder, name)


def comparison(frame, key, metric, labels, levels, order=DOMAINS):
    table = frame.pivot(index="domain", columns=key, values=metric).loc[order, levels]
    table.columns = labels
    return table


def directional_margin():
    coverage = (
        pd.read_csv(CONFORMAL / "coverage.csv")
        .query("selected")
        .set_index("domain")
        .loc[DOMAINS]
    )
    assert np.allclose(coverage.coverage, coverage.matched_coverage)
    margin = coverage[["static_matched_m", "margin_m"]].copy()
    margin.columns = METHODS
    triggers = coverage[["omnidirectional", "directional"]].copy()
    triggers.columns = ["Omnidirectional", "Ours"]
    triggers.index = [
        f"{domain}\n−{100 * fraction:.1f}%"
        for domain, fraction in coverage.reduction.items()
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.46), layout="constrained"
    )
    bars(axes[0], margin, "(a) Safety margin at matched coverage (m)")
    bars(
        axes[1],
        triggers,
        "(b) Adjacent-pair triggers and reduction",
        0,
        colors=[PAPER_ORANGE_MID, PAPER_BLUE_DARK],
    )
    legend(fig, *axes)
    save(fig, CONFORMAL, "directional_margin_4domain")


def marginal_jsd():
    marginal = pd.read_csv(CONFORMAL / "marginal_jsd.csv").query("stratum == '全集'")
    features = ["速度", "加速度", "净距", "车头时距", "有限碰撞时间"]
    labels = [
        "Speed",
        "Acceleration",
        "Net gap",
        "Time headway",
        "Finite time to collision",
    ]
    matrices = [
        marginal[marginal.method == method]
        .pivot(index="feature", columns="domain", values="jsd_nats")
        .loc[features, DOMAINS]
        .to_numpy()
        for method in [STATIC, MAIN]
    ]
    values = np.stack(matrices)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            "Logarithmic Jensen–Shannon scale requires finite positive values"
        )
    # The two methods share one scale across five orders of magnitude.
    scale = LogNorm(vmin=10 ** np.floor(np.log10(values.min())), vmax=values.max())
    cmap = LinearSegmentedColormap.from_list(
        "divergence", [PAPER_BG_NEUTRAL, PAPER_BLUE_DARK]
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 2.95), sharey=True, layout="constrained"
    )
    for axis, matrix, title in zip(
        axes, matrices, ["(a) " + METHODS[0], "(b) Ours"], strict=True
    ):
        image = axis.imshow(
            matrix, cmap=cmap, norm=scale, aspect="auto", interpolation="nearest"
        )
        axis.set_xticks(range(len(DOMAINS)), DOMAINS)
        axis.set_yticks(range(len(labels)), labels)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(title, loc="left", weight="bold")
    colorbar = fig.colorbar(
        image, ax=axes, orientation="horizontal", pad=0.12, aspect=48
    )
    colorbar.set_label("6 s Jensen–Shannon divergence (nats, log scale)")
    colorbar.ax.tick_params(labelsize=10)
    colorbar.outline.set_visible(False)
    save(fig, CONFORMAL, "marginal_jsd_4domain")


def mechanism_ordering():
    mechanism = pd.read_csv(CONFORMAL / "mechanism.csv")
    assert mechanism.scenarios.eq(1024).all()
    base = mechanism[mechanism.policy == "Base"].copy()
    base["domain"] = base.domain + "\n" + base.planner
    order = mechanism[
        (mechanism.method == MAIN) & (mechanism.planner == "Diffusion Planner")
    ]
    counts = order.set_index("policy").loc[
        ["conservative", "Base", "Continuation B"], ["violations"]
    ]
    counts.index = ["Conservative", "Base", "Continuation\nB"]

    fig = plt.figure(figsize=(IEEE_DOUBLE_WIDTH, 3.85), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.15])
    collisions = fig.add_subplot(grid[0, 0])
    missed = fig.add_subplot(grid[1, 0], sharex=collisions)
    policy = fig.add_subplot(grid[:, 1])
    for axis, metric, title in [
        (collisions, "collisions", "(a) Collisions with the base policy"),
        (missed, "missed", "(b) Missed handovers at collision"),
    ]:
        table = comparison(base, "method", metric, METHODS, [STATIC, MAIN], PLANNERS)
        bars(axis, table, title)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    collisions.tick_params(labelbottom=False)
    missed.set_yticks([0, 1])
    bars(
        policy,
        counts,
        "(c) Violations per 1,024 scenarios",
        0,
        colors=[PAPER_BLUE_DARK],
    )
    policy.set_xlabel("highD Diffusion Planner")
    legend(fig, collisions)
    save(fig, CONFORMAL, "mechanism_and_policy_ordering")


def conformal():
    directional_margin()
    factual = pd.read_csv(CONFORMAL / "factual_accuracy.csv").query("stratum == '全集'")
    assert factual[factual.method == MAIN].windows.sum() == 38511
    grouped(
        CONFORMAL,
        "factual_accuracy_4domain",
        [
            (title, comparison(factual, "method", metric, METHODS, [STATIC, MAIN]))
            for title, metric in [
                ("(a) Test ADE (m)", "ade"),
                ("(b) Test FDE (m)", "fde"),
            ]
        ],
    )
    marginal_jsd()
    validation = pd.read_csv(CONFORMAL / "validation.csv")
    selected = validation[validation.method == MAIN]
    grouped(
        CONFORMAL,
        "horizon_sensitivity_4domain",
        [
            (
                title,
                comparison(
                    selected,
                    "horizon_s",
                    metric,
                    ["1.0 s", "1.6 s", "2.0 s"],
                    [1.0, 1.6, 2.0],
                ),
            )
            for title, metric in [
                ("(a) Neutral triggers", "neutral"),
                ("(b) Scripted triggers", "script"),
                ("(c) Related responses", "responses"),
                ("(d) Early responses", "early"),
            ]
        ],
        counts=True,
    )
    mechanism_ordering()


def style():
    test = pd.read_csv(STYLE / "benchmark_a_4domain.csv")
    levels = ["既有规则基座", "变分因果风格编码器加原物理基座"]
    grouped(
        STYLE,
        "benchmark_a_fidelity_4domain",
        [
            (title, comparison(test, "variant", metric, EXECUTORS, levels))
            for title, metric in [
                ("(a) Test ADE at 2 s (m)", "ade_2s"),
                ("(b) Test FDE at 2 s (m)", "fde_2s"),
                ("(c) Test ADE at 4 s (m)", "ade_4s"),
                ("(d) Test FDE at 4 s (m)", "fde_4s"),
            ]
        ],
    )
    audit = pd.read_csv(STYLE / "observability_audit_4domain.csv")
    grouped(
        STYLE,
        "observability_contraction_4domain",
        [
            (
                title,
                audit[audit.group == group]
                .set_index("domain")
                .loc[DOMAINS, ["prior_sigma", "sigma"]]
                .rename(
                    columns={
                        "prior_sigma": "Social prior SD",
                        "sigma": "Social posterior SD",
                    }
                ),
            )
            for title, group in [
                ("(a) No social evidence", "e_soc==0"),
                ("(b) Observed social interaction", "e_soc>0"),
            ]
        ],
        sharey=True,
    )
    seams = pd.read_csv(STYLE / "benchmark_b_seams_4domain.csv")
    seams["domain"] = seams.domain + "\n" + seams.planner
    methods = [
        "路线 Frenet 定向共形移交加既有规则基座",
        "路线 Frenet 定向共形移交加变分因果风格编码器",
    ]
    grouped(
        STYLE,
        "benchmark_b_seams_4domain",
        [
            (title, comparison(seams, "method", metric, EXECUTORS, methods, PLANNERS))
            for title, metric in [
                ("(a) Acceleration change (m/s²)", "mean_da_switch"),
                ("(b) Steering or yaw change", "mean_dsteer_or_yaw_switch"),
            ]
        ],
        horizontal=True,
        sharey=True,
    )


if __name__ == "__main__":
    conformal()
    style()
