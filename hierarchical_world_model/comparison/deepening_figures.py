"""从冻结的四域移交与接管汇总表绘制四张补充图。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from tools.figure_paths import ROOT, research_figure_directory, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BG_NEUTRAL,
    PAPER_BLUE_DARK,
    PAPER_BLUE_LIGHT,
    PAPER_BLUE_MID,
    PAPER_GRID,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    PAPER_ORANGE_LIGHT,
    PAPER_ORANGE_MID,
    freeze_layout,
    manuscript_pyplot,
    style_axes,
)

DOMAINS = ("highD", "exiD", "rounD", "inD")
ALPHA_SEL = {"highD": 1, "exiD": 5, "rounD": 1, "inD": 1}

RESULTS = ROOT / "results/hierarchical_world_model"
CMP = RESULTS / "dataset_comparison/handover_deepening"
FIG_DIR = research_figure_directory(CMP)

# Shared low-saturation blue / orange academic palette
BLUE_DARK = PAPER_BLUE_DARK
BLUE_MID = PAPER_BLUE_MID
BLUE_LIGHT = PAPER_BLUE_LIGHT
ORANGE_DARK = PAPER_ORANGE_DARK
ORANGE_MID = PAPER_ORANGE_MID
ORANGE_LIGHT = PAPER_ORANGE_LIGHT
NEUTRAL_MID = PAPER_MUTED

EXPECTED_FIGURES = (
    "coverage_and_cascade.png",
    "external_npc_comparison.png",
    "pillar1_realism_matrix.png",
    "pillar3_stimulus_monotonicity.png",
)

# Display-label mappings (exact Chinese CSV keys -> clean English full academic names)
RULE_ZH = "既有规则基座"
FINAL_ZH = "M2-Final（融合深化移交与风格接管）"
FINAL_H1_ZH = "M2-Final（单跳对照 H_hop=1）"
M2A_STYLE_ZH = "M2-A（充分收敛变分因果风格编码器）"
BC_ZH = "BC-NPC（抗漂移闭环行为克隆）"
DIFF_ZH = "Diffusion-NPC（严格因果局部滚动扩散）"
REPLAY_ZH = "全程参考轨迹跟踪"
LITSIM_ZH = "类 LitSim 确定性冲突触发移交"

GROUPS = ("carl", "diffusion_planner", "exiD", "rounD", "inD")
LABELS = (
    "highD CaRL",
    "highD Diffusion Planner",
    "exiD CaRL",
    "rounD Flow-Planner",
    "inD VectorPlanner",
)


def _save(fig, out_dir, index):
    from matplotlib import pyplot as plt

    try:
        freeze_layout(fig)
        return save_research_figure(fig, out_dir / EXPECTED_FIGURES[index])
    finally:
        plt.close(fig)


def _bars(ax, rows, labels, names, colors, title, ylabel):
    positions = np.arange(len(labels))
    width = 0.8 / len(names)
    for i, (values, name, color) in enumerate(zip(rows, names, colors, strict=True)):
        if (
            len(values) != len(labels)
            or not np.isfinite(values).all()
            or np.min(values) < 0
        ):
            raise ValueError(f"Invalid values for {title}")
        ax.bar(
            positions + (i - (len(names) - 1) / 2) * width,
            values,
            width * 0.94,
            color=color,
            edgecolor=BLUE_DARK if color == BLUE_LIGHT else "none",
            linewidth=0.7 if color == BLUE_LIGHT else 0,
            linestyle="--" if color == BLUE_LIGHT else "-",
            label=name,
        )
    ax.set_xticks(positions, labels)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_ylabel(ylabel)
    style_axes(ax, axis="y")


def _bar_legend(fig, axis, **kwargs):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(labels), **kwargs)


def _split_legend(fig, axis, titles, y):
    """Separate the final series from the three sharing a comparison condition."""
    handles, labels = axis.get_legend_handles_labels()
    for part, x, title in zip(
        [slice(3), slice(3, 4)], [0.352, 0.818], titles, strict=True
    ):
        fig.legend(
            handles[part],
            labels[part],
            ncols=len(labels[part]),
            loc="center",
            bbox_to_anchor=(x, y),
            title=title,
            title_fontproperties={"weight": "bold", "size": 10.5},
            fontsize=10.5,
            columnspacing=1.1,
            handlelength=1.65,
            labelspacing=0.3,
        )


def fig_m2b_coverage_and_cascade(out_dir):
    pl = manuscript_pyplot()
    comp = pd.read_csv(CMP / "convergence/conformal_coverage_comparison.csv")
    coverage = pd.read_csv(CMP / "integrated/coverage.csv")
    coverage = coverage[
        (coverage.split == "test")
        & (coverage.stratum == "overall")
        & (coverage.method == "M2-Final（B2+B3）")
    ]
    keys = list(ALPHA_SEL.items())
    initial, model = [
        t.set_index(["domain", "alpha_pct"], verify_integrity=True).loc[keys]
        for t in (comp, coverage)
    ]
    if not initial.parallel.equals(model.parallel) or not initial.pairs.equals(
        model.pairs
    ):
        raise ValueError(
            "Coverage comparisons require the same per-domain denominators"
        )
    fig, (axes, bottom) = pl.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.5))
    fig.subplots_adjust(
        left=0.093, right=0.983, bottom=0.168, top=0.94, wspace=0.255, hspace=0.58
    )
    for ax, (field, title, ylabel) in zip(
        axes,
        [
            ("margin_m", "(a) Directional margin", "Mean margin (m)"),
            ("directional", "(b) Adjacent-lane alerts", "Flagged pairs"),
        ],
        strict=True,
    ):
        _bars(
            ax,
            [initial[f"stage8_{field}"], initial[f"m2a_{field}"], model[field]],
            DOMAINS,
            ["Initial calibration", "Converged predictor", "Ours"],
            [ORANGE_LIGHT, BLUE_LIGHT, BLUE_DARK],
            title,
            ylabel,
        )
    axes[1].set_xticks(
        np.arange(len(DOMAINS)),
        [f"{d}\n(n = {n:,})" for d, n in zip(DOMAINS, model.parallel, strict=True)],
    )
    # The highD and exiD counts occupy less than 4% of the rounD scale.
    for bars in axes[1].containers:
        axes[1].bar_label(
            bars,
            labels=[str(int(n)) if n <= 5 else "" for n in bars.datavalues],
            padding=2,
            fontsize=10,
        )
    _bar_legend(fig, axes[0], loc="center", bbox_to_anchor=(0.52, 0.545), fontsize=10.5)
    cascade = pd.read_csv(CMP / "upgrades/cascade_summary.csv")
    world = pd.read_csv(CMP / "integrated/benchmark_b.csv")
    rows = [
        cascade[cascade.method.str.startswith(f"H_hop={depth}")]
        for depth in (1, 2, "∞")
    ]
    rows.append(world[world.method == FINAL_ZH])
    variants = [
        t.set_index("group", verify_integrity=True).loc[["exiD", "rounD", "inD"]]
        for t in rows
    ]
    if not all(v.scenarios.eq(1024).all() for v in variants):
        raise ValueError("Expected 1,024 scenes per domain and traffic model")
    axes = bottom
    for ax, (field, title) in zip(
        axes,
        [
            ("npc_npc_collisions", "(c) Background collisions"),
            ("background_invalid", "(d) Invalid backgrounds"),
        ],
        strict=True,
    ):
        _bars(
            ax,
            [v[field] for v in variants],
            DOMAINS[1:],
            ["One hop", "Two hops", "Unbounded", "Ours"],
            [ORANGE_DARK, ORANGE_LIGHT, BLUE_LIGHT, BLUE_DARK],
            title,
            "Scenes per 1,024",
        )
    _split_legend(
        fig,
        axes[0],
        ("Fixed predictor and calibration", "Full model with two hops"),
        0.061,
    )
    return _save(fig, out_dir, 0)


def fig_m2c_external_npc(out_dir):
    pl = manuscript_pyplot()
    fixed = pd.read_csv(CMP / "external_npc/benchmark_a.csv")
    bc = pd.read_csv(CMP / "external_npc/benchmark_b_bc.csv").set_index(
        "group", verify_integrity=True
    )
    world = pd.read_csv(CMP / "integrated/benchmark_b.csv")
    full = world[world.method == FINAL_ZH].set_index("group", verify_integrity=True)
    fig = pl.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.7))
    grid = fig.add_gridspec(
        2,
        6,
        height_ratios=[0.9, 1.1],
        hspace=0.32,
        wspace=1.02,
        left=0.156,
        right=0.985,
        top=0.90,
        bottom=0.146,
    )
    axes = [fig.add_subplot(grid[0, j : j + 3]) for j in (0, 3)]
    for ax, (key, title, unit, scale) in zip(
        axes,
        [
            ("ade_4s", "(a) Displacement after handover", "4 s ADE (m)", 1),
            (
                "collision_rate",
                "(b) Collisions after handover",
                "Collision rate (%)",
                100,
            ),
        ],
        strict=True,
    ):
        values = fixed.pivot(index="variant", columns="domain", values=key)
        rows = (
            values.loc[[RULE_ZH, BC_ZH, DIFF_ZH, FINAL_ZH], list(DOMAINS)].to_numpy()
            * scale
        )
        _bars(
            ax,
            rows,
            DOMAINS,
            ["Population baseline", "Behavior cloning", "Rolling diffusion", "Ours"],
            [BLUE_LIGHT, ORANGE_LIGHT, ORANGE_DARK, BLUE_DARK],
            title,
            unit,
        )
    _bar_legend(fig, axes[0], loc="upper center")
    left = fig.add_subplot(grid[1, :2])
    axes = [left, *(fig.add_subplot(grid[1, j : j + 2], sharey=left) for j in (2, 4))]
    for ax, (field, title) in zip(
        axes,
        [
            ("ego_collisions", "(c) Ego collisions"),
            ("npc_npc_collisions", "(d) NPC–NPC collisions"),
            ("background_invalid", "(e) Invalid backgrounds"),
        ],
        strict=True,
    ):
        for i, (source, label, color) in enumerate(
            [(bc, "Behavior cloning", ORANGE_LIGHT), (full, "Ours", BLUE_DARK)]
        ):
            vals = source.loc[list(GROUPS), field]
            if not np.isfinite(vals).all() or (vals < 0).any():
                raise ValueError(f"Invalid counts for {field}")
            ax.barh(
                np.arange(5) + (i - 0.5) * 0.37,
                vals,
                height=0.35,
                color=color,
                label=label,
            )
        ax.set_yticks(np.arange(5), [s.replace(" ", "\n", 1) for s in LABELS])
        ax.set_ylim(4.5, -0.5)
        ax.tick_params(labelleft=ax is left)
        ax.set_title(title, weight="bold", loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        style_axes(ax, axis="x")
    axes[1].set_xlabel("Count per 1,024 scenarios")
    _bar_legend(fig, axes[0], loc="lower center")
    return _save(fig, out_dir, 1)


def fig_m2d_pillar1_matrix(out_dir):
    pl = manuscript_pyplot()
    fields = [
        "jsd_speed",
        "jsd_acceleration",
        "jsd_jerk",
        "jsd_time_headway",
        "jsd_inverse_ttc",
        "mean_jsd_5d",
    ]
    names = {
        RULE_ZH: "Population",
        M2A_STYLE_ZH: "Style only",
        FINAL_ZH: "Ours",
        BC_ZH: "Cloning",
        DIFF_ZH: "Diffusion",
    }
    cmap = LinearSegmentedColormap.from_list(
        "distance", [PAPER_BG_NEUTRAL, BLUE_LIGHT, BLUE_MID, BLUE_DARK]
    )
    fig, axes = pl.subplots(
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 6.15), layout="constrained"
    )
    for ax, (name, key, order, title) in zip(
        axes,
        [
            ("benchmark_a", "domain", DOMAINS, "(a) Forced handover"),
            ("post_handover", "group", GROUPS, "(b) Closed-loop handover"),
        ],
        strict=True,
    ):
        data = pd.read_csv(CMP / f"four_pillars/pillar1_{name}_realism.csv")
        keys = [
            (d, m)
            for d in order
            for m in names
            if not (key == "group" and m == M2A_STYLE_ZH)
        ]
        table = data.set_index([key, "method"], verify_integrity=True)[fields].reindex(
            keys
        )
        if table.notna().all(axis=1).sum() != len(data):
            raise ValueError(f"Incomplete realism metrics: {name}")
        im = ax.imshow(
            table.to_numpy(),
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
            vmin=0,
            vmax=0.5,
        )
        step = len(table) // len(order)
        domains = (
            DOMAINS
            if key == "domain"
            else ["highD\nCaRL", "highD\nDiffusion\nPlanner", "exiD", "rounD", "inD"]
        )
        labels = [names[m] for _, m in keys]
        ax.set_yticks(range(len(keys)), labels)
        for tick in ax.get_yticklabels():
            if tick.get_text() == "Ours":
                tick.set_weight("bold")
                tick.set_color(BLUE_DARK)
        ax.set_xticks(
            range(len(fields)),
            ["Speed", "Accel.", "Jerk", "Headway", "1 / TTC", "Mean"],
            rotation=68,
            ha="right",
            va="center",
            rotation_mode="anchor",
        )
        ax.tick_params(length=0)
        ax.tick_params(axis="x", pad=6)
        for i, domain in enumerate(domains):
            center = i * step + (step - 1) / 2
            ax.annotate(
                domain,
                xy=(0, center),
                xycoords=ax.get_yaxis_transform(),
                xytext=(-54, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                weight="bold",
                fontsize=9.5,
            )
        missing = table.isna().all(axis=1).to_numpy()
        for row in np.flatnonzero(missing):
            ax.add_patch(
                Rectangle(
                    (-0.5, row - 0.5),
                    len(fields),
                    1,
                    fc="white",
                    ec=PAPER_GRID,
                    hatch="////",
                    lw=0,
                )
            )
        for pos in range(step, len(table), step):
            ax.axhline(pos - 0.5, color="white", lw=2.1)
        ax.axvline(len(fields) - 1.5, color="white", lw=2.1)
        ax.spines[:].set_visible(False)
        ax.set_title(title, weight="bold", loc="left")
    cb = fig.colorbar(
        im,
        ax=axes,
        location="bottom",
        pad=0.035,
        aspect=40,
        label="Jensen–Shannon divergence (bits)   ·   Hatching = not evaluated",
    )
    cb.outline.set_visible(False)
    return _save(fig, out_dir, 2)


def fig_m2d_pillar3_monotonicity(out_dir):
    pl = manuscript_pyplot()
    data = pd.read_csv(CMP / "four_pillars/pillar3_stepped_monotonicity.csv")
    # In the observed probes both variants have the same first-hop response
    # at every input level. Assert equality before displaying one shared trace.
    rates = data.pivot(
        index=["domain", "stimulus_type", "level"],
        columns="mode",
        values="handover_rate_hop1",
    )
    if not rates[FINAL_H1_ZH].equals(rates[FINAL_ZH]):
        raise ValueError(
            "One-hop ablation and full model need separate first-hop traces"
        )
    if not data.scenarios.eq(64).all():
        raise ValueError("Each stimulus requires 64 scenarios")
    observed = data[["handover_rate_hop1", "handover_rate_hop2"]].to_numpy()
    if not np.isfinite(observed).all() or observed.min() < 0 or observed.max() > 1:
        raise ValueError("Expected handover rates in [0, 1]")
    upper = np.ceil(observed.max() * 5) * 20

    fig, axes = pl.subplots(2, 4, figsize=(IEEE_DOUBLE_WIDTH, 4.8), sharey=True)
    fig.subplots_adjust(
        left=0.089, right=0.985, top=0.932, bottom=0.239, wspace=0.147, hspace=0.59
    )
    for row, (kind, unit) in enumerate(
        [("brake", "Braking (m/s²)"), ("lateral_cutin", "Lateral input (m)")]
    ):
        for col, domain in enumerate(DOMAINS):
            ax = axes[row, col]
            part = data[(data.domain == domain) & (data.stimulus_type == kind)]
            for mode, label, color, ls, marker, hop in [
                (REPLAY_ZH, "Tracking", NEUTRAL_MID, ":", "o", 1),
                (LITSIM_ZH, "LitSim-style", ORANGE_DARK, "--", "s", 1),
                (FINAL_ZH, "Ours", BLUE_DARK, "-", "D", 1),
                (FINAL_ZH, "Ours", BLUE_MID, "-.", "v", 2),
            ]:
                rows = part[part["mode"] == mode].sort_values("level", key=abs)
                if len(rows) != 5:
                    raise ValueError(
                        f"Expected five stimulus levels in {domain} for {mode}"
                    )
                ax.plot(
                    rows.level.abs(),
                    100 * rows[f"handover_rate_hop{hop}"],
                    color=color,
                    ls=ls,
                    marker=marker,
                    ms=6.2 if hop == 2 else 3.7,
                    markerfacecolor="none" if hop == 2 else color,
                    lw=1.65 if mode == FINAL_ZH else 1.3,
                    label=label,
                )
            if row == 0:
                ax.set_title(f"{domain}  (n = 64)", weight="bold")
            if not col:
                ax.set_ylabel("Handover rate (%)")
            ax.set(
                ylim=(-5, upper + 5), yticks=np.arange(0, upper + 1, 20), xlabel=unit
            )
            ax.set_xticks([0, 3, 6] if row == 0 else [0, 0.8, 1.6])
            style_axes(ax, axis="y")
    _split_legend(
        fig,
        axes[0, 0],
        ("Direct response (first hop)", "Propagation (second hop)"),
        0.067,
    )
    return _save(fig, out_dir, 3)


def render_all(out_dir: Path = FIG_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        fig_m2b_coverage_and_cascade(out_dir),
        fig_m2c_external_npc(out_dir),
        fig_m2d_pillar1_matrix(out_dir),
        fig_m2d_pillar3_monotonicity(out_dir),
    ]


if __name__ == "__main__":
    paths = render_all()
    for p in paths:
        print(f"RENDERED {p} ({p.stat().st_size} bytes)")
