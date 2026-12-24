"""从冻结的四域移交与接管汇总表绘制六张研究图。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from tools.figure_paths import save_research_figure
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
    manuscript_pyplot,
    style_axes,
)

DOMAINS = ("highD", "exiD", "rounD", "inD")
ALPHA_SEL = {"highD": 1, "exiD": 5, "rounD": 1, "inD": 1}

RESULTS = Path("results/hierarchical_world_model")
CMP = RESULTS / "dataset_comparison/handover_deepening"
FIG_DIR = Path("figures/hierarchical_world_model/dataset_comparison/handover_deepening")

# Shared low-saturation blue / orange academic palette
BLUE_DARK = PAPER_BLUE_DARK
BLUE_MID = PAPER_BLUE_MID
BLUE_LIGHT = PAPER_BLUE_LIGHT
ORANGE_DARK = PAPER_ORANGE_DARK
ORANGE_MID = PAPER_ORANGE_MID
ORANGE_LIGHT = PAPER_ORANGE_LIGHT
NEUTRAL_MID = PAPER_MUTED

EXPECTED_FIGURES = (
    "convergence_curves.png",
    "coverage_and_cascade.png",
    "external_npc_comparison.png",
    "pillar1_realism_matrix.png",
    "pillar3_stimulus_monotonicity.png",
    "pillar4_ranking_consistency.png",
)

# Display-label mappings (exact Chinese CSV keys -> clean English full academic names)
RULE_ZH = "既有规则基座"
FINAL_ZH = "M2-Final（融合深化移交与风格接管）"
FINAL_H1_ZH = "M2-Final（单跳对照 H_hop=1）"
M2A_STYLE_ZH = "M2-A（充分收敛变分因果风格编码器）"
BC_ZH = "BC-NPC（抗漂移闭环行为克隆）"
DIFF_ZH = "Diffusion-NPC（严格因果局部滚动扩散）"
REPLAY_ZH = "全程参考轨迹跟踪"
AUTO_ZH = "全程自主背景交通"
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
            label=name,
        )
    ax.set_xticks(positions, labels)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_ylabel(ylabel)
    style_axes(ax, axis="y")


def fig_m2a_convergence(out_dir):
    pl = manuscript_pyplot()
    fig, axes = pl.subplots(
        2, 4, figsize=(IEEE_DOUBLE_WIDTH, 4.2)
    )
    fig.subplots_adjust(left=.097, right=.985, top=.83, bottom=.136, wspace=.385, hspace=.29)
    for col, domain in enumerate(DOMAINS):
        for i, (kind, validation) in enumerate(
            (("predictor", "es_crps"), ("style", "val_total"))
        ):
            data = pd.read_csv(
                RESULTS / domain / f"handover_deepening/convergence/{kind}_curve.csv"
            )
            ax = axes[i, col]
            ax.plot(data.epoch, data.train_loss, color=BLUE_DARK, label="Training loss")
            ax.plot(
                data.epoch, data[validation], color=ORANGE_DARK, label="Held-out score"
            )
            best = data.loc[data.is_best, "epoch"].iloc[-1]
            ax.axvline(best, ls="--", color=NEUTRAL_MID, lw=1, label="Selected epoch")
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(domain, weight="bold")
            if col == 0:
                ax.set_ylabel(
                    "Predictor loss / CRPS" if i == 0 else "Style encoder loss"
                )
            style_axes(ax, axis="y")
            ax.locator_params(nbins=4)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), ncols=3, loc="outside upper center"
    )
    fig.supxlabel("Epoch", fontsize=9.5)
    return _save(fig, out_dir, 0)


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
    fig = pl.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.1), layout="constrained")
    first, second = fig.subfigures(2, 1)
    axes = first.subplots(1, 2)
    for ax, (field, final, title, ylabel) in zip(
        axes,
        [
            ("margin_m", "margin_m", "(a) Directional margin", "Margin (m)"),
            ("directional", "directional", "(b) Adjacent-lane triggers", "Count"),
        ],
        strict=True,
    ):
        _bars(
            ax,
            [initial[f"stage8_{field}"], initial[f"m2a_{field}"], model[final]],
            DOMAINS,
            ["Initial calibration", "Converged predictor", "Ours"],
            [ORANGE_LIGHT, BLUE_LIGHT, BLUE_DARK],
            title,
            ylabel,
        )
    first.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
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
    axes = second.subplots(1, 2)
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
            "Count",
        )
    second.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4
    )
    return _save(fig, out_dir, 1)


def fig_m2c_external_npc(out_dir):
    pl = manuscript_pyplot()
    fixed = pd.read_csv(CMP / "external_npc/benchmark_a.csv")
    bc = pd.read_csv(CMP / "external_npc/benchmark_b_bc.csv").set_index(
        "group", verify_integrity=True
    )
    world = pd.read_csv(CMP / "integrated/benchmark_b.csv")
    full = world[world.method == FINAL_ZH].set_index("group", verify_integrity=True)
    fig = pl.figure(figsize=(IEEE_DOUBLE_WIDTH, 5.85), layout="constrained")
    first, second = fig.subfigures(2, 1)
    axes = first.subplots(1, 2)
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
    first.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4
    )
    axes = second.subplots(1, 2, sharey=True)
    for ax, (fields, title) in zip(
        axes,
        [
            (["ego_collisions"], "(c) Ego collisions"),
            (
                ["npc_npc_collisions", "background_invalid"],
                "(d) Background collisions + invalids",
            ),
        ],
        strict=True,
    ):
        for i, (source, label, color) in enumerate(
            [(bc, "Behavior cloning", ORANGE_LIGHT), (full, "Ours", BLUE_DARK)]
        ):
            vals = source.loc[list(GROUPS), fields].sum(axis=1, min_count=len(fields))
            ax.barh(
                np.arange(5) + (i - 0.5) * 0.37,
                vals,
                height=0.35,
                color=color,
                label=label,
            )
        ax.set_yticks(np.arange(5), [s.replace(" ", "\n", 1) for s in LABELS])
        ax.set_ylim(4.5, -0.5)
        ax.set_title(title, weight="bold", loc="left", fontsize=9.2)
        ax.set_xlabel("Count per 1,024 scenarios")
        style_axes(ax, axis="x")
    second.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2
    )
    return _save(fig, out_dir, 2)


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
        1, 2, figsize=(IEEE_DOUBLE_WIDTH, 6.8), layout="constrained"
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
        if table.dropna().shape[0] != len(data):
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
            else ["highD CaRL", "highD Diffusion", "exiD", "rounD", "inD"]
        )
        labels = [
            f"{domains[i // step]} · {names[m]}" if i % step == 0 else names[m]
            for i, (_, m) in enumerate(keys)
        ]
        ax.set_yticks(range(len(keys)), labels, fontsize=8.3)
        ax.set_xticks(
            range(len(fields)),
            ["Speed", "Accel.", "Jerk", "Headway", "1 / TTC", "Mean"],
            rotation=65,
            ha="right",
            fontsize=8.5,
        )
        for pos in range(step, len(table), step):
            ax.axhline(pos - 0.5, color="white", lw=2.1)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, weight="bold", loc="left")
    fig.colorbar(
        im,
        ax=axes,
        location="bottom",
        pad=0.035,
        aspect=40,
        label="Jensen–Shannon divergence (bits)   ·   Blank = not evaluated",
    )
    return _save(fig, out_dir, 3)


def fig_m2d_pillar3_monotonicity(out_dir):
    pl = manuscript_pyplot()
    data = pd.read_csv(CMP / "four_pillars/pillar3_stepped_monotonicity.csv")
    fig, axes = pl.subplots(
        2, 4, figsize=(IEEE_DOUBLE_WIDTH, 4.6), layout="constrained", sharey=True
    )
    for row, (kind, unit) in enumerate(
        [("brake", "Braking (m/s²)"), ("lateral_cutin", "Cut-in offset (m)")]
    ):
        for col, domain in enumerate(DOMAINS):
            ax = axes[row, col]
            part = data[(data.domain == domain) & (data.stimulus_type == kind)]
            for mode, label, color, ls, marker, hop in [
                (REPLAY_ZH, "Reference", NEUTRAL_MID, ":", "o", 1),
                (LITSIM_ZH, "LitSim-style", ORANGE_DARK, "-", "s", 1),
                (FINAL_H1_ZH, "Ours (one-hop ablation)", BLUE_LIGHT, "-.", "^", 1),
                (FINAL_ZH, "Ours (1-hop)", BLUE_DARK, "-", "D", 1),
                (FINAL_ZH, "Ours (2-hop)", ORANGE_MID, "--", "v", 2),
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
                    ms=3.2,
                    lw=1.25,
                    label=label,
                )
            if row == 0:
                ax.set_title(domain, weight="bold")
            if not col:
                ax.set_ylabel("Triggered scenes (%)")
            ax.set(ylim=(-3, 103), yticks=[0, 25, 50, 75, 100], xlabel=unit)
            ax.set_xticks([0, 3, 6] if row == 0 else [0, 0.8, 1.6])
            style_axes(ax, axis="y")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    return _save(fig, out_dir, 4)


def fig_m2d_pillar4_ranking(out_dir):
    """One symmetric pair per comparison, with complementary rank metrics."""
    pl = manuscript_pyplot()
    ranks = pd.read_csv(CMP / "four_pillars/pillar4_ranking_consistency.csv")
    fig, axes = pl.subplots(
        2,
        2,
        figsize=(IEEE_DOUBLE_WIDTH, 5.55),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    modes = [REPLAY_ZH, AUTO_ZH, LITSIM_ZH, FINAL_ZH]
    labels = ["Replay", "Autonomous", "LitSim-style", "Ours"]
    cmap = LinearSegmentedColormap.from_list(
        "agreement",
        [ORANGE_DARK, ORANGE_LIGHT, PAPER_BG_NEUTRAL, BLUE_LIGHT, BLUE_DARK],
        N=513,
    )
    cmap.set_bad(PAPER_GRID)
    for ax, group, label in zip(axes.flat, GROUPS[1:], LABELS[1:], strict=True):
        frame = ranks[ranks.group == group].set_index(
            ["mode_a", "mode_b"], verify_integrity=True
        )
        if len(frame) != 6 or frame.checkpoints.nunique() != 1:
            raise ValueError(f"Missing world comparisons in {group}")
        values = np.full((4, 4), np.nan)
        for i, j in zip(*np.triu_indices(4, 1)):
            pair = frame.loc[modes[i], modes[j]]
            values[i, j] = pair.spearman_rho_violation
            values[j, i] = pair.kendall_tau_violation
        if not np.isfinite(values[~np.eye(4, dtype=bool)]).all():
            raise ValueError(f"Missing rank correlations in {group}")
        im = ax.imshow(
            values, cmap=cmap, aspect="auto", interpolation="nearest", vmin=-1, vmax=1
        )
        ax.set_xticks(range(4), labels, fontsize=8.5)
        ax.set_yticks(range(4), labels)
        ax.set_title(
            f"{label}  (n = {frame.checkpoints.iloc[0]})", weight="bold", loc="left"
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(
        im,
        ax=axes,
        location="bottom",
        aspect=40,
        pad=0.06,
        label="Checkpoint agreement   ·   Kendall τ below diagonal, Spearman ρ above",
    )
    return _save(fig, out_dir, 5)


def render_all(out_dir: Path = FIG_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        fig_m2a_convergence(out_dir),
        fig_m2b_coverage_and_cascade(out_dir),
        fig_m2c_external_npc(out_dir),
        fig_m2d_pillar1_matrix(out_dir),
        fig_m2d_pillar3_monotonicity(out_dir),
        fig_m2d_pillar4_ranking(out_dir),
    ]


if __name__ == "__main__":
    paths = render_all()
    for p in paths:
        print(f"RENDERED {p} ({p.stat().st_size} bytes)")
