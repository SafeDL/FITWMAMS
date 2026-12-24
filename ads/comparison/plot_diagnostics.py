"""Paired test figures from the original denominators and the new replay ledgers."""

import numpy as np
import pandas as pd

from ads.comparison.protocol import ADS, TABLES
from tools.figure_paths import save_research_figure
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    IEEE_SINGLE_WIDTH,
    PAPER_BG_NEUTRAL,
    PAPER_BLUE_DARK,
    PAPER_GRID,
    PAPER_MUTED,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)

BLUE, ORANGE = REAL_COLOR, GENERATED_COLOR
DOMAINS = ["highD", "exiD", "rounD", "inD"]
MODELS = [
    ("highD", "carl"),
    ("highD", "diffusion_planner"),
    ("exiD", "carl"),
    ("rounD", "flow_planner"),
    ("inD", "vector_planner"),
]
NAMES = ["highD\nCaRL", "highD\nDP", "exiD\nCaRL", "rounD\nFlow", "inD\nVector"]
DP = ADS / "highD/safety/mechanism/diffusion_planner/continuation"


def save(fig, name):
    save_research_figure(
        fig, TABLES / (name + ".png"), facecolor="white", bbox_inches="tight"
    )


def rates(ax, labels, values, names):
    x = np.arange(len(labels))
    for v, name, c, offset in zip(
        values, names, (BLUE, ORANGE), (-0.2, 0.2), strict=True
    ):
        ax.bar(x + offset, v, 0.37, label=name, color=c)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08 * max(map(max, values)))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handlelength=1.1)
    style_axes(ax, grid=True, axis="y")


def prior():
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.65))
    fig.subplots_adjust(wspace=0.28, hspace=0.84)
    src = (
        pd.read_csv(TABLES / "source_denominators.csv").set_index("domain").loc[DOMAINS]
    )
    gen = (
        pd.read_csv(TABLES / "generated_denominators.csv")
        .query("batch=='mechanism'")
        .set_index("domain")
        .loc[DOMAINS]
    )
    data = pd.read_csv(TABLES / "generated_panel_failure_enrichment.csv")
    p = data.pivot(
        index=["dataset", "ads"], columns="panel", values="rate_percent"
    ).loc[MODELS]
    rates(
        axes[0, 0],
        DOMAINS,
        [100 * src.tail_retained / src["tail"], 100 * gen.roots / gen.attempts],
        ["Retained / source tail", "Admitted / proposals"],
    )
    rates(
        axes[0, 1], NAMES, [p.natural_generated, p.tail_generated], ["Natural", "Tail"]
    )
    axes[0, 0].set_title(
        "(a)  Source retention and mechanism admission (%)", loc="left"
    )
    axes[0, 1].set_title("(b)  Base violations (%) · 5,000 roots per prior", loc="left")
    pairs = pd.read_csv(
        "results/normalizing_flow/highD/knot_comparison/paired_tracks.csv.gz"
    )
    assert pairs.origin.nunique() == 1 and pairs.instance.nunique() == 4
    for ax, arm, title in zip(
        axes[1],
        ["latent", "physical"],
        ["(c)  Flow perturbation", "(d)  Matched physical perturbation"],
    ):
        d = pairs[pairs.arm == arm]
        fail = d[d.violation]
        final = fail[fail.frame == fail.frame.max()].set_index("slot")
        slot = (
            ((final.x - final.at[0, "x"]) ** 2 + (final.y - final.at[0, "y"]) ** 2)
            .drop(0)
            .idxmin()
        )
        for violation, color, label in [
            (False, BLUE, "Safe"),
            (True, ORANGE, "Violation"),
        ]:
            df = d[d.violation == violation]
            ego = df[df.slot == 0].set_index("frame")
            actor = df[df.slot == slot].set_index("frame")
            gap = actor.x - ego.x
            ax.plot(gap.index * 0.04, gap, color=color, label=label)
        ax.axhline(0, lw=0.6, color=".4", ls=":")
        ax.set(xlabel="Time (s)", ylabel="NPC − ego position (m)", xlim=(0, 6))
        ax.set_title(title, loc="left")
        style_axes(ax, grid=True, axis="y")
    axes[1, 0].legend(loc="best", ncol=2)
    axes[1, 1].legend(loc="best", ncol=2)
    save(fig, "risk_to_diagnosis")
    plt.close(fig)


def braking_data():
    slots = pd.read_csv(DP / "rear_slots.csv.gz")
    chosen = slots.query(
        "arm=='Base' and stratum=='only_Det' and det_partner"
    ).set_index(["instance", "mode"], verify_integrity=True)
    assert len(chosen) == 405 and not chosen.supported.any()
    rows = []
    for file in sorted((DP / "traces").glob("Base_*.pkl.gz")):
        for r, states, signals in pd.read_pickle(file):
            key = r["instance"], r["mode"]
            if key not in chosen.index:
                continue
            obs = chosen.loc[key]
            slot = obs.slot
            n = obs.common_stop
            speed = np.linalg.norm(states[: n + 1, :, 2:4].astype(float), axis=-1)
            assert n >= 33 and obs.ego_brake_step == 0
            separation = states[: n + 1, 0, 0] - states[: n + 1, slot, 0]
            switched = np.maximum.accumulate(signals["takeover_started"][:n, slot - 1])
            rows.append(
                pd.DataFrame(
                    {
                        "instance": key[0],
                        "mode": key[1],
                        "frame": np.arange(1, n + 1),
                        "closure": separation[0] - separation[1:],
                        "handover": switched.astype(float) * 100,
                        "speed": speed[1:, slot],
                        "ego": speed[1:, 0],
                        "acceleration": np.diff(speed[:, slot]) / 0.04,
                        "ego_acceleration": np.diff(speed[:, 0]) / 0.04,
                    }
                )
            )
    frame = pd.concat(rows, ignore_index=True)
    groups = frame.groupby(["mode", "frame"])
    summary = groups.size().rename("observed").to_frame()
    for p in (0.05, 0.50, 0.95):
        summary = summary.join(
            groups.quantile(p, numeric_only=True).add_suffix(f"_p{int(p * 100):02}")
        )
    summary["handover_pct"] = groups.handover.mean()
    assert summary.observed.unstack(0).nunique(axis=1).eq(1).all()
    summary.to_csv(DP / "rear_curves.csv")
    return summary.reset_index()


def braking():
    plt = manuscript_pyplot()
    data = braking_data()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 4.8))
    fig.subplots_adjust(hspace=0.52, wspace=0.32, top=0.82)
    fields = [
        ("closure_p50", "(a)  Change in visible separation", "Gap reduction (m)"),
        ("handover_pct", "(b)  Rear vehicle under NPC control", "Handover (%)"),
        ("speed_p50", "(c)  Rear speed", "Speed (m/s)"),
        ("acceleration_p50", "(d)  Rear braking", "Acceleration (m/s²)"),
    ]
    for ax, (field, title, unit) in zip(axes.flat, fields, strict=True):
        for mode, col, line in (
            ("Det", BLUE, "-"),
            ("Nom", "#545e69", "--"),
            ("Emp", ORANGE, "-"),
        ):
            subset = data[(data["mode"] == mode) & (data.frame <= 50)]
            ax.plot(
                subset.frame * 0.04,
                subset[field],
                color=col,
                ls=line,
                lw=1.5,
                label=mode,
                zorder=3 if mode == "Nom" else 2,
            )
        if field == "acceleration_p50":
            ax.plot(
                subset.frame * 0.04,
                subset.ego_acceleration_p50,
                ls=":",
                color=".25",
                lw=1.1,
                label="Ego (Emp)",
            )
        ax.axvspan(1.32, 2, color="#e4eaee", alpha=0.6, zorder=0)
        ax.set(xlabel="Time since ego braking (s)", ylabel=unit, xlim=(0, 2))
        ax.set_title(title, loc="left")
        style_axes(ax, grid=True, axis="y")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.99))
    fig.text(
        0.5,
        0.878,
        "135 Det-only failures  ·  0 matched recordings  ·  Shading marks declining paired coverage",
        ha="center",
        fontsize=8.5,
    )
    save(fig, "rear_response")
    plt.close(fig)


def response_matrix():
    from matplotlib.colors import LinearSegmentedColormap

    plt = manuscript_pyplot()
    fig, (ax, rates_ax) = plt.subplots(
        2,
        1,
        figsize=(IEEE_DOUBLE_WIDTH, 4.55),
        layout="constrained",
        height_ratios=(1, 2),
    )
    folder = ADS / "rounD/flow_planner/mechanism/joint"
    roots = pd.read_csv(folder / "roots.csv")
    record = (
        roots.query("emp>=0 and det>=0 and common<0").sort_values("instance").iloc[0]
    )
    rows = pd.read_csv(folder / "executions.csv.gz")
    d = rows[(rows.instance == record.instance) & (rows["repeat"] == 1)].copy()
    d["outcome"] = np.select(
        [d.direction.notna(), d.background, d.collision, d.offroad],
        ["Pass", "BG", "Hit", "Exit"],
        default="Other",
    )
    m = d.pivot(index="mode", columns="candidate", values="outcome").loc[["Emp", "Det"]]
    m.insert(0, -1, "Hit" if record.Emp_collision and record.Det_collision else "Fail")
    m.to_csv(folder / "response_example.csv", index_label="mode")
    outcomes = (
        ("Pass", BLUE, "Pass"),
        ("BG", PAPER_GRID, "Invalid background"),
        ("Hit", ORANGE, "Collision"),
        ("Exit", PAPER_MUTED, "Off-road"),
        ("Fail", PAPER_MUTED, "Violation"),
        ("Other", PAPER_MUTED, "Other"),
    )
    for key, color, label in outcomes:
        row, col = np.where(m.values == key)
        if len(row):
            ax.barh(row, 0.96, left=col - 0.48, height=0.87, color=color, label=label)
    ax.set_yticks([0, 1], ["Empirical", "Deterministic"])
    ax.set(xlim=(-0.5, len(m.columns) - 0.5), ylim=(1.5, -0.5))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    families = d[d["mode"] == "Emp"].set_index("candidate").family
    ax.set_xticks(
        np.arange(len(m.columns)),
        ["Base"] + [f"{families[c].title()}\n{c + 1}" for c in m.columns[1:]],
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.44), ncols=4)
    ax.set_title(
        f"(a)  rounD  ·  {record.instance[:10]}  ·  No common response",
        loc="left",
    )
    ax = rates_ax
    table = (
        pd.read_csv(TABLES / "joint_response.csv")
        .set_index(["domain", "ads"])
        .loc[MODELS]
    )
    rates = table[["emp_rule", "separate", "common", "no_rule"]].div(table.both, axis=0)
    cmap = LinearSegmentedColormap.from_list(
        "share", [PAPER_BG_NEUTRAL, PAPER_BLUE_DARK]
    )
    image = ax.imshow(100 * rates, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    fig.colorbar(image, ax=ax, pad=0.025, label="Share (%)")
    ax.set_xticks(
        range(4), ["Empirical pass", "Each passes", "Same rule", "Unresolved"]
    )
    ax.set_yticks(range(len(table)), [name.replace("\n", " ") for name in NAMES])
    ax.set_title("(b)  Responses among roots failing in both traffic modes", loc="left")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    save(fig, "joint_response")
    plt.close(fig)


def continuation():
    """Requires the paired highD interaction records from the original replay."""
    plt = manuscript_pyplot()
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_WIDTH, 2.85), layout="constrained")
    values = (
        pd.read_csv(DP / "interaction.csv")
        .query("stratum=='all' and arm!='Base'")
        .set_index("arm")
        .loc[["conservative", "B"]]
    )
    for j, (key, label, col) in enumerate(
        [("both_eliminated", "Removed", BLUE), ("both_added", "Added", ORANGE)]
    ):
        b = ax.bar(
            np.arange(2) + 0.39 * (j - 0.5), values[key], 0.36, label=label, color=col
        )
        ax.bar_label(b, padding=2)
    ax.set(ylim=(0, 43), ylabel="Roots in both modes")
    ax.set_xticks([0, 1], ["Original repair", "B"])
    ax.legend(loc="upper right", handlelength=1)
    ax.set_title("highD Diffusion Planner vs. Base", loc="left")
    style_axes(ax, grid=True, axis="y")
    save(fig, "continuation_violations")
    plt.close(fig)


def budget():
    from matplotlib.ticker import MaxNLocator

    from ads.comparison.search_support import ROOTS

    plt = manuscript_pyplot()
    fig, axes = plt.subplots(5, 2, figsize=(IEEE_DOUBLE_WIDTH, 8.85))
    fig.subplots_adjust(hspace=0.45, wspace=0.24, top=0.91, bottom=0.075)
    checks = pd.read_csv(TABLES / "diagnostic_checkpoints.csv").query(
        "phase=='allocation'"
    )
    parts = pd.read_csv(TABLES / "diagnostic_allocation.csv").query(
        "phase=='allocation'"
    )
    pool = pd.read_csv(TABLES / "recorded_support.csv")
    assert pool.independent_groups.sum() == 0
    arms = [
        ("fresh", "Fresh draws", BLUE, "-"),
        ("adaptive", "Original adaptive", ORANGE, "--"),
        ("reallocated", "Reallocated", "#424952", ":"),
    ]
    draws = ["initial", "fresh", "mutation"]
    for col, (domain, model) in enumerate(
        [("exiD", "CaRL"), ("rounD", "Flow Planner")]
    ):
        axes[0, col].set_title(f"{domain}   ·   {model}", fontweight="bold")
        for j, (arm, label, color, line) in enumerate(arms):
            subset = checks.query("domain == @domain and arm == @arm")
            assert subset.percent.tolist() == [25, 50, 75, 100]
            attempts = pd.read_csv(
                ROOTS[domain] / "allocation/0" / arm / "attempts.csv.gz",
                usecols=["root_id", "f_at", "q_at", "d_at"],
            )
            x = attempts.groupby("root_id").min().dropna(subset=["f_at"])
            for i, metric in enumerate("FQD"):
                ax = axes[i, col]
                paid = np.sort(x[metric.lower() + "_at"].dropna().values)
                np.testing.assert_array_equal(
                    np.searchsorted(paid, subset.steps, side="right"), subset[metric]
                )
                ax.step(
                    np.r_[0, paid, 450000] / 1000,
                    np.r_[np.arange(len(paid) + 1), len(paid)],
                    where="post",
                    label=label,
                    color=color,
                    linestyle=line,
                    lw=1.55,
                )
            fees = (
                parts.query("domain == @domain and arm == @arm")
                .groupby("source")[["steps", "F"]]
                .sum()
                .reindex(draws, fill_value=0)
            )
            assert fees.steps.sum() == 450000 and fees.F.sum() == len(x)
            for ax, values in zip(
                axes[3:, col], [fees.steps / 1000, fees.F], strict=True
            ):
                ax.bar(np.arange(3) + (j - 1) * 0.26, values, width=0.246, color=color)
                ax.set_xticks(np.arange(3), ["Initial", "Fresh", "Mutation"])
        for i, ax in enumerate(axes[:, col]):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.set_ylim(bottom=0)
            if i < 3:
                ax.set_xlim(0, 450)
                ax.set_xticks(
                    [0, 112.5, 225, 337.5, 450], ["0", "112.5", "225", "337.5", "450"]
                )
                if i == 2:
                    ax.set_xlabel("Physical steps (thousands)", labelpad=1)
            if not col:
                ax.set_ylabel(
                    [
                        "F   ·   Failures",
                        "Q   ·   Qualified",
                        "D   ·   Shared rule",
                        "Steps (thousands)",
                        "New failure roots",
                    ][i]
                )
            style_axes(ax, grid=True, axis="y")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        "One development stream per domain. No independent recorded groups available for replay.",
        ha="center",
    )
    save(fig, "diagnostic_budget")
    plt.close(fig)


if __name__ == "__main__":
    prior()
    response_matrix()
    budget()
    if (DP / "rear_slots.csv.gz").exists() and (DP / "traces").is_dir():
        braking()
    if (DP / "interaction.csv").exists():
        continuation()
