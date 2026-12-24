"""Val gating criteria, archived factual context and matched ADS outcomes."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ads.comparison.protocol import DOMAINS
from hierarchical_world_model.comparison import paired_validation as val
from tools.figure_paths import research_figure_directory, save_research_figure
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BG_NEUTRAL,
    PAPER_BLUE_DARK,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    manuscript_pyplot,
)

TABLES = val.ROOT / "dataset_comparison"
FIGURES = research_figure_directory(TABLES)
BLUE = PAPER_BLUE_DARK
ORANGE = PAPER_ORANGE_DARK
GATE_LABELS = {
    "Emp": "Empirical-Error Selective\nHandover (16-Pair Baseline)",
    "Single": "Single-Branch\nUnpaired Control",
    "Paired-Nom": "Zero-Error Nominal\nPaired Control",
    "Paired-Emp": "Step-Wise Coupled\nCounterfactual Selective\nHandover",
}


def validation():
    tables = []
    checks = []
    for domain in DOMAINS:
        folder = val.folder(domain)
        val.register(domain)
        rule = val.chosen(domain)
        frame = pd.read_csv(folder / "validation.csv")
        assert tuple(frame.arm) == val.ARMS and frame.prefix_equal.all()
        audit = pd.read_csv(folder / "enumeration.csv").iloc[1:]
        assert (audit.audited == audit.decisions).all() and audit.audited.min() > 0
        checks.append(audit)
        frame["votes"] = rule.votes
        frame["delta"] = rule.delta
        frame["baseline"] = rule.baseline
        frame["panel"] = "Val"
        tables.append(frame)
    data = pd.concat(tables, ignore_index=True)
    assert data[data.arm == "Emp"].windows.sum() == 121
    pd.concat(checks).to_csv(TABLES / "paired_enumeration.csv", index=False)
    old = pd.read_csv(TABLES / "response_factual.csv").query(
        "script==0 and mode in ['R','A','Route-IDM','Det','Emp']"
    )
    old = old[["domain", "mode", "windows", "ade", "handovers", "npc"]].rename(
        columns={"mode": "arm", "ade": "ade_m", "npc": "actors", "handovers": "neutral"}
    )
    old["panel"] = "archived_factual_Test"
    assert len(old) == 20
    pd.concat([data, old]).to_csv(TABLES / "paired_validation.csv", index=False)
    print(
        data[
            [
                "domain",
                "arm",
                "neutral",
                "spatial_added",
                "spatial",
                "ade_m",
                "max_switch_error_m",
                "wall_ratio",
                "promote",
            ]
        ].to_string(index=False)
    )
    plot_validation(data)


def matrix(ax, frame, title, color, *, percent=False, limit=None):
    """Show nonnegative metrics on a continuous scale, hatching missing observations."""
    values = np.ma.masked_invalid(frame.to_numpy(float))
    upper = limit or values.filled(0).max() or 1.0
    palette = LinearSegmentedColormap.from_list("scale", [PAPER_BG_NEUTRAL, color])
    image = ax.imshow(
        values, aspect="auto", vmin=0, vmax=upper, cmap=palette, interpolation="nearest"
    )
    for row, column in np.argwhere(np.ma.getmaskarray(values)):
        missing = Rectangle(
            (column - 0.5, row - 0.5), 1, 1, facecolor="white", edgecolor=PAPER_MUTED,
            linewidth=0, hatch="///", rasterized=True, label="No observations",
        )
        ax.add_patch(missing)
        if not ax.figure.legends:
            legend = ax.figure.legend(handles=[missing], loc="outside lower center")
            legend.legend_handles[0].set_rasterized(True)
    ax.set_xticks(range(len(frame.columns)), frame.columns)
    ax.set_yticks(range(len(frame)), frame.index)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=4)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", weight="bold", pad=9)
    colorbar = ax.figure.colorbar(
        image, ax=ax, pad=0.03, ticks=MaxNLocator(nbins=4),
        format=PercentFormatter(1) if percent else None,
    )
    colorbar.outline.set_visible(False)


def plot_validation(data):
    plt = manuscript_pyplot()
    for name, label, color in [
        ("wall_ratio", "Mean wall time per window relative to the 16-pair baseline", ORANGE),
        ("neutral", "Neighbour handovers without stimulation", BLUE),
    ]:
        tab = data.pivot(index="domain", columns="arm", values=name).loc[
            list(DOMAINS), list(val.ARMS)
        ]
        fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_WIDTH, 2.9), layout="constrained")
        matrix(ax, tab.rename(columns=GATE_LABELS), label, color)
        save_research_figure(fig, FIGURES / f"paired_{name}.png")
        plt.close(fig)


def mechanism():
    from ads.comparison import paired_batch_audit as audit
    from ads.comparison import paired_mechanism as experiment

    rows = []
    timing = []
    rosters = {}
    for group, (domain, planner) in experiment.panel.GROUPS.items():
        folder = val.folder(domain) / planner
        files = sorted(folder.glob("[0-9]*.csv"))
        batches = [pd.read_csv(f, dtype=audit.TYPES) for f in files]
        data = pd.concat(batches, ignore_index=True)
        assert len(data) == data.instance.nunique() == data.root.nunique() == 1024
        _, roster = experiment.inputs(group)
        assert set(zip(data.instance, data.root, strict=True)) == set(
            zip(roster.index, roster.root, strict=True)
        )
        if domain in rosters:
            assert set(data.root) == rosters[domain]
        rosters[domain] = set(data.root)
        for name in val.ARMS:
            if name != "Emp":
                events = pd.concat(
                    [
                        audit.timing(b, name).assign(batch=int(f.stem))
                        for b, f in zip(batches, files, strict=True)
                    ],
                    ignore_index=True,
                )
                timing.append(events.assign(domain=domain, planner=planner))

            def col(field, arm=name, data=data):
                return data[arm + "_" + field]

            valid = col("world_valid_prefix")
            a, b = data.Emp_violation, col("violation")
            matched = valid & data.Emp_world_valid_prefix
            same = (
                col("prefix_match")
                if name != "Emp"
                else pd.Series(True, index=data.index)
            )
            changed = (
                col("split_at").notna()
                if name != "Emp"
                else pd.Series(False, index=data.index)
            )
            rows.append(
                dict(
                    domain=domain,
                    planner=planner,
                    arm=name,
                    roots=len(data),
                    physical_steps=col("physical_steps").sum(),
                    invalid=(~valid).sum(),
                    emp_archive_differences=(~data.Emp_archive_match).sum(),
                    violations=b.sum(),
                    valid_failures=(b & valid).sum(),
                    collisions=col("collision").sum(),
                    offroad=col("offroad").sum(),
                    switched=col("handovers").gt(0).sum(),
                    handovers=col("handovers").sum(),
                    different_gate=changed.sum(),
                    prefix_mismatch=(~same).sum(),
                    no_preceding_batch_exit=events.earlier_or_no_exit.sum()
                    if name != "Emp"
                    else 0,
                    paired_valid=matched.sum(),
                    emp_only=(matched & a & ~b).sum(),
                    arm_only=(matched & ~a & b).sum(),
                    prefix_matched_emp_only=(same & matched & a & ~b).sum(),
                    prefix_matched_arm_only=(same & matched & ~a & b).sum(),
                    **{
                        k: int(col("batch_" + k).sum()) if name != "Emp" else 0
                        for k in ["decisions", "preexisting", "anomalies"]
                    },
                )
            )
        data.to_csv(folder / "pairs.csv.gz", index=False)
    report = pd.DataFrame(rows)
    pd.concat(timing).to_csv(TABLES / "paired_prefix.csv.gz", index=False)
    report.to_csv(TABLES / "paired_mechanism.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    validation()
    mechanism()
