"""Conditional reachability and M1 comparisons from frozen source tables."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from ads.comparison.protocol import DOMAINS
from ads.comparison.quota_knots import DRAWS, STARTS, read_draws
from ads.comparison.quota_scale import OUTPUT
from process_dataset.shared.risk_bands import BANDS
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
    manuscript_pyplot,
    style_axes,
)

plt = manuscript_pyplot()
BLUE = PAPER_BLUE_DARK
ORANGE = PAPER_ORANGE_DARK
NAMES = {
    "carl": "CaRL",
    "diffusion_planner": "Diffusion Planner",
    "flow_planner": "Flow-Planner",
    "vector_planner": "VectorPlanner",
}
BAND_LABELS = ["B1", "B2", "B3", "Extrapolation", "Beyond support"]
PROFILES = ("3:2:1", "2:2:2", "1:2:3")
COLS = [("free", "3:2:1")] + [(m, p) for m in ("empirical", "evt") for p in PROFILES]
LABELS = ["Free"] + [
    f"{'Ours' if m == 'evt' else 'Empirical'}\n{p}" for m, p in COLS[1:]
]


def conditional():
    result = []
    for d in DOMAINS:
        frame = read_draws(d)
        for method in ("evt", "empirical"):
            labels = frame[method]
            counts = (
                frame[labels.isin(BANDS[:3])]
                .groupby("origin")[method]
                .nunique()
                .reindex(range(STARTS), fill_value=0)
            )
            result.append(
                dict(
                    domain=d,
                    method=method,
                    starts=STARTS,
                    draws=len(frame),
                    proposals=frame.proposal.max() + 1,
                    admitted=frame.admitted.sum(),
                    admission_rate=frame.admitted.mean(),
                    physics_steps=frame.steps.sum(),
                    generation_s=frame.wall_s.sum(),
                    **{b: labels.eq(b).sum() for b in (*BANDS, "rejected")},
                    **{
                        b + "_starts": frame.loc[labels.eq(b), "origin"].nunique()
                        for b in BANDS[:3]
                    },
                    zero=counts.eq(0).sum(),
                    one=counts.eq(1).sum(),
                    two=counts.eq(2).sum(),
                    three=counts.eq(3).sum(),
                    crossed=counts.ge(2).sum(),
                    rate=counts.ge(2).mean(),
                )
            )
    data = pd.DataFrame(result)
    data.to_csv(OUTPUT / "conditional_knots.csv", index=False)
    return data


def draw_conditionals(data):
    """Show all fixed starts, including those with no admissible realization."""
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_WIDTH, 4.1), layout="constrained")
    order = pd.MultiIndex.from_product([DOMAINS, ["empirical", "evt"]])
    rows = data.set_index(["domain", "method"], verify_integrity=True).loc[order]
    counts = rows[["zero", "one", "two", "three"]]
    if not (
        counts.sum(axis=1).eq(STARTS).all()
        and (counts.two + counts.three).eq(rows.crossed).all()
    ):
        raise ValueError("Fixed-start counts must partition the full population")
    y = np.arange(len(rows)) + np.repeat(np.arange(len(DOMAINS)) * 0.35, 2)
    left = np.zeros(len(y))
    for col, color, label in zip(
        counts.columns,
        [PAPER_GRID, PAPER_ORANGE_LIGHT, PAPER_BLUE_MID, BLUE],
        ["None", "One", "Two", "Three"],
        strict=True,
    ):
        ax.barh(
            y,
            counts[col],
            left=left,
            height=0.79,
            label=label,
            color=color,
            edgecolor="white",
            lw=0.6,
        )
        left += counts[col].to_numpy()
    ax.set_yticks(
        y, [f"{d}   ·   {'Ours' if m == 'evt' else 'Empirical'}" for d, m in order]
    )
    ax.invert_yaxis()
    ax.set(
        xlim=(0, STARTS),
        xticks=np.linspace(0, STARTS, 9),
        xlabel=f"Fixed initial states ({DRAWS} draws per state)",
    )
    ax.legend(
        title="Observed-support risk bands reached",
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    style_axes(ax, grid=False)
    return fig


def _profile(values, ylabel, bands, names, ratios, baseline):
    """Within-dataset rate comparisons keep empty bands distinct from zeros."""
    fig, axes = plt.subplots(
        3, 1, figsize=(IEEE_DOUBLE_WIDTH, 7.1), sharex=True, layout="constrained"
    )
    top, *axes = axes
    ratios = ratios.loc[values[0].index]
    count = len(ratios.columns)
    x = np.arange(len(ratios))
    for i, name in enumerate(ratios):
        v = ratios[name].to_numpy()
        top.bar(
            x + (i - (count - 1) / 2) * 0.34,
            v,
            width=0.32 if count == 2 else 0.55,
            color=(BLUE, ORANGE)[i],
            label=name,
        )
    top.axhline(1, color=PAPER_MUTED, linestyle="--", lw=0.85)
    top.set_ylabel(f"Risk ratio (B3 / {baseline})")
    top.set_ylim(0, ratios.to_numpy().max() * 1.30)
    top.legend(loc="upper center", ncols=count)
    style_axes(top, grid=False)
    colors = [PAPER_BLUE_LIGHT, PAPER_BLUE_MID, BLUE, PAPER_ORANGE_LIGHT, ORANGE]
    if len(bands) == 4:
        colors = [PAPER_GRID, PAPER_BLUE_LIGHT, PAPER_BLUE_MID, BLUE]
    for ax, table, label in zip(axes, values, ylabel, strict=True):
        x = np.arange(len(table))
        width = 0.84 / len(bands)
        for i, (band, name) in enumerate(zip(bands, names, strict=True)):
            pos = x + (i - (len(bands) - 1) / 2) * width
            v = table[band].to_numpy()
            ax.bar(pos, v, width * 0.93, color=colors[i], label=name)
            for xx in pos[~np.isfinite(v)]:
                ax.text(
                    xx,
                    0.025,
                    "×",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    color=PAPER_MUTED,
                )
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
        style_axes(ax, axis="y")
    axes[-1].set_xticks(x, [f"{d}\n{NAMES[p]}" for d, p in table.index])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(names),
    )
    if any(t.isna().to_numpy().any() for t in values):
        fig.supxlabel(
            "×   No observations in the risk band", fontsize=8.8, color=PAPER_MUTED
        )
    return fig


def _bands(spectrum=False):
    path = "quota_full_spectrum.csv" if spectrum else "quota_band_decomposition.csv"
    data = pd.read_csv(OUTPUT / path)
    bands = ("B0_natural", "B1_tail", "B2", "B3") if spectrum else BANDS
    names = ["Natural B0", "Tail B1", "B2", "B3"] if spectrum else BAND_LABELS
    outcomes = ("composite", "collision") if spectrum else ("collision", "offroad")
    labels = (
        ("Violations (%)", "Collisions (%)")
        if spectrum
        else ("Collisions (%)", "Off-road (%)")
    )
    tables = [
        data[data.outcome.eq(key)]
        .pivot(index=["domain", "planner"], columns="band", values="site_std_pct")
        .reindex(columns=bands)
        for key in outcomes
    ]
    baseline = "B0" if spectrum else "B1"
    ratios = data[data.band.eq("B3")].pivot(
        index=["domain", "planner"], columns="outcome", values=f"std_vs_{baseline}_rr"
    )[["composite", "collision"]]
    ratios.columns = ["Composite violation", "Collision"]
    return _profile(tables, labels, bands, names, ratios, baseline)


def _quota_comparison(data, metrics):
    fig, axes = plt.subplots(
        2, 1, figsize=(IEEE_DOUBLE_WIDTH, 6.35), layout="constrained"
    )
    panels = []
    for key, label in metrics:
        frame = data.pivot(
            index=["size", "domain", "planner"],
            columns=["method", "profile"],
            values=key,
        ).loc[:, COLS]
        if not np.isfinite(frame.values).all():
            raise ValueError(f"Incomplete quota data for {key}")
        if key.startswith("equal_"):
            # Absolute counts combine different budget sizes and failure base rates.
            reference = frame[("free", "3:2:1")]
            if not reference.gt(0).all():
                raise ValueError(f"Free sampling has a zero denominator for {key}")
            frame = frame.div(reference, axis=0)
        panels.append((key, label, frame))
    # Use one symmetric scale for both equal-cost outcomes.
    spread = max(np.abs(f.values - 1).max() for k, _, f in panels if k != "mean_risk")
    limit = max(0.1, np.ceil(10 * spread) / 10)
    for ax, (key, label, frame) in zip(axes, panels, strict=True):
        if key != "mean_risk":
            cm = LinearSegmentedColormap.from_list(
                "ratio", [ORANGE, PAPER_BG_NEUTRAL, BLUE], N=513
            )
            bounds = (1 - limit, 1 + limit)
        else:
            cm = LinearSegmentedColormap.from_list(
                "rate", [PAPER_BG_NEUTRAL, PAPER_BLUE_LIGHT, BLUE]
            )
            bounds = (
                frame.values.min(),
                frame.values.max(),
            )
        image = ax.imshow(
            frame.values,
            cmap=cm,
            vmin=bounds[0],
            vmax=bounds[1],
            interpolation="nearest",
            aspect="auto",
        )
        ax.set_xticks(range(len(COLS)), LABELS)
        ax.set_yticks(
            range(len(frame)), [f"{d} {NAMES[p]}  ·  {n:,}" for n, d, p in frame.index]
        )
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for y in np.flatnonzero(np.diff(frame.index.get_level_values("size"))):
            ax.axhline(y + 0.5, color="white", lw=1.8)
        for x in (0.5, 3.5):
            ax.axvline(x, color="white", lw=1.8)
        ax.set_title(label, weight="bold", loc="left")
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.035)
    return fig


def figures():
    knots = OUTPUT / "conditional_knots.csv"
    yield (
        "conditional_knots",
        draw_conditionals(pd.read_csv(knots) if knots.exists() else conditional()),
    )
    yield "quota_site_collision", _bands()
    yield "quota_full_spectrum", _bands(spectrum=True)
    data = pd.read_csv(OUTPUT / "quota_bands.csv")
    tables = [
        data.pivot(index=["domain", "planner"], columns="band", values=k).reindex(
            columns=BANDS
        )
        for k in ("violation_pct", "qualified_pct")
    ]
    yield (
        "quota_bands",
        _profile(
            tables,
            ("Violations (%)", "Avoidable failures (%)"),
            BANDS,
            BAND_LABELS,
            data.loc[data.band.eq("B3")]
            .set_index(["domain", "planner"], verify_integrity=True)[["vs_B1_rr"]]
            .rename(columns={"vs_B1_rr": "Composite violation"}),
            "B1",
        ),
    )
    data = pd.read_csv(OUTPUT / "quota_comparison.csv")
    yield (
        "quota_delivery",
        _quota_comparison(
            data,
            [
                ("mean_risk", "(a) Mean reference risk"),
                ("vs_free_rr", "(b) Violation rate relative to free sampling (×)"),
            ],
        ),
    )
    yield (
        "quota_yield",
        _quota_comparison(
            data,
            [
                (
                    "equal_failures",
                    "(a) Failures relative to free sampling at equal cost (×)",
                ),
                (
                    "equal_qualified",
                    "(b) Avoidable failures relative to free sampling at equal cost (×)",
                ),
            ],
        ),
    )


def main():
    for name, fig in figures():
        save_research_figure(fig, OUTPUT / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
