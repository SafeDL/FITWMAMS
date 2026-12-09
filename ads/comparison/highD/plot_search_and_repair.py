"""Method Chain 3 publication figures from frozen search and repair evidence.

Renders 300 dpi PNG figures into ``figures/ads/highD/`` using genuine Times New Roman
and the repository's blue-orange academic palette, while storing plotted source
tables, captions, and quality-audit contracts under ``results/ads/highD/evaluation/figure_evidence/``.
"""

from __future__ import annotations

from tools.artifact_paths import PROJECT_ROOT

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image

from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_labeled_panels, audit_manuscript_render
from tools.plot_style import PAPER_FIGURE_DPI

ROOT = PROJECT_ROOT
OUTPUT = ROOT / "figures/ads/highD"
EVIDENCE = ROOT / "results/ads/highD/evaluation/figure_evidence"
SOURCE = EVIDENCE / "source_data"
WIDTH = 7.2
DPI = PAPER_FIGURE_DPI

INK = "#333333"
GREY = "#8C9196"
LIGHT = "#E6E6E6"
BLUE = "#4E749E"
ORANGE = "#CC7D47"
STEEL = "#34567A"

INPUTS: dict[str, str] = {}
FIGURES: dict[str, dict] = {}
CAPTIONS: dict[str, str] = {}
FONTS: dict[str, dict] = {}


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path: str | Path) -> Path:
    resolved = Path(path)
    INPUTS[str(resolved.relative_to(ROOT))] = sha(resolved)
    return resolved


def load_json(path: str | Path) -> dict:
    return json.loads(record(path).read_text())


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(record(path), low_memory=False)


def write_json(path: str | Path, value: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def save_table(name: str, frame: pd.DataFrame) -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCE / name, index=False)


def style() -> None:
    """Register genuine Times New Roman faces and apply unified rcParams."""
    font_dir = Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman"
    for path in font_dir.glob("*.TTF"):
        font_manager.fontManager.addfont(str(path))
    for name, weight, slant in [
        ("regular", "normal", "normal"),
        ("bold", "bold", "normal"),
        ("italic", "normal", "italic"),
    ]:
        prop = font_manager.FontProperties(
            family="Times New Roman", weight=weight, style=slant
        )
        path = Path(font_manager.findfont(prop, fallback_to_default=False))
        if font_manager.FontProperties(fname=path).get_name() != "Times New Roman":
            raise RuntimeError("Genuine Times New Roman is required")
        FONTS[name] = {"family": "Times New Roman", "sha256": sha(path)}
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.sf": "Times New Roman",
            "mathtext.tt": "Times New Roman",
            "mathtext.cal": "Times New Roman",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelpad": 2.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": 1.4,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": None,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "axes.formatter.useoffset": False,
        }
    )


def canvas(
    rows: int,
    columns: int,
    height: float,
    *,
    left: float = 0.095,
    right: float = 0.975,
    top: float = 0.90,
    bottom: float = 0.13,
    wspace: float = 0.42,
    hspace: float = 0.52,
):
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(WIDTH, height),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color=LIGHT, lw=0.4, alpha=0.6)
        ax.tick_params(direction="out", pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, axes


def heading(ax, letter: str):
    artist = ax.annotate(
        letter,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-29, 6),
        textcoords="offset points",
        va="bottom",
        ha="left",
        fontsize=10,
        weight="bold",
        annotation_clip=False,
    )
    artist.set_gid(f"panel-label-{letter}")
    return artist


def save_figure(fig, axes, stem: str, caption: str, *, exemptions=()) -> None:
    axes = list(np.asarray(axes).flat)
    alignment = audit_labeled_panels(fig, axes, exemptions=exemptions)
    checks = audit_manuscript_render(fig, stem)
    audits = checks["return_codes"]
    path = save_research_figure(fig, OUTPUT / f"{stem}.png", bbox_inches=None)
    with Image.open(path) as im:
        assert abs(im.info["dpi"][0] - DPI) < 0.1
        pixels = im.size
    FIGURES[stem] = {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha(path),
        "width_inches": WIDTH,
        "height_inches": float(fig.get_figheight()),
        "pixels": list(pixels),
        "dpi": DPI,
        "audits": audits,
        "alignment_verdict": alignment.get("verdict", "PASS"),
        "quality": {"alignment": alignment, "render": checks},
    }
    CAPTIONS[stem] = caption
    plt.close(fig)
    print(f"Rendered {stem} -> {path.relative_to(ROOT)}", flush=True)


def plot_equal_cost_failure_search() -> None:
    dp_report = load_json(
        ROOT / "results/ads/highD/diffusion_planner/search/comparison/report.json"
    )
    carl_report = load_json(
        ROOT / "results/ads/highD/carl/search/comparison/report.json"
    )
    dp_geom = load_json(
        ROOT
        / "results/ads/highD/diffusion_planner/search/comparison/trajectory_geometry.json"
    )
    carl_geom = load_json(
        ROOT
        / "results/ads/highD/carl/search/comparison/trajectory_geometry.json"
    )
    carl_div = load_csv(
        ROOT
        / "results/ads/highD/carl/repair/cost_matched_search/carl/comparison/behavior_coverage.csv"
    )

    fig, axes = canvas(
        2, 2, 4.35, left=0.095, right=0.975, top=0.88, bottom=0.13, wspace=0.40, hspace=0.56
    )

    yield_rows = []
    for col, (ads_key, ads_label, report, letter, ymax) in enumerate(
        [
            ("diffusion_planner", "Diffusion Planner", dp_report, "a", 880),
            ("carl", "CaRL", carl_report, "b", 640),
        ]
    ):
        ax = axes[0, col]
        heading(ax, letter)
        uniform_vals = [pair["arms"]["uniform"]["qualified"] for pair in report["pairs"]]
        allocated_vals = [
            pair["arms"]["allocated"]["qualified"] for pair in report["pairs"]
        ]
        u_mean = float(np.mean(uniform_vals))
        a_mean = float(np.mean(allocated_vals))
        x = np.arange(4)
        u_bars = [*uniform_vals, u_mean]
        a_bars = [*allocated_vals, a_mean]
        width = 0.34
        ax.bar(
            x - width / 2,
            u_bars,
            width=width,
            color=BLUE,
            alpha=0.85,
            label="Uniform subset search",
        )
        ax.bar(
            x + width / 2,
            a_bars,
            width=width,
            color=ORANGE,
            alpha=0.88,
            label="Cost-aware adaptive search",
        )
        ax.axvline(2.5, color=GREY, lw=0.65, ls=":")
        ax.set(
            xticks=x,
            xticklabels=["Rep. 1", "Rep. 2", "Rep. 3", "Mean"],
            ylabel=f"{ads_label}\nqualified failures",
            ylim=(0, ymax),
        )
        ax.grid(axis="x", visible=False)
        for idx, (uv, av) in enumerate(zip(u_bars, a_bars)):
            yield_rows.append(
                {
                    "ads": ads_key,
                    "unit": f"rep_{idx + 1}" if idx < 3 else "mean",
                    "uniform_qualified": uv,
                    "adaptive_qualified": av,
                    "difference": av - uv,
                    "relative_gain_percent": (av - uv) / uv * 100.0,
                }
            )

    save_table("equal_cost_search_yield.csv", pd.DataFrame(yield_rows))

    # Panel c: Diffusion Planner 5-scale trajectory geometric coverage
    ax_c = axes[1, 0]
    heading(ax_c, "c")
    radii = [0.25, 0.5, 1.0, 2.0, 4.0]
    x_pos = np.arange(len(radii))
    cov_rows = []
    for ads_key, geom in [("diffusion_planner", dp_geom), ("carl", carl_geom)]:
        df_cov = pd.DataFrame(geom["coverage"])
        for method in ("uniform", "allocated"):
            for r in radii:
                sub = df_cov[df_cov.method.eq(method) & np.isclose(df_cov.radius_m, r)]
                vals = sub.sort_values("repetition")["cover_representatives"].to_numpy()
                cov_rows.append(
                    {
                        "ads": ads_key,
                        "method": method,
                        "radius_m": r,
                        "rep_1": int(vals[0]),
                        "rep_2": int(vals[1]),
                        "rep_3": int(vals[2]),
                        "mean": float(vals.mean()),
                        "min": int(vals.min()),
                        "max": int(vals.max()),
                    }
                )
    df_cov_summary = pd.DataFrame(cov_rows)
    save_table("equal_cost_trajectory_coverage.csv", df_cov_summary)

    for method, color, ls, marker, label_name in [
        ("uniform", BLUE, "--", "s", "Uniform subset search"),
        ("allocated", ORANGE, "-", "o", "Cost-aware adaptive search"),
    ]:
        sub_dp = df_cov_summary[
            df_cov_summary.ads.eq("diffusion_planner")
            & df_cov_summary.method.eq(method)
        ].sort_values("radius_m")
        means = sub_dp["mean"].to_numpy()
        lows = sub_dp["min"].to_numpy()
        highs = sub_dp["max"].to_numpy()
        ax_c.fill_between(x_pos, lows, highs, color=color, alpha=.20, lw=0)
        ax_c.plot(x_pos, means, marker=marker, ls=ls, color=color, ms=4.2,
                  lw=1.35, label=label_name)
    ax_c.set(
        xticks=x_pos,
        xticklabels=["0.25", "0.5", "1.0", "2.0", "4.0"],
        xlabel="Trajectory distance radius (m)",
        ylabel="Diffusion Planner\ncoverage representatives",
        ylim=(0, 460),
    )

    # Panel d: CaRL diversity enhancement (max single-root concentration & context combinations)
    ax_d = axes[1, 1]
    heading(ax_d, "d")
    div_rows = []
    u_div = carl_div[carl_div.method.eq("uniform")].sort_values("repetition")
    a_div = carl_div[carl_div.method.eq("allocated")].sort_values("repetition")
    u_conc = (u_div["largest_root_fraction"].to_numpy() * 100.0).tolist()
    a_conc = (a_div["largest_root_fraction"].to_numpy() * 100.0).tolist()
    x_d = np.arange(4)
    u_conc_bars = [*u_conc, float(np.mean(u_conc))]
    a_conc_bars = [*a_conc, float(np.mean(a_conc))]
    width = 0.34
    ax_d.bar(
        x_d - width / 2,
        u_conc_bars,
        width=width,
        color=BLUE,
        alpha=0.85,
        label="Uniform subset search",
    )
    ax_d.bar(
        x_d + width / 2,
        a_conc_bars,
        width=width,
        color=ORANGE,
        alpha=0.88,
        label="Adaptive + root exploration",
    )
    ax_d.axvline(2.5, color=GREY, lw=0.65, ls=":")
    ax_d.set(
        xticks=x_d,
        xticklabels=["Rep. 1", "Rep. 2", "Rep. 3", "Mean"],
        xlabel="CaRL diversity repetition",
        ylabel="CaRL largest-root\nconcentration (%)",
        ylim=(0, 115),
    )
    ax_d.grid(axis="x", visible=False)
    for idx in range(4):
        div_rows.append(
            {
                "unit": f"rep_{idx + 1}" if idx < 3 else "mean",
                "uniform_largest_root_percent": u_conc_bars[idx],
                "adaptive_largest_root_percent": a_conc_bars[idx],
                "uniform_known_contexts": float(u_div["known_contexts"].iloc[idx])
                if idx < 3
                else float(u_div["known_contexts"].mean()),
                "adaptive_known_contexts": float(a_div["known_contexts"].iloc[idx])
                if idx < 3
                else float(a_div["known_contexts"].mean()),
            }
        )
    save_table("carl_root_diversity_mechanism.csv", pd.DataFrame(div_rows))

    fig.legend(
        handles=[
            Patch(facecolor=BLUE, alpha=0.85, label="Traditional uniform subset search"),
            Patch(facecolor=ORANGE, alpha=0.88, label="Cost-aware adaptive search"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=2,
    )

    save_figure(
        fig,
        axes,
        "equal_cost_failure_search",
        "Equal-cost dangerous scenario discovery and trajectory coverage across heterogeneous ADS policies. "
        "(a,b) Deduplicated qualified failure counts at the common complete-activity cost endpoint across three paired technical repetitions and their mean for Diffusion Planner (484.33 to 704.67, +45.49%) and CaRL (298.33 to 448.00, +50.17%). "
        "(c) Pre-contact trajectory geometric coverage representatives across five distance radii (0.25 to 4.0 m) for Diffusion Planner; markers denote repetition means and vertical bars span the three technical repetitions (adaptive exceeds uniform in all 15 comparisons; 1.0 m mean 134.00 to 244.33, +82.34%). "
        "(d) Maximum single-root output concentration in CaRL equal-cost search after introducing terminal unfailed-root exploration slots and root-cell logarithmic saturation decay, reducing single-root lock-in from 47.63%/100.00%/95.27% (mean 80.97%) to 25.59%/22.37%/30.24% (mean 26.07%) while increasing rule-recognized behavior-context combinations by +84.51% (23.67 to 43.67).",
    )


def plot_independent_safety_repair() -> None:
    effects = load_csv(ROOT / "results/ads/highD/evaluation/paired_effects.csv")

    fig, axes = canvas(
        2, 2, 4.65, left=0.115, right=0.975, top=0.835, bottom=0.125, wspace=0.44, hspace=0.56
    )

    subset_order = [
        ("official", "Official", GREY),
        ("baseline_subset", "S1: Baseline", BLUE),
        ("full_budget_adaptive", "S2: Full-budget", STEEL),
        ("equal_cost_adaptive", "S3: Equal-cost", ORANGE),
    ]

    count_rows = []
    for col, (ads_key, ads_label, letter, ymax) in enumerate(
        [
            ("diffusion_planner", "Diffusion Planner", "a", 150),
            ("carl", "CaRL", "b", 110),
        ]
    ):
        ax = axes[0, col]
        heading(ax, letter)
        sub_df = effects[effects.ads.eq(ads_key)]
        panels = [("tail_generated", "Long-tail\n(N = 5,000)"), ("natural_generated", "Routine\n(N = 5,000)")]
        x_base = np.arange(len(panels))
        width = 0.18
        offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

        for s_idx, (s_key, s_label, color) in enumerate(subset_order):
            collisions = []
            offroads = []
            for p_key, _ in panels:
                p_rows = sub_df[sub_df.panel.eq(p_key)]
                if s_key == "official":
                    c_val = int(p_rows[p_rows.metric.eq("collision")]["before"].iloc[0])
                    tot_val = int(
                        p_rows[p_rows.metric.eq("collision_or_offroad")]["before"].iloc[0]
                    )
                else:
                    c_val = int(
                        p_rows[
                            p_rows.metric.eq("collision")
                            & p_rows.training_subset.eq(s_key)
                        ]["after"].iloc[0]
                    )
                    tot_val = int(
                        p_rows[
                            p_rows.metric.eq("collision_or_offroad")
                            & p_rows.training_subset.eq(s_key)
                        ]["after"].iloc[0]
                    )
                o_val = max(0, tot_val - c_val)
                collisions.append(c_val)
                offroads.append(o_val)
                count_rows.append(
                    {
                        "ads": ads_key,
                        "panel": p_key,
                        "arm": s_key,
                        "collision": c_val,
                        "offroad_only": o_val,
                        "collision_or_offroad": tot_val,
                    }
                )
            pos = x_base + offsets[s_idx]
            ax.bar(
                pos,
                collisions,
                width=width * 0.92,
                color=color,
                alpha=0.90,
                label=s_label if col == 0 else None,
            )
            ax.bar(
                pos,
                offroads,
                bottom=collisions,
                width=width * 0.92,
                color=color,
                alpha=0.32,
                lw=0,
            )
        ax.set(
            xticks=x_base,
            xticklabels=[p[1] for p in panels],
            ylabel=f"{ads_label}\nviolation instances",
            ylim=(0, ymax),
        )
        ax.grid(axis="x", visible=False)

    save_table("independent_repair_event_counts.csv", pd.DataFrame(count_rows))

    # The paired-effect source table retains the confidence intervals.
    y_rows = [
        ("diffusion_planner", "baseline_subset", "DP · S1"),
        ("diffusion_planner", "full_budget_adaptive", "DP · S2"),
        ("diffusion_planner", "equal_cost_adaptive", "DP · S3"),
        ("carl", "baseline_subset", "CaRL · S1"),
        ("carl", "full_budget_adaptive", "CaRL · S2"),
        ("carl", "equal_cost_adaptive", "CaRL · S3"),
    ]

    for col, (metric_key, xlabel, letter, xlim) in enumerate(
        [
            ("collision_or_offroad", "Violation rate change (pp)", "c", (-3.1, 0.45)),
            ("collision", "Collision rate change (pp)", "d", (-3.1, 0.45)),
        ]
    ):
        ax = axes[1, col]
        heading(ax, letter)
        ax.axvline(0.0, color=GREY, lw=0.75, ls="--")
        ax.axhline(2.5, color=LIGHT, lw=0.8, ls="-")
        for y_idx, (ads_key, s_key, _) in enumerate(y_rows):
            for p_key, color, y_off in [
                ("tail_generated", ORANGE, -0.14),
                ("natural_generated", BLUE, 0.14),
            ]:
                row = effects[
                    effects.ads.eq(ads_key)
                    & effects.training_subset.eq(s_key)
                    & effects.panel.eq(p_key)
                    & effects.metric.eq(metric_key)
                ].iloc[0]
                diff = float(row["difference_pp"])
                ax.barh(y_idx + y_off, diff, height=.22, color=color, alpha=.82, lw=0, zorder=3)
        ax.set(
            yticks=np.arange(len(y_rows)),
            yticklabels=[r[2] for r in y_rows],
            xlabel=xlabel,
            xlim=xlim,
            ylim=(len(y_rows) - 0.4, -0.6),
        )

    fig.legend(
        handles=[
            Patch(facecolor=GREY, alpha=0.90, label="Official"),
            Patch(facecolor=BLUE, alpha=0.90, label="S1: Baseline subset"),
            Patch(facecolor=STEEL, alpha=0.90, label="S2: Full-budget adaptive"),
            Patch(facecolor=ORANGE, alpha=0.90, label="S3: Equal-cost adaptive"),
            Patch(facecolor=ORANGE, label="Long-tail"),
            Patch(facecolor=BLUE, label="Routine"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.988),
        ncol=3,
    )

    save_figure(
        fig,
        axes,
        "independent_safety_repair",
        "Independent closed-loop safety repair and routine retention across two heterogeneous ADS architectures and three mutually disjoint training subsets (80,000 paired simulations in total; N = 5,000 sealed long-tail instances and N = 5,000 sealed routine instances per ADS). "
        "(a,b) Instance counts of ego collision (solid bars) and non-collision off-road violation (light upper segments) for Official versus the three disjoint subset models (S1: baseline_subset, S2: full_budget_adaptive, S3: equal_cost_adaptive) in Diffusion Planner and CaRL. All six repaired models reduce both total violations and collisions on both independent panels relative to Official. "
        "(c,d) Paired rate differences (repaired minus official, percentage points) for combined violations (collision or off-road) and collisions in long-tail (orange) and routine (blue) windows. Exact marginal binomial Bonferroni two-sided 95% intervals are reported in the source table.",
    )


def main() -> None:
    style()
    plot_equal_cost_failure_search()
    plot_independent_safety_repair()

    contract = {
        "purpose": "Method Chain 3 static 300 dpi publication figures from frozen search and independent repair evidence.",
        "pdf_generated": False,
        "new_training_or_world_executions": 0,
        "export_contract": f"{DPI} dpi PNG only; genuine Times New Roman, blue-orange academic palette, external captions and source tables.",
        "plotting_source": str(Path(__file__).resolve().relative_to(ROOT)),
        "fonts": FONTS,
        "inputs_sha256": INPUTS,
        "figures": FIGURES,
        "captions": CAPTIONS,
    }
    write_json(EVIDENCE / "figure_contract.json", contract)
    print(
        json.dumps(
            {
                "figures": [info["path"] for info in FIGURES.values()],
                "font": "Times New Roman",
                "new_world_executions": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
