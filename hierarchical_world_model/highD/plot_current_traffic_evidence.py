"""Rebuild the current traffic-world evidence as IEEE-sized, 300 dpi PNGs.

Read-only rendering: no policy construction, integration, fitting or publication.
The temporary PDFs are geometry-audit inputs, not manuscript deliverables.
All plotted tables, source hashes, captions and QA stay beside the experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, transforms
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_labeled_panels, audit_manuscript_render

DATA = ROOT / "results/hierarchical_world_model/highD/evidence/regression"
CORRECTED = DATA / "maneuver_completion"
EVIDENCE = ROOT / "results/hierarchical_world_model/highD/evidence/figures"
OUTPUT = ROOT / "figures/hierarchical_world_model/highD"
SOURCE = EVIDENCE / "source_data"
WIDTH, DPI, DT, SEED = 7.2, 300, 0.04, 20261015
INK, GREY, LIGHT = "#333333", "#777777", "#E6E6E6"
BLUE, ORANGE, TEAL, PURPLE = "#4C78A8", "#F58518", "#777777", "#999999"
OLD, REAL = "#999999", BLUE
MODE = ["tracker", "history_full", "history_autonomous"]
LABEL = {
    "tracker": "Reference tracking",
    "history_full": "Full model",
    "history_autonomous": "Always autonomous",
}
COLOR = {"tracker": GREY, "history_full": ORANGE, "history_autonomous": BLUE}
LINE = {
    "tracker": (0, (4, 2)),
    "history_full": "-",
    "history_autonomous": (0, (5, 1.4, 1.1, 1.4)),
}
MARKER = {"tracker": "s", "history_full": "o", "history_autonomous": "^"}
INPUTS, FIGURES, CAPTIONS, FONTS = {}, {}, {}, {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def record(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return path


def load_json(path):
    return json.loads(record(path).read_text())


def load_csv(path):
    return pd.read_csv(record(path), low_memory=False)


def load_npz(path):
    with np.load(record(path), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def table(name, frame):
    SOURCE.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCE / name, index=False)


def style():
    # Match the risk-construction validation figures exactly; reject a silent serif substitute.
    for path in (Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman").glob(
        "*.TTF"
    ):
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
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "legend.handlelength": 2.4,
            "legend.columnspacing": 1.4,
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
            "xtick.major.size": 3,
            "ytick.major.size": 3,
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
    rows,
    columns,
    height,
    *,
    top=0.90,
    bottom=0.13,
    wspace=0.48,
    hspace=0.48,
    height_ratios=None,
):
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(WIDTH, height),
        squeeze=False,
        gridspec_kw={"height_ratios": height_ratios},
    )
    fig.subplots_adjust(
        left=0.085, right=0.97, top=top, bottom=bottom, wspace=wspace, hspace=hspace
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color=LIGHT, lw=0.4, alpha=0.6)
        ax.tick_params(pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    return fig, axes


def heading(ax, letter, title):
    # Point offsets keep panel-label anchors aligned across unequal row heights.
    t = ax.annotate(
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
    t.set_gid(f"panel-label-{letter}")
    return t


def method_handles():
    return [
        Line2D(
            [], [], color=COLOR[m], ls=LINE[m], marker=MARKER[m], ms=4, label=LABEL[m]
        )
        for m in MODE
    ]


def footer(fig, text):
    # Protocol and interpretation belong to the external caption.
    return None


def ci_mean(frame, value, *, event="event_id", cluster="recording"):
    """Technical repeats -> physical event means -> recording cluster resampling."""
    x = frame.groupby([cluster, event], sort=True)[value].mean()
    recs = np.unique(x.index.get_level_values(cluster))
    center = float(x.mean())
    if len(recs) < 3:
        return center, None
    arrays = [x.xs(r, level=cluster).to_numpy() for r in recs]
    rng = np.random.default_rng(20261112)
    means = np.array(
        [
            np.concatenate([arrays[i] for i in ids]).mean()
            for ids in rng.integers(len(recs), size=(2000, len(recs)))
        ]
    )
    return center, np.quantile(means, [0.025, 0.975])


def save(fig, axes, stem, category, caption, *, exemptions=()):
    axes = list(np.asarray(axes).flat)
    alignment = audit_labeled_panels(fig, axes, exemptions=exemptions)
    checks = audit_manuscript_render(fig, stem)
    audits = checks["return_codes"]
    path = save_research_figure(
        fig, OUTPUT / category / f"{stem}.png", bbox_inches=None
    )
    with Image.open(path) as im:
        assert abs(im.info["dpi"][0] - DPI) < 0.1
        pixels = im.size
    FIGURES[stem] = {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha(path),
        "width_inches": WIDTH,
        "height_inches": float(fig.get_figheight()),
        "pixels": pixels,
        "dpi": DPI,
        "audits": audits,
        "alignment_verdict": alignment.get("verdict", "see JSON"),
        "quality": {"alignment": alignment, "render": checks},
    }
    CAPTIONS[stem] = caption
    plt.close(fig)
    print(f"Rendered {stem}", flush=True)


def long_traffic():
    folder = DATA / "road/analysis"
    summary = load_json(CORRECTED / "road_corrected_paired_summary.json")
    rec = load_csv(CORRECTED / "road_corrected_recording_metrics.csv")
    win = load_csv(folder / "window_jsd_plot_data.csv")
    old, new = summary["recording_equal_means"]
    fig, a = canvas(2, 2, 4.3, top=0.86, bottom=0.13, hspace=0.60, wspace=0.53)
    heading(a[0, 0], "a", "Completed lane changes")
    rate_values = np.array(
        [
            [
                old["real_complete_per_1000_vehicle_km"],
                old["real_initial_continuation_per_1000_vehicle_km"],
            ],
            [
                old["model_complete_per_1000_vehicle_km"],
                old["model_initial_continuation_per_1000_vehicle_km"],
            ],
            [
                new["model_complete_per_1000_vehicle_km"],
                new["model_initial_continuation_per_1000_vehicle_km"],
            ],
        ]
    )
    x = np.arange(3)
    a[0, 0].bar(
        x,
        rate_values[:, 0],
        color=[REAL, OLD, ORANGE],
        width=0.54,
        label="Observable initiation",
    )
    a[0, 0].bar(
        x,
        rate_values[:, 1],
        bottom=rate_values[:, 0],
        color=[REAL, OLD, ORANGE],
        alpha=0.28,
        lw=0,
        width=0.54,
        label="Entry continuation",
    )
    a[0, 0].set(
        xticks=x,
        xticklabels=["Observed\nhighD", "Original\npolicy", "History\ninitialized"],
        ylabel="Changes / 1,000 vehicle-km",
        ylim=(0, 250),
    )
    a[0, 0].grid(False)
    for xx, total in zip(x, rate_values.sum(1)):
        a[0, 0].text(xx, total + 9, f"{total:.1f}", ha="center", fontsize=8)
    a[0, 0].legend(
        handles=[
            Patch(facecolor=GREY, label="Initiated"),
            Patch(facecolor=GREY, alpha=0.28, label="Continued at entry"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.03, 1.0),
        fontsize=7,
    )
    heading(a[0, 1], "b", "Paired policy effect")
    effects = []
    for y, (key, label) in enumerate(
        [
            ("model_complete_per_1000_vehicle_km", "Initiation"),
            ("model_initial_continuation_per_1000_vehicle_km", "Continuation"),
            ("model_completed_per_1000_vehicle_km", "Total"),
        ]
    ):
        item = summary["paired_effects"][key]
        value, interval = (
            item["difference_new_minus_frozen"],
            item["ci95_recording_cluster"],
        )
        a[0, 1].barh(y, value, height=0.49, color=ORANGE)
        effects.append(
            dict(metric=label, mean=value, low=interval[0], high=interval[1])
        )
    a[0, 1].axvline(0, color=GREY, lw=0.7, ls="--")
    a[0, 1].set(
        yticks=range(3),
        yticklabels=["Initiation", "Continuation", "Total"],
        xlabel="Rate change / 1,000 vehicle-km",
        ylim=(2.6, -0.6),
        xlim=(-12, 110),
    )
    # Curves average repetitions and direction within each recording first.
    curves = (
        win.groupby(["version", "recording", "window_start_s"])[
            ["jsd_speed", "jsd_headway"]
        ]
        .mean()
        .reset_index()
    )
    band_rows = []
    for ax, metric, letter, title in [
        (a[1, 0], "jsd_speed", "c", "Speed distribution drift"),
        (a[1, 1], "jsd_headway", "d", "Headway distribution drift"),
    ]:
        heading(ax, letter, title)
        upper_limit = 0
        for version, color, ls in [
            ("frozen", OLD, "--"),
            ("observed_maneuver_initialization", ORANGE, "-"),
        ]:
            pivot = curves[curves.version.eq(version)].pivot(
                index="recording", columns="window_start_s", values=metric
            )
            vals = pivot.to_numpy()
            draws = np.random.default_rng(20261112).integers(
                len(vals), size=(2000, len(vals))
            )
            interval = np.quantile(vals[draws].mean(1), [0.025, 0.975], axis=0)
            upper_limit = max(upper_limit, interval.max())
            center = vals.mean(0)
            time = pivot.columns.to_numpy() + 5
            ax.fill_between(time, *interval, color=color, alpha=0.12, lw=0)
            ax.plot(
                time,
                center,
                color=color,
                ls=ls,
                lw=1.5,
                label="Original policy"
                if version == "frozen"
                else "History initialized",
            )
            band_rows.extend(
                dict(metric=metric, version=version, time_s=t, mean=m, low=l, high=h)
                for t, m, l, h in zip(time, center, *interval)
            )
        ax.set(
            xlabel="Time (s)",
            ylabel="Speed JSD" if metric == "jsd_speed" else "Headway JSD",
            xlim=(0, 120),
            ylim=(0, upper_limit * 1.12),
            xticks=[0, 30, 60, 90, 120],
        )
    fig.legend(
        handles=[
            Line2D([], [], color=OLD, ls="--", label="Original policy"),
            Line2D([], [], color=ORANGE, label="History initialized"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.57, 0.982),
        ncol=2,
    )
    footer(
        fig,
        "Test · 9 recordings · 288 runs/policy · 120 s/run · Recording-equal means and recording-cluster 95% CI",
    )
    table("road_paired_rate_effects.csv", pd.DataFrame(effects))
    table("road_jsd_time_curves.csv", pd.DataFrame(band_rows))
    table("road_recording_equal_metrics.csv", rec)
    table("road_safety_and_exposure.csv", pd.DataFrame(summary["run_totals"]))
    table(
        "road_lane_change_rate_decomposition.csv",
        pd.DataFrame(
            [
                dict(
                    series=name,
                    observable_initiation_per_1000_vehicle_km=v[0],
                    entry_continuation_per_1000_vehicle_km=v[1],
                    total_per_1000_vehicle_km=v.sum(),
                )
                for name, v in zip(
                    ["Observed highD", "Original policy", "History initialized"],
                    rate_values,
                )
            ]
        ),
    )
    save(
        fig,
        a,
        "long_horizon_natural_traffic",
        "supporting_diagnostics/long_horizon",
        "Long-horizon autonomous traffic. (a) Recording-equal completed lane-change rates, separated into observable initiation and continuation at entry. (b) Mean change from the original policy to history initialization, paired within nine recordings. Source tables report recording-level values and 95% recording-cluster bootstrap intervals (2,000 resamples). (c,d) Mean speed and headway JSD in matched 10 s windows; shading uses the same cluster bootstrap. Both directions and 16 technical repeats are averaged within recording. Each policy has 288 runs of 120 s at 25 Hz. Bins and overflow mass are unchanged. Initiation remains below observed traffic, and speed drift does not improve. This evaluates the autonomous layer rather than continuous diffusion-reference regeneration.",
    )


def factual():
    f = load_csv(CORRECTED / "factual_corrected_event_runs.csv")
    detail = load_csv(CORRECTED / "event_labels.csv")
    detail = detail[detail.split.eq("test")]
    summary = load_json(CORRECTED / "factual_corrected_summary.json")
    groups = [
        ("legacy_window", "cached_diffusion_DDIM20_zero", "Legacy\nreference"),
        ("new_short", "log", "Short\nlog"),
        ("new_short", "diffusion", "Short\ndiffusion"),
        ("new_long_log", "log", "Long\nlog"),
    ]
    fig, a = canvas(2, 2, 4.7, top=0.88, bottom=0.12, hspace=0.85, wspace=0.47)
    heading(a[0, 0], "a", "Factual execution error")
    heading(a[0, 1], "b", "Source-evaluable maneuver completion")
    src = []
    for k, (scope, ref, name) in enumerate(groups):
        for j, m in enumerate(MODE):
            item = next(
                r
                for r in summary
                if r["scope"] == scope and r["reference"] == ref and r["mode"] == m
            )
            xx = k + (j - 1) * 0.20
            ade = item["ade_m"]
            a[0, 0].bar(xx, ade, color=COLOR[m], width=0.18)
            a[0, 0].annotate(
                f"{ade:.2f}", (xx, ade), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=6, rotation=90,
                gid="necessary-ade-value",
            )
            data = f[
                f.scope.eq(scope)
                & f.reference.eq(ref)
                & f["mode"].eq(m)
                & f.completion_evaluable.eq(True)
            ]
            mean, interval = ci_mean(data, "completed")
            cross = detail[
                detail.scope.eq(scope) & detail.reference.eq(ref) & detail["mode"].eq(m)
            ]
            cross = cross[cross.completion_evaluable.eq(True)]
            crossed, _ = ci_mean(cross, "new_crossed_expected")
            a[0, 1].bar(
                xx, crossed * 100, width=0.18, facecolor="none",
                edgecolor=COLOR[m], linewidth=0.65,
            )
            a[0, 1].bar(xx, mean * 100, width=0.13, color=COLOR[m])
            src.append(
                dict(
                    scope=scope,
                    reference=ref,
                    mode=m,
                    ade_m=item["ade_m"],
                    ade_low=item["ade_cluster_ci95"][0],
                    ade_high=item["ade_cluster_ci95"][1],
                    completion_percent=mean * 100,
                    completion_low=None if interval is None else interval[0] * 100,
                    completion_high=None if interval is None else interval[1] * 100,
                    events=item["events"],
                    completion_events=item["completion_events"],
                    completed_runs=item["completed_runs"],
                    completion_runs=item["completion_runs"],
                    crossed_percent=crossed * 100,
                )
            )
    a[0, 0].set(ylabel="NPC ADE (m)", ylim=(0, 4.4))
    a[0, 0].grid(axis="x", visible=False)
    a[0, 1].set(
        ylabel="Maneuver preservation (%)", ylim=(-5, 112), yticks=[0, 25, 50, 75, 100]
    )
    a[0, 1].legend(
        handles=[
            Patch(facecolor="none", edgecolor=INK, label="Crossed"),
            Patch(facecolor=INK, label="Settled"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=7,
    )
    for ax in a[0]:
        ax.set(xticks=range(4), xticklabels=[g[2] for g in groups], xlim=(-0.5, 3.5))
        ax.tick_params(axis="x", labelsize=6.7)
    fig.legend(
        handles=[Patch(facecolor=COLOR[m], label=LABEL[m]) for m in MODE],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.987),
        ncol=3,
    )
    fig.text(
        0.54,
        0.932,
        "Test · true future position knots are supplied · labels: all events / completion-evaluable events",
        ha="center",
        fontsize=7.1,
        color=GREY,
    )
    # Fixed diagnostic: first event ID for which log completes and diffusion does not.
    pivot = (
        f[f.scope.eq("new_short") & f["mode"].eq("history_full")]
        .groupby(["event_id", "reference"])
        .completed.mean()
        .unstack()
    )
    case = sorted(pivot.index[(pivot.log == 1) & (pivot.diffusion == 0)])[0]
    inv = load_csv(DATA / "factual/cohort/test/event_inventory.csv")
    row = inv[inv.event_id.eq(case) & inv.window_type.eq("short")].iloc[0]
    actor = int(row.actor)
    source = load_npz(DATA / "factual/cohort/test/short" / f"{case}.npz")
    truth = source["agent_states"][24:, actor]
    times = np.arange(150) * DT
    y0 = truth[0, 1]
    heading(a[1, 0], "c", "Same-window maneuver: lateral position")
    heading(a[1, 1], "d", "Same-window maneuver: lateral velocity")
    curves = []
    for ax, component, ylabel in [
        (a[1, 0], 1, "Lateral displacement (m)"),
        (a[1, 1], 3, "Lateral velocity (m/s)"),
    ]:
        offset = y0 if component == 1 else 0
        ax.plot(
            times,
            truth[:, component] - offset,
            color=REAL,
            lw=1.2,
            label="Observed highD",
        )
        for ref, color, ls, name in [
            ("log", TEAL, "--", "Full: log reference"),
            ("diffusion", ORANGE, "-", "Full: diffusion reference"),
        ]:
            tr = load_npz(
                DATA
                / "factual/short/runs/history_full"
                / ref
                / str(SEED)
                / f"{case}.npz"
            )
            state = np.concatenate([tr["initial_states"][None], tr["states"]])
            ax.plot(
                times,
                state[:, actor, component] - offset,
                color=color,
                ls=ls,
                lw=1.55,
                label=name,
            )
            if component == 1:
                curves.extend(
                    dict(
                        event_id=case,
                        reference=ref,
                        time_s=t,
                        observed_y_m=yy - y0,
                        executed_y_m=z - y0,
                        reference_y_m=rp - y0,
                        observed_vy_mps=vy,
                        executed_vy_mps=vz,
                    )
                    for t, yy, z, rp, vy, vz in zip(
                        times,
                        truth[:, 1],
                        state[:, actor, 1],
                        np.r_[
                            tr["initial_states"][actor, 1],
                            tr["reference_positions"][:, actor - 1, 1],
                        ],
                        truth[:, 3],
                        state[:, actor, 3],
                    )
                )
                if ref == "diffusion":
                    pos = np.r_[
                        tr["initial_states"][actor, 1],
                        tr["reference_positions"][:, actor - 1, 1],
                    ]
                    ax.plot(
                        times,
                        pos - y0,
                        color=PURPLE,
                        ls=":",
                        lw=1,
                        label="Diffusion reference",
                    )
        for frame in [
            row.source_start_index,
            row.source_cross_index,
            row.source_end_index,
        ]:
            ax.axvline(float(frame) * DT, color=LIGHT, lw=0.8, ls=":", zorder=0)
        ax.set(xlabel="Time (s)", ylabel=ylabel, xlim=(0, 5.96), xticks=[0, 2, 4, 6])
    handles, labels = a[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.54, 0.487),
        ncol=4,
        fontsize=7.2,
        handlelength=2.0,
        columnspacing=1,
    )
    footer(
        fig,
        "Test · Event-equal means and recording-cluster 95% CI · Tracking: 1 run/event; other modes: 3 technical repeats",
    )
    table("factual_estimates.csv", pd.DataFrame(src))
    table("factual_same_window_case.csv", pd.DataFrame(curves))
    save(
        fig,
        a,
        "factual_and_maneuver_preservation",
        "natural_traffic",
        f"Factual and maneuver preservation under true future position-knot conditions. (a) Future-state NPC ADE. (b) Expected-direction lane crossing (outlined bars) and within-window settled completion (solid bars). Recording-cluster 95% intervals for ADE and settled completion are reported in the source table. Evaluation uses actual crossing lane identities, correcting early-motion source-lane inference without changing motion or settling thresholds. The legacy, short-log, short-diffusion and long-log cohorts contain 175/4, 27/27, 27/27 and 215/215 all/source-complete physical events. Short diffusion crosses 27/27 and settles 19/27; source-complete long-log execution settles 213/215. Tracking uses one realization; full and autonomous use three technical repeats, averaged within event. Legacy DDIM20 zero-noise and new DDIM50 explicit-noise protocols remain separate. (c,d) Event {case}, first by ID settling under log but not diffusion, seed 20261015; dotted lines mark observed onset, crossing and end. This is an explanatory case, not a frequency sample. Reference samples are evaluated against source observations and are not human counterfactual truth. The autonomous baseline receives no future knots.",
    )


def long_distributions():
    from hierarchical_world_model.src.npc_experiments.metrics import FEATURE_EDGES

    record(ROOT / "hierarchical_world_model/src/npc_experiments/metrics.py")
    folder = DATA / "road"
    runs = load_csv(CORRECTED / "road_corrected_runs.csv")
    assert len(runs) == 576 and runs.status.eq("complete").all()
    frames = {"speed": [], "headway": []}
    for r in runs.sort_values(
        ["version", "recording", "direction", "repeat"]
    ).itertuples():
        path = (
            folder / r.version / f"{r.recording:02d}_{r.direction}_{r.repeat:02d}.npz"
        )
        with np.load(record(path)) as z:
            for feature in frames:
                for owner in ["model", "real"] if r.version == "frozen" else ["model"]:
                    counts = z[f"{owner}_{feature}"].sum(axis=(0, 1)).astype(float)
                    assert counts.sum() > 0
                    probability = counts / counts.sum()  # includes both overflow bins
                    series = "real" if owner == "real" else r.version
                    frames[feature].append(
                        dict(
                            series=series,
                            recording=r.recording,
                            direction=r.direction,
                            repeat=r.repeat,
                            probability=probability,
                        )
                    )
    fig, a = canvas(1, 2, 2.55, top=0.81, bottom=0.23, wspace=0.36)
    rows = []
    for ax, feature, letter, title, units in zip(
        a.flat,
        frames,
        "ab",
        ["Long-horizon speed distribution", "Long-horizon headway distribution"],
        ["m/s", "s"],
    ):
        heading(ax, letter, title)
        edges = FEATURE_EDGES[feature][1:-1]
        for series, color, ls, name in [
            ("real", REAL, ":", "Observed highD"),
            ("frozen", OLD, "--", "Original policy"),
            ("observed_maneuver_initialization", ORANGE, "-", "History initialized"),
        ]:
            selected = [r for r in frames[feature] if r["series"] == series]
            recs = sorted(set(r["recording"] for r in selected))
            per_rec = np.stack(
                [
                    np.stack(
                        [r["probability"] for r in selected if r["recording"] == rec]
                    ).mean(0)
                    for rec in recs
                ]
            )
            draws = np.random.default_rng(20261112).integers(
                len(recs), size=(2000, len(recs))
            )
            mean = per_rec.mean(0)
            ci = np.quantile(per_rec[draws].mean(1), [0.025, 0.975], axis=0)
            density = mean[1:-1] / np.diff(edges)
            low, high = ci[0, 1:-1] / np.diff(edges), ci[1, 1:-1] / np.diff(edges)
            ax.fill_between(
                edges,
                np.r_[low, low[-1]],
                np.r_[high, high[-1]],
                color=color,
                alpha=0.09,
                lw=0,
                step="post",
            )
            ax.stairs(density, edges, color=color, ls=ls, lw=1.55, label=name)
            rows.extend(
                dict(
                    feature=feature,
                    series=series,
                    bin_left=l,
                    bin_right=r,
                    mean_density=d,
                    low_density=lo,
                    high_density=hi,
                    underflow_probability=mean[0],
                    overflow_probability=mean[-1],
                )
                for l, r, d, lo, hi in zip(
                    edges[:-1],
                    edges[1:],
                    density,
                    ci[0, 1:-1] / np.diff(edges),
                    ci[1, 1:-1] / np.diff(edges),
                )
            )
        ax.set(
            xlabel=f"{'Speed' if feature == 'speed' else 'Time headway'} ({units})",
            ylabel="Probability density",
            xlim=(edges[0], edges[-1]),
            ylim=(0, None),
        )
    fig.legend(
        *a[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.986),
        ncol=3,
    )
    footer(
        fig,
        "Test · 9 recordings · 288 runs/policy · 120 s/run · Mean finite-bin densities and recording-cluster 95% CI",
    )
    table("long_horizon_physical_density_curves.csv", pd.DataFrame(rows))
    save(
        fig,
        a,
        "long_horizon_traffic_distributions",
        "supporting_diagnostics/long_horizon",
        "Whole-window natural-traffic distributions. Speed and time-headway histograms use all 288 complete 120 s Test runs per policy, the fixed original physical bins and retained underflow/overflow mass. Within each run, counts are normalized including overflow; technical repeats and both directions are averaged within each of nine recordings, then recordings receive equal weight. Curves are mean finite-bin densities and shading is the 95% recording-cluster bootstrap interval (2,000 resamples). Observed highD is counted once per source condition rather than doubled across policy versions. Finite bins span 0–65 m/s and 0–10 s; their integrals can be below one because overflow remains in the denominator. This whole-window density is distinct from the mean of run-level JSD or the matched 10 s JSD curve. It evaluates the current autonomous layer only.",
    )


def source_for_response(row):
    if row.scope == "original_pressure":
        return DATA / "response/pressure/cohort/sources" / f"{row.event_id}.npz"
    return DATA / "response/qualified/cohort/sources" / f"{row.event_id}.npz"


def trace_for_response(row, mode):
    folder = (
        "response/pressure"
        if row.scope == "original_pressure"
        else "response/qualified"
    )
    return DATA / folder / "runs" / mode / str(SEED) / f"{row.event_id}.npz"


def body_geometry(states, dims, actor):
    angle = np.arctan2(states[:, :, 3], states[:, :, 2])
    hx = 0.5 * (dims[:, 0] * abs(np.cos(angle)) + dims[:, 1] * abs(np.sin(angle)))
    hy = 0.5 * (dims[:, 1] * abs(np.cos(angle)) + dims[:, 0] * abs(np.sin(angle)))
    clearance = abs(states[:, 0, 1] - states[:, actor, 1]) - hy[:, 0] - hy[:, actor]
    gap = states[:, 0, 0] - states[:, actor, 0] - hx[:, 0] - hx[:, actor]
    return np.where(clearance <= 0, gap, np.nan), clearance


def pair_end(tr):
    end = len(tr["natural_actions"])
    for prefix in ["natural_", "intervention_"]:
        hit = np.flatnonzero(
            tr[prefix + "crashed"].any(-1) | tr[prefix + "pairs"].any(axis=(-2, -1))
        )
        if len(hit):
            end = min(end, int(hit[0]))
    return end


def clip_segment(p, q, xmin, xmax, ymin, ymax):
    """Physical clipping preserves the displayed geometry in PDF audits."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    lo, hi = 0.0, 1.0
    for v, w in [
        (-d[0], p[0] - xmin),
        (d[0], xmax - p[0]),
        (-d[1], p[1] - ymin),
        (d[1], ymax - p[1]),
    ]:
        if abs(v) < 1e-12:
            if w < 0:
                return None
        elif v < 0:
            lo = max(lo, w / v)
        else:
            hi = min(hi, w / v)
    return None if lo > hi else (p + lo * d, p + hi * d)


def clip_polygon(points, bounds):
    points = list(np.asarray(points, float))
    for dim, edge, sign in [
        (0, bounds[0], 1),
        (0, bounds[1], -1),
        (1, bounds[2], 1),
        (1, bounds[3], -1),
    ]:
        output = []
        if not points:
            break
        for previous, current in zip([points[-1]] + points[:-1], points):
            a, b = (previous[dim] - edge) * sign >= 0, (current[dim] - edge) * sign >= 0
            if a != b:
                t = (edge - previous[dim]) / (current[dim] - previous[dim])
                output.append(previous + t * (current - previous))
            if b:
                output.append(current)
        points = output
    return np.asarray(points)


def response_cases():
    f = load_csv(DATA / "response_event_runs_with_actual_opportunity.csv")
    f = f[
        f.scope.eq("original_pressure") & f["mode"].eq("history_full") & f.seed.eq(SEED)
    ]
    selected = []
    for group in ["braking", "cut_in", "closing_cut_in"]:
        z = f[f.group.eq(group)]
        if group != "cut_in":
            z = z[z.target_admission_s.notna()]
        selected.append(z.sort_values("event_id").iloc[0])
    fig, a = canvas(2, 3, 4.15, top=0.81, bottom=0.14, wspace=0.38, hspace=0.48)
    scenes, aa = canvas(1, 3, 1.9, top=0.70, bottom=0.28, wspace=0.27)
    curves, records, snapshots = [], [], []
    for col, (row, title) in enumerate(
        zip(selected, ["Braking", "Weak cut-in", "Closing cut-in"])
    ):
        actor = int(row.target_actor)
        source = load_npz(source_for_response(row))
        dims = source["vehicle_dimensions"]
        full = load_npz(trace_for_response(row, "history_full"))
        times = np.arange(150) * DT
        for rr in range(2):
            heading(a[rr, col], chr(97 + rr * 3 + col), "")
        tag = a[0, col].annotate(
            title,
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-scenario")
        for m in MODE:
            tr = load_npz(trace_for_response(row, m))
            end = pair_end(tr)
            state = np.concatenate(
                [tr["intervention_initial_states"][None], tr["intervention_states"]]
            )
            gap, clearance = body_geometry(state, dims, actor)
            stop = end + 2 if end < 149 else 150
            a[0, col].plot(
                times[:stop], gap[:stop], color=COLOR[m], ls=LINE[m], lw=1.45
            )
            ta = np.arange(end) * DT
            a[1, col].plot(
                ta,
                tr["intervention_actions"][:end, actor - 1, 0],
                color=COLOR[m],
                ls=LINE[m],
            )
            if m == "history_full":
                a[1, col].plot(
                    ta,
                    tr["natural_actions"][:end, actor - 1, 0],
                    color=INK,
                    ls=":",
                    lw=1,
                )
            owned = (
                np.zeros(end, bool)
                if m == "tracker"
                else np.ones(end, bool)
                if m == "history_autonomous"
                else tr["intervention_takeover_owned"][:end, actor - 1]
            )
            if end < 149 and np.isfinite(gap[end + 1]):
                a[0, col].plot((end + 1) * DT, gap[end + 1], "x", ms=5, color=COLOR[m])
            curves.extend(
                dict(
                    event_id=row.event_id,
                    group=row.group,
                    mode=m,
                    time_s=t,
                    signed_gap_m=g if np.isfinite(g) else None,
                    lateral_clearance_m=cl,
                    acceleration_mps2=float(tr["intervention_actions"][i, actor - 1, 0])
                    if i < end
                    else None,
                    natural_acceleration_mps2=float(
                        tr["natural_actions"][i, actor - 1, 0]
                    )
                    if i < end
                    else None,
                    owned=bool(owned[i]) if i < end else None,
                    precontact_action=i < end,
                    precontact_geometry=i < stop,
                )
                for i, (t, g, cl) in enumerate(zip(times, gap, clearance))
            )
        for ax in a[:, col]:
            ax.axvline(1, color=INK, ls=":", lw=0.8)
            if pd.notna(row.target_admission_s):
                ax.axvline(row.target_admission_s, color=ORANGE, ls="--", lw=0.9)
            ax.set(xlim=(0, 5.96), xticks=[0, 2, 4, 6], xlabel="Time (s)")
        a[0, col].set_ylabel("Body gap (m)" if col == 0 else "")
        a[1, col].set_ylabel("Acceleration (m/s²)" if col == 0 else "")
        response = 1 + row.response_delay_s if pd.notna(row.response_delay_s) else None
        records.append(
            dict(
                event_id=row.event_id,
                group=row.group,
                seed=SEED,
                target_actor=actor,
                full_admission_s=None
                if pd.isna(row.target_admission_s)
                else row.target_admission_s,
                full_response_s=None if response is None else float(response),
                selection="first ID admitted at this seed"
                if row.group != "cut_in"
                else "first source ID",
            )
        )
        # A metric road snapshot identifies the physical relation; arrows show
        # the prescribed intervention, never fabricated future observations.
        ax = aa[0, col]
        heading(ax, "abc"[col], "")
        state = np.concatenate(
            [full["intervention_initial_states"][None], full["intervention_states"]]
        )[25]
        origin = state[0, :2]
        polylines = source["map_polylines"]
        mask = source["map_polyline_valid"]
        for line, valid in zip(polylines, mask):
            coords = line[valid.astype(bool), :2] - origin
            if len(coords) > 1:
                for p, q in zip(coords[:-1], coords[1:]):
                    clipped = clip_segment(p, q, -38, 18, -8, 8)
                    if clipped is not None:
                        xy = np.asarray(clipped)
                        ax.plot(
                            xy[:, 0],
                            xy[:, 1],
                            color="#BBBBBB",
                            lw=0.6,
                            ls="--",
                            zorder=1,
                        )
        valid = source["agent_valid"][49]
        for j, pose in enumerate(state):
            if not valid[j]:
                continue
            xy = pose[:2] - origin
            length, width = dims[j]
            color = BLUE if j == 0 else ORANGE if j == actor else GREY
            angle = np.degrees(np.arctan2(pose[3], pose[2]))
            vertices = (
                np.array(
                    [
                        [-length / 2, -width / 2],
                        [length / 2, -width / 2],
                        [length / 2, width / 2],
                        [-length / 2, width / 2],
                    ]
                )
                + xy
            )
            vertices = (
                transforms.Affine2D().rotate_deg_around(*xy, angle).transform(vertices)
            )
            vertices = clip_polygon(vertices, (-38, 18, -8, 8))
            if len(vertices) >= 3:
                from matplotlib.patches import Polygon

                ax.add_patch(
                    Polygon(
                        vertices,
                        facecolor=color,
                        edgecolor=color,
                        lw=0.7,
                        alpha=1 if j in [0, actor] else 0.35,
                    )
                )
            snapshots.append(
                dict(
                    event_id=row.event_id,
                    actor=j,
                    time_s=1.0,
                    x_m=xy[0],
                    y_m=xy[1],
                    length_m=length,
                    width_m=width,
                    role="ego" if j == 0 else "target" if j == actor else "other",
                )
            )
        # Axes have an equal metric scale (one metre has one physical length).
        ax.set(
            xlim=(-38, 18),
            ylim=(-8, 8),
            xlabel="Longitudinal distance (m)",
            ylabel="Lateral distance (m)" if col == 0 else "",
            xticks=[-30, -15, 0, 15],
            yticks=[-5, 0, 5],
        )
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)
        tag = ax.annotate(
            title,
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-scenario")
        if col == 0:
            ax.add_patch(
                FancyArrowPatch(
                    (-1, 0),
                    (-9, 0),
                    arrowstyle="-|>",
                    color=BLUE,
                    mutation_scale=8,
                    lw=1.0,
                )
            )
        else:
            vy = np.sign(state[actor, 1] - state[0, 1]) or 1
            ax.add_patch(
                FancyArrowPatch(
                    (5, 0),
                    (5, vy * 6),
                    arrowstyle="-|>",
                    color=BLUE,
                    mutation_scale=5.5,
                    lw=1.0,
                )
            )
    fig.legend(
        handles=method_handles()
        + [
            Line2D([], [], color=INK, ls=":", label="Natural pair"),
            Line2D([], [], color=INK, ls=":", label="Stimulus"),
            Line2D([], [], color=ORANGE, ls="--", label="Handover"),
            Line2D([], [], color=GREY, marker="x", ls="", label="Contact"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.997),
        ncol=4,
        fontsize=7.5,
    )
    scenes.legend(
        handles=[
            Patch(facecolor=BLUE, label="Ego"),
            Patch(facecolor=ORANGE, label="Target NPC"),
            Patch(facecolor=GREY, alpha=0.35, label="Other NPCs"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.98),
        ncol=3,
    )
    table("paired_intervention_case_curves.csv", pd.DataFrame(curves))
    table("paired_intervention_case_selection.csv", pd.DataFrame(records))
    table("intervention_metric_road_snapshots.csv", pd.DataFrame(snapshots))
    save(
        fig,
        a,
        "paired_braking_and_cut_in_trajectories",
        "interactive_response",
        "Paired natural/intervention execution, seed 20261015. Columns: braking, weak cut-in, closing cut-in. Top: signed longitudinal body gap, defined only while target and ego overlap laterally; crosses mark first contact. Bottom: actual target acceleration, including the full model's own natural pair. Dotted vertical lines mark stimulus at 1 s; orange dashed lines mark actual full-model handover. Curves stop at first contact of either paired member; geometry includes the contact state and actions exclude it. References and consumed exogenous arrays are paired. Braking/closing examples are first source IDs with admission at this seed; weak cut-in is the first source ID. These mechanism examples are conditional illustrations, not response frequencies. Full handover ownership is retained in source_data/paired_intervention_case_curves.csv. Companion metric road snapshots identify the initial interaction geometry.",
    )
    save(
        scenes,
        aa,
        "intervention_metric_road_scenes",
        "interactive_response",
        "Metric road snapshots of the same three cases as paired_braking_and_cut_in_trajectories at stimulus onset (1 s), in an ego-centred translated coordinate system. Both axes use the same physical scale. All displayed vehicle poses, lengths, widths and road polylines are read from the saved source and execution. Gray vehicles outside the displayed range are not deleted from the simulation. Blue arrows identify prescribed braking/cut-in direction and are schematic action indicators, not future trajectories. No counterfactual human trajectory is supplied or inferred.",
    )


def intervention_aggregate():
    f = load_csv(DATA / "response_event_runs_with_actual_opportunity.csv")
    f = f[f.scope.eq("original_pressure") & f["mode"].isin(MODE)].copy()
    groups = ["braking", "closing_cut_in", "cut_in", "acceleration", "corridor_release"]
    labels = [
        "Braking",
        "Closing cut-in",
        "Weak cut-in",
        "Acceleration",
        "Corridor\nrelease",
    ]
    fig, a = canvas(2, 2, 4.85, top=0.86, bottom=0.16, wspace=0.65, hspace=0.72)
    fig.subplots_adjust(left=0.12)
    for ax, letter, title in zip(
        a.flat,
        "abcd",
        [
            "Pre-contact response",
            "Whole-scene collision",
            "Latency among responders",
            "Actual action in positive-Δa groups",
        ],
    ):
        heading(ax, letter, title)
    estimates = []
    median_delay = np.full((len(groups), len(MODE)), np.nan)
    for k, g in enumerate(groups):
        for j, m in enumerate(MODE):
            rows = f[f.group.eq(g) & f["mode"].eq(m)]
            yy = k + (j - 1) * 0.18
            for ax, metric in [(a[0, 0], "expected_response"), (a[0, 1], "collision")]:
                value, ci = ci_mean(rows, metric)
                ax.barh(yy, value * 100, height=0.17, color=COLOR[m])
                estimates.append(
                    dict(
                        group=g,
                        mode=m,
                        metric=metric,
                        mean=value,
                        low=None if ci is None else ci[0],
                        high=None if ci is None else ci[1],
                        events=rows.event_id.nunique(),
                        recordings=rows.recording.nunique(),
                        runs=len(rows),
                    )
                )
            responded = rows[rows.expected_response.eq(True)]
            median_delay[k, j] = responded.response_delay_s.median()
    for ax in a[0]:
        ax.set(yticks=range(5), yticklabels=labels, ylim=(4.55, -0.55))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=LIGHT, lw=0.45)
    for ax in a[0]:
        ax.set(
            xlim=(-5, 106), xticks=[0, 25, 50, 75, 100], xlabel="Event-equal rate (%)"
        )
    a[0, 0].set_xlabel("Response rate (%)")
    a[0, 1].set_xlabel("Collision rate (%)")
    delay_ax = a[1, 0]
    delay_colors = LinearSegmentedColormap.from_list("delay", ["#fff7ef", "#edab76"])
    delay_colors.set_bad("#f1f1f1")
    delay_ax.imshow(median_delay, aspect="auto", cmap=delay_colors, vmin=0, vmax=5)
    for (k, j), delay in np.ndenumerate(median_delay):
        delay_ax.text(j, k, f"{delay:.2f}" if np.isfinite(delay) else "—",
                      ha="center", va="center", fontsize=8, gid="necessary-delay")
    delay_ax.set(
        xticks=range(3), xticklabels=["Tracking", "Full", "Autonomous"],
        yticks=range(5), yticklabels=labels, xlabel="Median delay from stimulus (s)",
    )
    delay_ax.grid(False)
    action_colors = {
        "positive_acceleration": ORANGE,
        "reduced_braking": BLUE,
        "mixed_sign": PURPLE,
        "none": LIGHT,
    }
    action_labels = {
        "positive_acceleration": "Positive acceleration",
        "reduced_braking": "Reduced braking",
        "mixed_sign": "Mixed sign",
        "none": "No response",
    }
    names, xpos = [], []
    counts = []
    for k, g in enumerate(["acceleration", "corridor_release"]):
        for j, m in enumerate(["history_full", "history_autonomous"]):
            rows = f[f.group.eq(g) & f["mode"].eq(m)]
            vals = rows.response_actual_action.where(
                rows.expected_response, "none"
            ).value_counts()
            xx = k * 2.7 + j
            bottom = 0
            for act, color in action_colors.items():
                count = int(vals.get(act, 0))
                a[1, 1].bar(
                    xx,
                    count,
                    bottom=bottom,
                    color=color,
                    width=0.67,
                    edgecolor="white",
                    lw=0.4,
                )
                counts.append(dict(group=g, mode=m, actual_action=act, runs=count))
                bottom += count
            names.append(
                ("Acc.\n" if k == 0 else "Release\n") + ("Full" if j == 0 else "Auto")
            )
            xpos.append(xx)
    a[1, 1].set(
        xticks=xpos,
        xticklabels=names,
        ylabel="Runs",
        ylim=(0, 32),
        yticks=[0, 9, 18, 27],
    )
    a[1, 1].legend(
        handles=[
            Patch(facecolor=c, label=action_labels[k]) for k, c in action_colors.items()
        ],
        loc="upper left",
        ncol=1,
        fontsize=6.6,
        bbox_to_anchor=(1.02, 1.02),
        borderaxespad=0,
    )
    # Reserve room for the small direct action legend rather than shrinking type.
    a[1, 1].legend_.remove()
    fig.legend(
        handles=[
            Patch(facecolor=c, label=action_labels[k]) for k, c in action_colors.items()
        ],
        loc="center",
        bbox_to_anchor=(0.56, 0.50),
        ncol=4,
        fontsize=7,
    )
    fig.legend(
        handles=[Patch(facecolor=COLOR[m], label=LABEL[m]) for m in MODE],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.984),
        ncol=3,
    )
    footer(
        fig,
        "Test · 9 events/9 recordings per group (weak cut-in: 7/7) · Event-equal rates and recording-cluster 95% CI",
    )
    table("intervention_rates_with_cluster_ci.csv", pd.DataFrame(estimates))
    table("positive_delta_actual_action_counts.csv", pd.DataFrame(counts))
    table("all_fixed_pressure_event_runs.csv", f)
    save(
        fig,
        a,
        "intervention_response_and_safety",
        "interactive_response",
        "Complete fixed-pressure Test regression, including unfavorable outcomes. (a) Expected-direction action response and (b) collision anywhere in the scene, averaged equally over physical events. The rate source table reports 95% recording-cluster bootstrap intervals (2,000 resamples). Each group has nine events from nine recordings, except seven/seven weak cut-ins. Tracking runs once per event; full and autonomous run with three technical repeats. (c) Median delay over responding runs, with detection censored at the first contact of either paired member. A dash marks a group without responding runs. Individual delays and event IDs remain in the run table. (d) Actual acceleration signs for acceleration/release groups: positive acceleration, reduced braking, mixed sign, or no threshold response. A positive acceleration difference is not automatically positive acceleration. All contact outcomes remain in rate denominators. The full and original full-model response/collision counts are equal; initializing ongoing maneuvers did not solve these pressure cases. Artificial interventions have no human counterfactual labels.",
    )


def opportunity_cases():
    f = load_csv(DATA / "response_event_runs_with_actual_opportunity.csv")
    f = f[f.scope.eq("qualified_opportunity")]
    selected = [
        "nat_21_000388_008549_follower_389_acceleration",
        "nat_21_000098_002100_follower_101_corridor_release",
        "nat_21_000388_008549_follower_389_corridor_release",
    ]
    fig, a = canvas(2, 3, 4.25, top=0.83, bottom=0.13, hspace=0.62, wspace=0.43)
    rows_out = []
    acceleration_bounds = []
    titles = [
        "Acceleration opportunity",
        "Release: reduced braking",
        "Release: no response",
    ]
    for col, case in enumerate(selected):
        row = f[
            f.event_id.eq(case) & f["mode"].eq("history_full") & f.seed.eq(SEED)
        ].iloc[0]
        source = load_npz(source_for_response(row))
        dims, actor = source["vehicle_dimensions"], int(row.target_actor)
        heading(a[0, col], "abc"[col], titles[col])
        heading(a[1, col], "def"[col], "Target acceleration")
        tag = a[0, col].annotate(
            ["Acceleration", "Corridor release 1", "Corridor release 2"][col],
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-opportunity-condition")
        times = np.arange(150) * DT
        all_acceleration = []
        for m in MODE:
            tr = load_npz(trace_for_response(row, m))
            state = np.concatenate(
                [tr["intervention_initial_states"][None], tr["intervention_states"]]
            )
            natural = np.concatenate(
                [tr["natural_initial_states"][None], tr["natural_states"]]
            )
            gap, clearance = body_geometry(state, dims, actor)
            ngap, _ = body_geometry(natural, dims, actor)
            end = pair_end(tr)
            value = gap - ngap if col == 0 else clearance
            a[0, col].plot(
                times[: end + 1], value[: end + 1], color=COLOR[m], ls=LINE[m]
            )
            a[1, col].plot(
                np.arange(end) * DT,
                tr["intervention_actions"][:end, actor - 1, 0],
                color=COLOR[m],
                ls=LINE[m],
            )
            all_acceleration.extend(tr["intervention_actions"][:end, actor - 1, 0])
            if m == "history_full":
                a[1, col].plot(
                    np.arange(end) * DT,
                    tr["natural_actions"][:end, actor - 1, 0],
                    color=INK,
                    ls=":",
                    lw=1,
                )
                all_acceleration.extend(tr["natural_actions"][:end, actor - 1, 0])
            rows_out.extend(
                dict(
                    event_id=case,
                    mode=m,
                    time_s=float(t),
                    gap_growth_m=float(v) if col == 0 and np.isfinite(v) else None,
                    lateral_clearance_m=float(cl),
                    acceleration_mps2=float(tr["intervention_actions"][i, actor - 1, 0])
                    if i < end
                    else None,
                    natural_acceleration_mps2=float(
                        tr["natural_actions"][i, actor - 1, 0]
                    )
                    if i < end
                    else None,
                )
                for i, (t, v, cl) in enumerate(zip(times, value, clearance))
            )
        a[0, col].axhline(2 if col == 0 else 0.2, color=GREY, lw=0.8, ls=":")
        if col > 0:
            a[0, col].axhline(0, color=LIGHT, lw=0.6)
        for ax in a[:, col]:
            ax.axvline(1, color=INK, lw=0.8, ls=":")
            if pd.notna(row.actual_opportunity_time_s):
                ax.axvline(row.actual_opportunity_time_s, color=TEAL, lw=0.8, ls="--")
            if pd.notna(row.response_delay_s):
                ax.axvline(1 + row.response_delay_s, color=ORANGE, lw=0.8, ls="--")
            ax.set(xlim=(0, 5.96), xticks=[0, 2, 4, 6], xlabel="Time (s)")
        a[0, col].set_ylabel(
            "Gap growth vs natural (m)" if col == 0 else "Lateral body clearance (m)"
        )
        if col == 2:
            a[0, col].set_ylabel("")
        a[1, col].set_ylabel("Acceleration (m/s²)" if col == 0 else "")
        acceleration_bounds.append([min(all_acceleration), max(all_acceleration)])
    for col, ax in enumerate(a[1]):
        bounds = (
            acceleration_bounds[0]
            if col == 0
            else [
                min(x[0] for x in acceleration_bounds[1:]),
                max(x[1] for x in acceleration_bounds[1:]),
            ]
        )
        pad = 0.12 * (bounds[1] - bounds[0])
        ax.set_ylim(bounds[0] - pad, bounds[1] + pad)
        ax.axhline(0, color=LIGHT, lw=0.7)
    fig.legend(
        handles=method_handles()
        + [
            Line2D([], [], color=INK, ls=":", label="Natural pair"),
            Line2D([], [], color=INK, ls=":", label="Stimulus"),
            Line2D([], [], color=TEAL, ls="--", label="Opportunity"),
            Line2D([], [], color=ORANGE, ls="--", label="Response"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=4,
        fontsize=7.5,
    )
    fig.text(
        0.54,
        0.895,
        "Dotted: stimulus (1 s)   ·   teal: actual opportunity   ·   orange: threshold response",
        ha="center",
        fontsize=7,
    )
    footer(
        fig,
        "Qualified Test · Acceleration: 2 events/2 recordings; release: 2/1 · 3 repeats/event; no CI (<3 recordings)\nFull response: acceleration 6/6; release 3/6, all reduced braking. No collisions. Seed 20261015.",
    )
    table("qualified_opportunity_case_curves.csv", pd.DataFrame(rows_out))
    table("all_qualified_opportunity_event_runs.csv", f)
    save(
        fig,
        a,
        "acceleration_and_corridor_release",
        "interactive_response",
        "New source-qualified opportunities: one acceleration example and both release events, seed 20261015. Top panels show realized gap growth relative to each mode's own natural pair, or body clearance after the ego leaves the target corridor. Horizontal criteria are 2 m growth or 0.2 m clearance sustained for three states. These realized opportunities are outcomes, never eligibility filters. Bottom panels show actual acceleration, with the full model's natural pair dotted. Vertical lines mark stimulus (1 s), actual opportunity in the full model, and full-model response. Acceleration has two physical events from two recordings: full and autonomous respond 6/6. Release has two events from one recording: full responds 3/6, all reduced braking; autonomous responds 4/6. There are no collisions in this cohort. Fewer than three recordings precludes a cluster confidence interval and broad release-generalization claim. All release events are drawn; the acceleration example is the first source ID. A response may precede the realized opportunity criterion.",
    )


def topology_coverage():
    inventories = {
        s: load_csv(DATA / f"factual/cohort/{s}/event_inventory.csv")
        for s in ["train", "val", "test"]
    }
    contexts = load_json(DATA / "factual/context/summary.json")
    legacy = load_csv(DATA / "factual_future_only_event_runs.csv")
    legacy = legacy[legacy.scope.eq("legacy_window") & legacy["mode"].eq("tracker")]
    fig, a = canvas(2, 2, 4.65, top=0.94, bottom=0.14, wspace=0.57, hspace=0.77)
    heading(a[0, 0], "a", "Observed complete-maneuver windows")
    rows = []
    for j, (kind, color, label) in enumerate(
        [("short", ORANGE, "5.96 s centered"), ("long_log", BLUE, "Longer log window")]
    ):
        vals = []
        for split, inv in inventories.items():
            n = int((inv.window_type.eq(kind) & inv.reason.eq("accepted")).sum())
            vals.append(n)
            rows.append(dict(split=split, window_type=kind, events=n))
        bars = a[0, 0].bar(
            np.arange(3) + (j - 0.5) * 0.32, vals, width=0.30, color=color, label=label
        )
        for bar, n in zip(bars, vals):
            a[0, 0].annotate(
                str(n),
                (bar.get_x() + bar.get_width() / 2, n),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    a[0, 0].set(
        xticks=range(3),
        xticklabels=["Train", "Val", "Test"],
        ylabel="Qualified physical events",
        ylim=(0, 2500),
    )
    a[0, 0].grid(False)
    a[0, 0].legend(loc="upper right", fontsize=7)
    heading(a[0, 1], "b", "Test source target-lane topology")
    kinds = ["none", "front", "rear", "front+rear", "unknown_visibility"]
    topology_rows = []
    for j, (kind, color) in enumerate([("short", ORANGE), ("long_log", BLUE)]):
        frame = inventories["test"]
        frame = frame[frame.window_type.eq(kind) & frame.reason.eq("accepted")]
        counts = frame.topology.value_counts()
        vals = [counts.get(k, 0) for k in kinds]
        a[0, 1].bar(np.arange(5) + (j - 0.5) * 0.34, vals, width=0.31, color=color)
        topology_rows.extend(
            dict(window_type=kind, topology=k, events=int(n))
            for k, n in zip(kinds, vals)
        )
    a[0, 1].set(
        xticks=range(5),
        xticklabels=[
            "None",
            "Front\nonly",
            "Rear\nonly",
            "Front\n+ rear",
            "Unknown\nvisibility",
        ],
        ylabel="Physical events",
        ylim=(0, 180),
    )
    a[0, 1].tick_params(axis="x", labelsize=7)
    heading(a[1, 0], "c", "Test represented-context coverage")
    context_rows = []
    for j, item in enumerate(
        sorted(contexts["groups"], key=lambda r: r["source_qualified_events"])
    ):
        n = item["source_qualified_events"]
        vals = [
            item["critical_nearest_present"] / n * 100,
            item["strict_context_events"] / n * 100,
        ]
        color = ORANGE if item["window_type"] == "short" else BLUE
        name = "Short" if j == 0 else "Long log"
        a[1, 0].plot([0, 1], vals, marker="o", color=color, label=name)
        context_rows.append(item)
    a[1, 0].set(
        xticks=[0, 1],
        xticklabels=["Critical neighbors\nrepresented", "Strict full-window\ncontext"],
        ylabel="Source-qualified events (%)",
        xlim=(-0.2, 1.35),
        ylim=(-2, 24),
    )
    a[1, 0].legend(loc="upper right", fontsize=7)
    a[1, 0].grid(False)
    heading(a[1, 1], "d", "Legacy source-observation categories")
    counts = legacy.source_status.value_counts()
    categories = ["end_censored", "initial_continuation", "complete", "incomplete"]
    if not set(categories).issubset(set(counts.index)):
        categories = counts.index.tolist()
    vals = [int(counts[k]) for k in categories]
    a[1, 1].barh(
        range(len(vals)), vals, color=[OLD, BLUE, TEAL, LIGHT][: len(vals)], height=0.55
    )
    a[1, 1].grid(False)
    a[1, 1].set(
        yticks=range(len(vals)),
        yticklabels=[k.replace("_", " ").capitalize() for k in categories],
        xlabel="Physical events",
        xlim=(0, max(vals) * 1.22),
        ylim=(len(vals) - 0.4, -0.6),
    )
    for i, val in enumerate(vals):
        a[1, 1].text(val + 3, i, str(val), va="center", fontsize=8)
    footer(
        fig,
        "Physical event counts · Source-only eligibility · Strict full-window Test context: 0/27 short events; 0/215 long events",
    )
    table("source_window_counts_by_split.csv", pd.DataFrame(rows))
    table("test_source_topology_counts.csv", pd.DataFrame(topology_rows))
    table("test_represented_context_counts.csv", pd.DataFrame(context_rows))
    table(
        "legacy_observation_categories.csv",
        counts.rename_axis("category").reset_index(name="events"),
    )
    save(
        fig,
        a,
        "scene_topology_and_observation_coverage",
        "supporting_diagnostics",
        "Source and observation coverage. (a) Qualified centered and longer log windows, selected independently of model outputs; Train/Val/Test contain 42/9/9 recordings, with 8 Test recordings in the short cohort. (b) Target-lane topology is assigned using original source neighbors, including unknown visibility; no event belongs to a visibility-confirmed no-neighbor class. (c) Only 3/27 short and 22/215 longer Test events contain all checked critical nearest neighbors, and neither cohort has any strict full-window context event. Missing neighbors are not interpreted as absent traffic. These cohorts support overall execution diagnostics but not a four-topology performance ranking with complete real context. (d) Original 175-event source categories: end-censored, initially ongoing, complete, or incomplete. The seven nominally complete windows have only four strict completion-evaluable events. Censoring is not counted as maneuver failure. These counts carry no sampling confidence interval.",
    )


def continuity_and_replay():
    f = load_csv(DATA / "checks/all_test_handover_continuity.csv")
    ver = load_json(DATA / "checks/verification.json")
    fig, a = canvas(1, 3, 2.65, top=0.89, bottom=0.25, wspace=0.53)
    heading(a[0, 0], "a", "Handover integration residual")
    a[0, 0].scatter(
        f.position_integration_residual_m * 1e6,
        f.velocity_integration_residual_mps * 1e6,
        s=17,
        facecolors="none",
        edgecolors=ORANGE,
        lw=0.8,
        alpha=0.6,
    )
    a[0, 0].set(
        xlabel="Position residual (µm)",
        ylabel="Velocity residual (µm/s)",
        xlim=(-0.4, 8.5),
        ylim=(-0.1, 2.8),
    )
    heading(a[0, 1], "b", "Actual action steps at handover")
    a[0, 1].scatter(
        f.acceleration_step_mps2,
        f.yaw_rate_step_rps * 1000,
        s=17,
        facecolors="none",
        edgecolors=ORANGE,
        lw=0.8,
        alpha=0.6,
    )
    a[0, 1].set(
        xlabel="Acceleration step (m/s²)",
        ylabel="Yaw-rate step (mrad/s)",
        xlim=(-0.025, 0.53),
        ylim=(-0.15, 3.1),
    )
    heading(a[0, 2], "c", "Fixed-condition consistency")
    labels = ["Replay", "Reference", "Control"]
    values = [
        ver["replay_scene_rollouts"],
        ver["reference_generation_replay"]["scenes"],
        ver["unowned_precontact_actor_frames"],
    ]
    replay_weights = [
        2 if r["scope"] in ("legacy_interventions", "nominal_opportunity") else 1
        for r in ver["replay_checks"]
    ]
    assert sum(replay_weights) == values[0]
    matches = [
        sum(
            n
            for r, n in zip(ver["replay_checks"], replay_weights)
            if r["bitwise_equal_on_recorded_fields"]
        ),
        values[1] if ver["reference_generation_replay"]["bitwise_equal"] else 0,
        ver["exact_unowned_precontact_actor_frames"],
    ]
    assert ver["all_required_implementation_checks_pass"] and matches == values
    a[0, 2].barh(
        range(3),
        np.asarray(matches) / values * 100,
        height=0.48,
        color=[BLUE, TEAL, ORANGE],
    )
    a[0, 2].grid(False)
    a[0, 2].set(
        yticks=range(3),
        yticklabels=labels,
        xlim=(0, 108),
        ylim=(2.6, -0.6),
        xticks=[0, 50, 100],
        xlabel="Exact matches (%)",
    )
    a[0, 2].tick_params(axis="y", labelsize=6.6)
    for i, (n, m) in enumerate(zip(values, matches)):
        a[0, 2].text(
            5,
            i,
            f"{m:,}/{n:,}",
            va="center",
            color="white",
            fontsize=7.5,
            weight="bold",
        )
    footer(
        fig,
        "120 handover records · Fixed references and exogenous arrays · Replay uses the saved software, hardware and batch layout",
    )
    table("handover_continuity_records.csv", f)
    write_json(
        SOURCE / "fixed_condition_consistency.json",
        {
            "replay_runs": values[0],
            "reference_scenes": values[1],
            "unowned_actor_frames": values[2],
            "handover_maxima": ver["handover_maxima"],
        },
    )
    save(
        fig,
        a,
        "handover_continuity_and_replay",
        "supporting_diagnostics",
        "Execution consistency under the saved conditions. (a) Position and velocity integration residuals at all 120 selected full-model Test handovers, including technical repeats; maxima are 7.63 µm and 2.43 µm/s. (b) Acceleration and yaw-rate steps; maxima are 0.4800 m/s² and 2.762 mrad/s. Overplotted records are retained; finite action changes are not described as zero action jumps. (c) All 146 replayed trajectories match recorded fields exactly, all 27 reference resamples match exactly, and all 889,819 effective unowned actor-frames match reference actions before the first contact. The three denominators are different deterministic checks, not independent statistical observations. Replay uses the same hardware, software, batch size/order, reference and complete exogenous realization; it is not a cross-platform determinism claim.",
    )


def driver_population():
    pop = load_npz(
        ROOT / "results/hierarchical_world_model/highD/model_assets/idm_population.npz"
    )
    from hierarchical_world_model.src.stochastic_drivers.idm_population import (
        LOWER,
        UPPER,
        sample_theta,
    )

    record(ROOT / "hierarchical_world_model/src/stochastic_drivers/idm_population.py")
    latent = np.random.default_rng(20261012).standard_normal((10000, 5))
    samples = sample_theta(pop, latent)
    fig, a = canvas(2, 3, 4.05, top=0.91, bottom=0.14, wspace=0.48, hspace=0.57)
    fig.subplots_adjust(right=0.92)
    titles = [
        "Desired speed",
        "Standstill gap",
        "Desired time headway",
        "Acceleration parameter",
        "Braking parameter",
    ]
    units = ["m/s", "m", "s", "m/s²", "m/s²"]
    rows = []
    for j, ax in enumerate(list(a.flat)[:5]):
        heading(ax, "abcde"[j], titles[j])
        counts, edges = np.histogram(samples[:, j], bins=35)
        density = counts / counts.sum() / np.diff(edges)
        ax.stairs(density, edges, color=ORANGE, lw=1.45, ls="--", fill=False)
        ax.stairs(density, edges, color=ORANGE, alpha=0.10, fill=True, lw=0)
        ax.set(
            xlabel=f"{titles[j]} ({units[j]})",
            ylabel="Density",
            ylim=(0, density.max() * 1.12),
        )
        rows.extend(
            dict(parameter=titles[j], left=l, right=r, density=d, count=int(n))
            for l, r, d, n in zip(edges[:-1], edges[1:], density, counts)
        )
    heading(a[1, 2], "f", "Joint log-parameter correlation")
    cov = pop["log_cov"]
    scale = np.sqrt(np.diag(cov))
    corr = cov / scale[:, None] / scale[None]
    # aspect='auto' keeps the final plot-area rectangle on the audited grid.
    cmap = LinearSegmentedColormap.from_list(
        "driver_log_correlation", [BLUE, "#FFFFFF", ORANGE]
    )
    im = a[1, 2].imshow(corr, vmin=-1, vmax=1, cmap=cmap, aspect="auto")
    a[1, 2].set(
        xticks=range(5),
        yticks=range(5),
        xticklabels=["$v_0$", "$s_0$", "T", "a", "b"],
        yticklabels=["$v_0$", "$s_0$", "T", "a", "b"],
    )
    a[1, 2].grid(False)
    a[1, 2].tick_params(length=0, pad=5)
    box = a[1, 2].get_position()
    cax = fig.add_axes([box.x1 + 0.011, box.y0, 0.012, box.height])
    fig.colorbar(im, cax=cax, ticks=[-1, 0, 1]).set_label("Correlation", fontsize=8)
    fig.legend(
        handles=[Line2D([], [], color=ORANGE, ls="--", label="NPC driver population")],
        loc="upper center",
        bbox_to_anchor=(0.52, 1.005),
    )
    footer(
        fig,
        "Current frozen IDM population · 10,000 joint Monte Carlo draws (seed 20261012) · Model-distribution diagnostics",
    )
    table("frozen_driver_parameter_densities.csv", pd.DataFrame(rows))
    table(
        "frozen_driver_bound_masses.csv",
        pd.DataFrame(
            [
                dict(
                    parameter=name,
                    draws=len(samples),
                    lower=float(LOWER[j]),
                    upper=float(UPPER[j]),
                    lower_bound_draws=int(
                        np.count_nonzero(samples[:, j] == np.float32(LOWER[j]))
                    ),
                    upper_bound_draws=int(
                        np.count_nonzero(samples[:, j] == np.float32(UPPER[j]))
                    ),
                )
                for j, name in enumerate(titles)
            ]
        ),
    )
    table(
        "frozen_driver_log_correlation.csv",
        pd.DataFrame(corr, columns=["v0", "s0", "T", "a", "b"])
        .rename_axis("parameter")
        .reset_index(),
    )
    save(
        fig,
        a,
        "persistent_driver_population",
        "supporting_diagnostics",
        "Current frozen persistent-driver population. Five binned marginal densities use 10,000 joint draws with seed 20261012 and the original physical clipping bounds; clipped point masses are included in boundary bins and their counts are provided as source data. The final panel shows the analytic log-parameter correlation matrix before clipping. The joint sampling transform is preserved and one driver style persists per physical vehicle during execution. The sample size describes Monte Carlo visualization only, not observed independent drivers. No fit accuracy is inferred from these model-only distributions.",
    )


def npc_calibration():
    report = load_json(
        ROOT / "results/hierarchical_world_model/highD/bridge/npc_calibration.json"
    )
    fig, a = canvas(1, 3, 2.65, top=0.81, bottom=0.25, wspace=0.48)
    heading(a[0, 0], "a", "Val regularization selection")
    c = pd.DataFrame(report["candidates"])
    a[0, 0].plot(c.ridge, c.Val_NLL, "o-", color=BLUE, ms=4)
    selected = c[c.ridge.eq(report["selected_ridge"])].iloc[0]
    a[0, 0].plot(selected.ridge, selected.Val_NLL, "o", color=ORANGE, ms=6)
    a[0, 0].set(
        xscale="log",
        xlabel="Ridge coefficient",
        ylabel="Val NLL proxy",
        ylim=(0.35, 0.65),
    )
    a[0, 0].xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1]))
    a[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    a[0, 0].xaxis.set_minor_locator(NullLocator())
    heading(a[0, 1], "b", "Conditional mean RMSE")
    heading(a[0, 2], "c", "Conditional mean bias")
    groups = ["all", "entry", "lane_change", "short_gap"]
    rows = []
    for j, (split, color, marker) in enumerate(
        [("train", BLUE, "s"), ("val", ORANGE, "o")]
    ):
        vals = [report["conditional_groups"][split][g] for g in groups]
        for ax, metric in [(a[0, 1], "RMSE_mps2"), (a[0, 2], "bias_mps2")]:
            ax.plot(
                np.arange(4) + (j - 0.5) * 0.12,
                [v[metric] for v in vals],
                marker=marker,
                color=color,
                ls="",
                ms=5,
                label=split.capitalize(),
            )
        rows.extend(dict(split=split, group=g, **v) for g, v in zip(groups, vals))
    for ax in a[0, 1:]:
        ax.set(
            xticks=range(4),
            xticklabels=["All", "Entry", "Lane\nchange", "Gap\n≤2 m"],
            xlim=(-0.35, 3.35),
        )
        ax.tick_params(axis="x", labelsize=7)
    a[0, 1].set(yscale="log", ylabel="Acceleration RMSE (m/s²)", ylim=(0.2, 12))
    a[0, 1].yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10]))
    a[0, 1].yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    a[0, 1].yaxis.set_minor_locator(NullLocator())
    a[0, 2].set(ylabel="Prediction − observed (m/s²)", ylim=(-7.5, 0.5))
    a[0, 2].axhline(0, color=LIGHT, lw=0.8)
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="s", ls="", label="Train fit"),
            Line2D([], [], color=ORANGE, marker="o", ls="", label="Val selection"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.992),
        ncol=2,
    )
    footer(
        fig,
        "Train: 4,837,720 states · Val: 919,154 · Gap ≤2 m: 68/1 states · Aggregate calibration records; no CI",
    )
    table("current_npc_longitudinal_calibration.csv", pd.DataFrame(rows))
    table("npc_val_ridge_candidates.csv", c)
    save(
        fig,
        a,
        "npc_longitudinal_calibration",
        "supporting_diagnostics",
        "Current causal longitudinal correction: Train fitting and Val selection, with frozen IDM population and lane model. (a) Gaussian-mixture NLL proxy before action clipping and the unchanged internal IDM guard for four ridge candidates; the selected ridge is 0.1. (b,c) Conditional population-mean acceleration RMSE and bias from the saved calibration report, after the recorded physical clipping. Train has 4,837,720 states and Val 919,154; groups overlap and these states are not independent physical drivers. Short-gap support is only 68 Train states and one Val state, so that group's values are descriptive. These aggregate records do not provide recording-level uncertainty. No Test calibration fit or current-policy result is inferred from the older component reports.",
    )


ROAD_CACHE = None


def road_histograms():
    """Read saved diagnostics; never recompute motion or run a driver."""
    global ROAD_CACHE
    if ROAD_CACHE is not None:
        return ROAD_CACHE
    folder = DATA / "road"
    runs = load_csv(CORRECTED / "road_corrected_runs.csv")
    rows = []
    for r in runs.sort_values(
        ["version", "recording", "direction", "repeat"]
    ).itertuples():
        path = (
            folder / r.version / f"{r.recording:02d}_{r.direction}_{r.repeat:02d}.npz"
        )
        with np.load(record(path)) as z:
            for owner in ["real", "model"] if r.version == "frozen" else ["model"]:
                row = dict(
                    series="real" if owner == "real" else r.version,
                    recording=r.recording,
                    direction=r.direction,
                    repeat=r.repeat,
                )
                for key in ["speed", "gap", "acceleration", "headway", "ttc", "joint"]:
                    row[key] = z[f"{owner}_{key}"].sum(axis=(0, 1)).astype(float)
                    row[f"window_{key}"] = z[f"{owner}_{key}"][0].astype(float)
                rows.append(row)
    ROAD_CACHE = rows
    return rows


ROAD_SERIES = [
    ("real", BLUE, "-", "Observed highD"),
    ("frozen", GREY, ":", "Original policy"),
    ("observed_maneuver_initialization", ORANGE, "--", "History initialized"),
]


def recording_probabilities(rows, series, feature):
    selected = [r for r in rows if r["series"] == series]
    recs = sorted({r["recording"] for r in selected})
    values = []
    for rec in recs:
        a = np.stack([r[feature] for r in selected if r["recording"] == rec])
        total = a.sum(-1, keepdims=True)
        assert (total > 0).all()
        values.append((a / total).mean(0))
    return recs, np.stack(values)


def cluster_band(values):
    draws = np.random.default_rng(20261112).integers(
        len(values), size=(2000, len(values))
    )
    return values.mean(0), np.quantile(values[draws].mean(1), [0.025, 0.975], axis=0)


def traffic_marginals():
    from hierarchical_world_model.src.npc_experiments.metrics import FEATURE_EDGES

    rows = road_histograms()
    fig, a = canvas(2, 3, 4.0, top=0.88, bottom=0.13, wspace=0.47, hspace=0.55)
    output = []
    for ax, letter, (feature, label) in zip(
        a.flat,
        "abcdef",
        [
            ("speed", "Speed (m/s)"),
            ("gap", "Net gap (m)"),
            ("acceleration", "Acceleration (m/s²)"),
            ("headway", "Time headway (s)"),
            ("ttc", "Time to collision (s)"),
            ("joint", "Joint gap–speed density"),
        ],
    ):
        heading(ax, letter, "")
        if feature == "joint":
            # TTC overflow contains nonclosing traffic; show this probability
            # explicitly instead of hiding it outside a finite axis.
            for j, (series, color, ls, name) in enumerate(ROAD_SERIES):
                _, vals = recording_probabilities(rows, series, "ttc")
                mean, ci = cluster_band(vals[:, -1])
                ax.bar(j, mean * 100, color=color, width=0.55)
                output.append(
                    dict(
                        feature="ttc_overflow",
                        series=series,
                        probability=mean,
                        low=ci[0],
                        high=ci[1],
                    )
                )
            ax.set(
                xticks=range(3),
                xticklabels=["highD", "Original", "History"],
                ylabel="TTC overflow mass (%)",
                ylim=(0, 100),
            )
            continue
        edges = FEATURE_EDGES[feature][1:-1]
        for series, color, ls, name in ROAD_SERIES:
            _, vals = recording_probabilities(rows, series, feature)
            mean, ci = cluster_band(vals)
            dens = mean[1:-1] / np.diff(edges)
            if series == "real":
                ax.stairs(dens, edges, fill=True, color=color, alpha=0.30, lw=0)
            else:
                ax.stairs(dens, edges, color=color, ls=ls, lw=1.45)
            ax.fill_between(
                edges,
                np.r_[ci[0, 1:-1] / np.diff(edges), ci[0, -2] / np.diff(edges)[-1]],
                np.r_[ci[1, 1:-1] / np.diff(edges), ci[1, -2] / np.diff(edges)[-1]],
                step="post",
                color=color,
                alpha=0.07,
                lw=0,
            )
            output.extend(
                dict(
                    feature=feature,
                    series=series,
                    left=l,
                    right=r,
                    density=d,
                    underflow=mean[0],
                    overflow=mean[-1],
                )
                for l, r, d in zip(edges[:-1], edges[1:], dens)
            )
        ax.set(
            xlabel=label, ylabel="Density", xlim=(edges[0], edges[-1]), ylim=(0, None)
        )
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, alpha=0.30, label="Observed highD"),
            Line2D([], [], color=GREY, ls=":", label="Original policy"),
            Line2D([], [], color=ORANGE, ls="--", label="History initialized"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=3,
    )
    table("current_road_marginal_densities.csv", pd.DataFrame(output))
    save(
        fig,
        a,
        "natural_traffic_marginal_distributions",
        "natural_traffic",
        "Current autonomous-layer Test execution, 288 runs per policy, 120 s each. Panels a–e: speed, net gap, longitudinal acceleration, headway and finite TTC density. Observations are filled blue, original policy gray dotted and history-initialized policy orange dashed. Every run is normalized including underflow and overflow, then repetitions/directions are averaged within recording and nine recordings equally weighted. Shading: 95% recording-cluster bootstrap intervals (2,000 draws). Panel f shows mean TTC overflow mass with intervals in the source table. Overflow includes nonclosing traffic and TTC above 20 s. This restores the previous marginal-distribution diagnostic using current Test traces. Fixed physical bins and derivative diagnostics are unchanged.",
    )


def interaction_density():
    from hierarchical_world_model.src.npc_experiments.metrics import JOINT_EDGES

    rows = road_histograms()
    x, y = [e[1:-1] for e in JOINT_EDGES]
    densities = []
    full_probabilities = []
    for series in ["real", "observed_maneuver_initialization"]:
        _, vals = recording_probabilities(rows, series, "joint")
        full = vals.mean(0).reshape(len(x) + 1, len(y) + 1)
        full_probabilities.append(full)
        p = full[1:-1, 1:-1]
        densities.append(p / (np.diff(x)[:, None] * np.diff(y)[None, :]))
    real, model = densities
    vmax = max(real.max(), model.max())
    positive = np.r_[real[real > 0], model[model > 0]]
    norm = LogNorm(vmin=max(positive.min(), vmax / 10000), vmax=vmax)
    delta = model - real
    fig, a = canvas(1, 3, 2.85, top=0.86, bottom=0.35, wspace=0.42)
    for ax, letter, data, kind in zip(
        a.flat,
        "abc",
        [real, model, delta],
        ["Observed highD", "History initialized", "Model − observed"],
    ):
        heading(ax, letter, "")
        if letter != "c":
            image = ax.pcolormesh(
                x,
                y,
                np.ma.masked_less_equal(data.T, 0),
                norm=norm,
                cmap="Blues",
                rasterized=True,
            )
        else:
            cmap = LinearSegmentedColormap.from_list(
                "blue_orange", [BLUE, "#FFFFFF", ORANGE]
            )
            limit = max(abs(delta).max(), 1e-12)
            image = ax.pcolormesh(
                x, y, delta.T, cmap=cmap, vmin=-limit, vmax=limit, rasterized=True
            )
        ax.set(
            xlabel="Net gap (m)",
            ylabel="Relative speed (m/s)" if letter == "a" else "",
            xlim=(0, 150),
            ylim=(-20, 20),
            xticks=[0, 50, 100, 150],
            yticks=[-20, 0, 20],
        )
        ax.grid(False)
        tag = ax.annotate(
            kind,
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-density-owner")
        box = ax.get_position()
        cax = fig.add_axes([box.x0, box.y0 - 0.20, box.width, 0.025])
        cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        cbar.ax.tick_params(labelsize=8, pad=1)
        cbar.set_label(
            "Density" if letter != "c" else "Density difference", fontsize=8, labelpad=1
        )
    np.savez_compressed(
        SOURCE / "current_joint_interaction_density.npz",
        gap_edges=x,
        relative_speed_edges=y,
        observed_density=real,
        model_density=model,
        difference=delta,
        observed_full_probability=full_probabilities[0],
        model_full_probability=full_probabilities[1],
    )
    save(
        fig,
        a,
        "car_following_interaction_density",
        "natural_traffic",
        "Current Test gap–relative-speed joint densities. a, observed highD; b, history-initialized autonomous policy; c, model minus observed density. Relative speed is leader minus follower speed. The two positive-density panels share exactly the same logarithmic color normalization; the difference uses a symmetric linear blue–orange scale. Fixed finite bins retain all overflow mass in normalization before each run, technical repeats/directions and recordings are averaged in the same order as the main road analysis. Empty finite cells are unfilled. No smoothing or density fitting is applied. Color bars use density in m⁻¹ (m/s)⁻¹.",
    )


def distribution_stability():
    from scipy.spatial.distance import jensenshannon

    rows = road_histograms()
    lookup = {
        (r["recording"], r["direction"], r["repeat"]): r
        for r in rows
        if r["series"] == "real"
    }
    fig, a = canvas(2, 2, 4.15, top=0.88, bottom=0.13, hspace=0.52, wspace=0.38)
    output = []
    for ax, letter, feature in zip(
        a.flat, "abcd", ["speed", "gap", "acceleration", "headway"]
    ):
        heading(ax, letter, "")
        upper = 0
        for series, color, ls, name in ROAD_SERIES[1:]:
            records = []
            missing = 0
            for r in rows:
                if r["series"] != series:
                    continue
                real = lookup[r["recording"], r["direction"], r["repeat"]]
                p, q = r[f"window_{feature}"], real[f"window_{feature}"]
                valid = (p.sum(-1) > 0) & (q.sum(-1) > 0)
                missing += int((~valid).sum())
                value = np.full(len(p), np.nan)
                value[valid] = jensenshannon(p[valid], q[valid], axis=-1) ** 2
                records.append((r["recording"], value))
            values = np.stack(
                [
                    np.nanmean(np.stack([v for rec, v in records if rec == k]), axis=0)
                    for k in sorted({k for k, _ in records})
                ]
            )
            assert np.isfinite(values).all(), (
                "A recording-window has no evaluable traffic"
            )
            mean, ci = cluster_band(values)
            upper = max(upper, ci.max())
            ax.fill_between(np.arange(12) * 10 + 5, *ci, color=color, alpha=0.10, lw=0)
            ax.plot(np.arange(12) * 10 + 5, mean, color=color, ls=ls, lw=1.45)
            output.extend(
                dict(feature=feature, series=series, time_s=t, mean=m, low=l, high=h)
                for t, m, l, h in zip(np.arange(12) * 10 + 5, mean, *ci)
            )
            for r in output:
                if r["feature"] == feature and r["series"] == series:
                    r["empty_paired_run_windows"] = missing
        ax.set(
            xlabel="Time (s)",
            ylabel=f"{feature.capitalize()} JSD",
            xlim=(0, 120),
            xticks=[0, 30, 60, 90, 120],
            ylim=(0, upper * 1.08),
        )
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=l, label=n) for _, c, l, n in ROAD_SERIES[1:]
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=2,
    )
    table("current_distribution_stability_curves.csv", pd.DataFrame(output))
    save(
        fig,
        a,
        "natural_traffic_distribution_stability",
        "natural_traffic",
        "Current autonomous Test traffic stability in matched 10 s windows, without resets or discarded warm-up. Speed, gap, acceleration and headway use natural-log JSD with fixed physical bins including overflow. At every time point defined repeat/direction distances are averaged within recording, then all nine recordings equally weighted; shading is the 95% recording-cluster bootstrap interval (2,000 resamples). A paired run-window with no traffic in either histogram has undefined JSD, is not replaced by zero, and its count is retained in source data. Every recording-window has a defined recording mean. Original and history-initialized policies each have 288 complete 120 s runs. The speed/headway curves reproduce the authoritative main road-analysis curves to floating-point precision. This updates the historical distribution-stability plot; its JSD scale must not be compared numerically with the old Hellinger scale.",
    )


def lane_execution_distributions():
    from hierarchical_world_model.src.npc_experiments.lateral import lane_events

    record(ROOT / "hierarchical_world_model/src/npc_experiments/lateral.py")
    runs = load_csv(CORRECTED / "road_corrected_runs.csv")
    model = load_csv(CORRECTED / "road_maneuver_events.csv")
    model["series"] = model["version"]
    real = []
    path = ROOT / "natural_dataset/highD/prepared/driver_behavior/road_cohorts.npz"
    with np.load(record(path)) as z:
        for r in (
            runs[["recording", "direction"]].drop_duplicates().itertuples(index=False)
        ):
            prefix = f"{r.recording:02d}_{r.direction}__"
            c = {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}
            inside = (c["states"][..., 0] >= c["bounds"][0]) & (
                c["states"][..., 0] <= c["bounds"][1]
            )
            events, _, _ = lane_events(
                c["states"],
                c["valid"] & inside,
                c["lane_centers"],
                c["dimensions"],
                recording=r.recording,
                vehicle_ids=c["vehicle_ids"],
            )
            for e in events:
                e.update(series="real", road_direction=r.direction)
            real.extend(events)
    frame = pd.concat([pd.DataFrame(real), model], ignore_index=True)
    table("current_road_maneuver_events.csv", frame)
    selected = frame[frame.observed_complete.eq(True)]
    fig, a = canvas(1, 3, 2.6, top=0.81, bottom=0.24, wspace=0.46)
    out = []
    for ax, letter, (feature, label) in zip(
        a.flat,
        "abc",
        [
            ("duration", "Lane-change duration (s)"),
            ("peak_lateral_speed", "Peak lateral speed (m/s)"),
            ("peak_lateral_acceleration", "Peak lateral acceleration (m/s²)"),
        ],
    ):
        heading(ax, letter, "")
        upper = float(selected[feature].max())
        edges = np.linspace(0, np.ceil(upper * 10) / 10, 21)
        for series, color, ls, name in ROAD_SERIES:
            # The shape is conditional on fully observable completion. Each
            # eligible recording has equal mass, not 16 human-event copies.
            recs = []
            for rec, part in selected[selected.series.eq(series)].groupby("recording"):
                h, _ = np.histogram(part[feature], edges)
                recs.append(h / max(h.sum(), 1))
            if not recs:
                continue
            mean, ci = cluster_band(np.stack(recs))
            density = mean / np.diff(edges)
            if series == "real":
                ax.stairs(density, edges, fill=True, color=color, alpha=0.30, lw=0)
            else:
                ax.stairs(density, edges, color=color, ls=ls, lw=1.45)
            out.extend(
                dict(
                    feature=feature,
                    series=series,
                    left=l,
                    right=r,
                    density=d,
                    eligible_recordings=len(recs),
                    events=int((selected.series == series).sum()),
                )
                for l, r, d in zip(edges[:-1], edges[1:], density)
            )
        ax.set(
            xlabel=label, ylabel="Density", ylim=(0, None), xlim=(edges[0], edges[-1])
        )
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, alpha=0.3, label="Observed highD"),
            Line2D([], [], color=GREY, ls=":", label="Original policy"),
            Line2D([], [], color=ORANGE, ls="--", label="History initialized"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=3,
    )
    table("current_maneuver_shape_densities.csv", pd.DataFrame(out))
    save(
        fig,
        a,
        "lane_change_execution_distributions",
        "natural_traffic",
        "Completed maneuver shape on current Test roads. Duration, peak lateral speed and peak lateral acceleration are computed only for events whose start, lane transition and settling are fully observable under the unchanged common trajectory-label extractor. Entry continuations and end/exit-censored episodes are retained in the source table but excluded from these full-duration shape densities. Original and history-policy labels are read from existing per-run event CSVs; observed labels are extracted offline from the original 18 road cohorts, without rerunning simulation. Each recording with an eligible event has equal mass; technical repetitions are model outcomes and never copies of human observations. The conditional shape density is descriptive and does not replace the unconditional initiation/continuation rates. Per-series event counts and eligible-recording denominators are in current_maneuver_shape_densities.csv; no precision claim is drawn from sparse eligible events.",
    )


def conditional_behavior_snapshot():
    folder = ROOT / "results/hierarchical_world_model/highD/npc_response/conditional_behavior"
    z = load_npz(folder / "statistics.npz")
    protocol = load_json(folder / "protocol.json")
    from hierarchical_world_model.src.npc_experiments.metrics import FEATURE_EDGES

    fig, a = canvas(2, 3, 4.2, top=0.86, bottom=0.14, hspace=0.65, wspace=0.49)
    fig.subplots_adjust(right=0.90)
    rows = []
    for ax, letter, group, name in zip(
        a[0],
        "abc",
        ["free_driving", "steady_following", "approaching"],
        ["Free driving", "Steady following", "Approaching"],
    ):
        heading(ax, letter, "")
        full_edges = FEATURE_EDGES["acceleration"][1:-1]
        start, stop = np.searchsorted(full_edges, [-3, 2])
        edges = full_edges[start : stop + 1]
        for owner, color, ls in [("real", BLUE, "-"), ("model", ORANGE, "--")]:
            counts = z[f"test__reference__{group}_{owner}"].sum(0)
            density = (counts[1:-1] / counts.sum() / np.diff(full_edges))[start:stop]
            ax.stairs(
                density,
                edges,
                color=color,
                ls=ls,
                lw=1.45,
                fill=owner == "real",
                alpha=0.3 if owner == "real" else 1,
            )
            rows.extend(
                dict(group=group, owner=owner, left=l, right=r, density=d)
                for l, r, d in zip(edges[:-1], edges[1:], density)
            )
        ax.set(
            xlabel="Acceleration (m/s²)", ylabel="Density", xlim=(-3, 2), ylim=(0, None)
        )
        tag = ax.annotate(
            name,
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-condition")
    for side, ax, letter in zip(range(2), a[1, :2], "de"):
        heading(ax, letter, "")
        curve = z["test__reference__lane_side_probability"][side]
        for i, color in enumerate((BLUE, ORANGE)):
            ax.bar(np.arange(4) + (i - 0.5) * 0.28, curve[:, 1 + i],
                   color=color, width=0.26)
        ax.set(
            xticks=range(4),
            xticklabels=["0–15", "15–30", "30–60", ">60"],
            xlabel="Target rear gap (m)",
            ylabel="Choice probability",
            ylim=(0, None),
        )
        tag = ax.annotate(
            "Lower-y lane" if side == 0 else "Higher-y lane",
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        tag.set_gid("necessary-lane-side")
    ax = a[1, 2]
    heading(ax, "f", "")
    observed = z["test__reference__start_gap_joint_real_recording"].sum(0)
    model = z["test__reference__start_gap_joint_model_recording"].sum(0)
    delta = model / model.sum() - observed / observed.sum()
    cmap = LinearSegmentedColormap.from_list(
        "choice_difference", [BLUE, "white", ORANGE]
    )
    im = ax.imshow(
        delta.T,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=-abs(delta).max(),
        vmax=abs(delta).max(),
    )
    ax.grid(False)
    ax.set(
        xlabel="Front-gap bin",
        ylabel="Rear-gap bin",
        xticks=[0, 4, 8],
        yticks=[0, 4, 8],
    )
    box = ax.get_position()
    cax = fig.add_axes([box.x1 + 0.009, box.y0, 0.011, box.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.03, 0, 0.03])
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Probability change", fontsize=7.5)
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, alpha=0.3, label="Observed highD"),
            Line2D([], [], color=ORANGE, ls="--", label="Archived NPC component"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.997),
        ncol=2,
    )
    table("archived_component_conditional_densities.csv", pd.DataFrame(rows))
    write_json(
        SOURCE / "conditional_component_version.json",
        {
            "role": "historical component snapshot, not current combined policy",
            "phase": protocol["phase"],
            "selected_stage": protocol["selected_stage"],
            "parameters_sha256": sha(folder / "protocol.json"),
            "calibration_not_recomputed": True,
        },
    )
    save(
        fig,
        a,
        "recorded_state_conditional_behavior",
        "supporting_diagnostics",
        "Historical frozen-component diagnostic, redrawn from the saved Test conditional-behavior snapshot rather than presented as a new current-policy evaluation. Top: acceleration densities conditioned on observed free-driving, steady-following and approaching states. Counts retain overflow in normalization and use the saved state sampling/Monte Carlo protocol. Bottom left/centre: lower-y and higher-y one-second lane-choice probabilities by target rear-gap category; bars show the saved point estimates. Recording-cluster 95% intervals remain in the source snapshot. Bottom right: model minus observed lane-start joint probabilities; the last row/column retains absent visible neighbors. The longitudinal component snapshot precedes the subsequent causal correction used in current road execution. Its results must not be cited as current combined-policy accuracy. All three top groups and both lane-side labels are necessary condition identifiers, not interpretive titles.",
    )


def population_factual_distribution():
    folder = ROOT / "results/hierarchical_world_model/highD/evidence/reference"
    f = load_csv(folder / "natural_population_reused_runs.csv")
    report = load_json(folder / "natural_population_summary.json")
    fig, a = canvas(1, 2, 2.55, top=0.81, bottom=0.23, wspace=0.38)
    out = []
    heading(a[0, 0], "a", "")
    heading(a[0, 1], "b", "")
    for arm, color, ls in [("tracker", GREY, ":"), ("takeover", ORANGE, "-")]:
        e = (
            f[f.arm.eq(arm)]
            .groupby(["recording", "row"])
            .ADE_m.mean()
            .dropna()
            .reset_index()
        )
        assert len(e) == report["summary"][arm]["events_with_NPCs"]
        assert np.isclose(
            e.ADE_m.mean(),
            report["summary"][arm]["ADE_event_equal"]["mean"],
            atol=1e-10,
        )
        x = np.sort(e.ADE_m.to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        a[0, 0].step(x, y, where="post", color=color, ls=ls, lw=1.7)
        out.extend(
            dict(arm=arm, ADE_m=xx, cumulative_fraction=yy) for xx, yy in zip(x, y)
        )
    # Separate event-matched intervention-free legacy maneuver cohort, for
    # which the autonomous baseline exists; never invent a population arm.
    e = load_csv(DATA / "factual_future_only_event_runs.csv")
    e = e[e.scope.eq("legacy_window")]
    for mode in MODE:
        x = np.sort(e[e["mode"].eq(mode)].groupby("event_id").ade_m.mean().to_numpy())
        a[0, 1].step(
            x,
            np.arange(1, len(x) + 1) / len(x),
            where="post",
            color=COLOR[mode],
            ls=LINE[mode],
            lw=1.5,
        )
    for ax in a.flat:
        ax.set(
            xscale="log",
            xlabel="Event ADE (m)",
            ylabel="Cumulative fraction",
            ylim=(0, 1.04),
        )
        ax.xaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1, 3, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
    a[0, 0].set_xlim(0.001, 1)
    a[0, 1].set_xlim(0.01, 10)
    fig.legend(
        handles=method_handles(),
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=3,
    )
    table("natural_population_factual_cdf.csv", pd.DataFrame(out))
    save(
        fig,
        a,
        "natural_scene_factual_error_distributions",
        "natural_traffic",
        "Natural-condition factual error distributions. a, reused complete 10,151-scene Test evaluation; ADE is defined for 9,841 scenes containing an NPC. Technical repeats are averaged within source scene before the empirical CDF. Only tracking and full-model arms exist for this population; no autonomous population curve is synthesized. These archived traces precede history-initialization regression and retain their original reference/execution protocol. b, current regression of 175 independently deduplicated legacy lane-change events, future-state ADE, three modes, with seeds first averaged within physical event. The two panels have different experimental units/protocols and are not pooled. True future knots condition references, so neither panel evaluates unconstrained future prediction or artificial counterfactual accuracy. The population means exactly reproduce the saved authoritative summary.",
    )


def selective_handover_schematic():
    fig, a = canvas(1, 3, 2.5, top=0.82, bottom=0.20, wspace=0.28)
    for col, ax in enumerate(a.flat):
        heading(ax, "abc"[col], "")
        ax.set(xlim=(0, 100), ylim=(-0.6, 2.6), xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(False)
        ax.axhspan(-0.05, 2.05, color="#F5F5F5", zorder=0)
        for y in [0, 2]:
            ax.plot([0, 100], [y, y], color="#AAAAAA", lw=0.6)
        ax.plot([0, 100], [1, 1], color="#BBBBBB", lw=0.6, ls="--")
        for x, y, color in [
            (32 if col < 2 else 53, 0.5, ORANGE),
            (61 if col < 2 else 78, 0.5, BLUE),
            (47 + col * 9, 1.5, GREY),
        ]:
            ax.add_patch(
                Rectangle(
                    (x - 6, y - 0.13),
                    12,
                    0.26,
                    facecolor=color,
                    edgecolor=color,
                    lw=0.8,
                )
            )
            ax.add_patch(
                Rectangle(
                    (x + 2, y - 0.10),
                    1,
                    0.20,
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.5,
                )
            )
        ax.plot([13, 95], [1.5, 1.5], color=GREY, ls=":", lw=1.0)
        if col == 0:
            x = np.linspace(15, 95, 100)
            y = 0.5 + 0.025 * np.sin(x / 10)
            ax.plot(x, y, color=ORANGE, lw=1.3)
            ax.plot(
                [15, 45, 70, 95],
                0.5 + 0.025 * np.sin(np.array([15, 45, 70, 95]) / 10),
                "o",
                color=ORANGE,
                ms=3.5,
            )
        elif col == 1:
            ax.add_patch(
                FancyArrowPatch(
                    (70, 0.21),
                    (57, 0.21),
                    arrowstyle="-|>",
                    color=BLUE,
                    lw=1,
                    mutation_scale=8,
                )
            )
            for drift, alpha in [(-0.2, 0.15), (0, 0.35), (0.2, 0.15)]:
                ax.plot([37, 95], [0.5, 0.5 + drift], color=ORANGE, lw=1.0, alpha=alpha)
                ax.plot([66, 95], [0.5, 0.5 - drift], color=BLUE, lw=1.0, alpha=alpha)
        else:
            ax.plot([18, 53, 90], [0.5, 0.5, 0.5], color=ORANGE, lw=1.5)
            ax.plot(18, 0.5, "o", mfc="white", mec=ORANGE, ms=4)
            ax.add_patch(
                FancyArrowPatch(
                    (28, 0.24),
                    (48, 0.24),
                    arrowstyle="-|>",
                    color=ORANGE,
                    lw=1,
                    mutation_scale=8,
                )
            )
    fig.legend(
        handles=[
            Patch(facecolor=BLUE, label="Ego"),
            Patch(facecolor=ORANGE, label="Affected NPC"),
            Patch(facecolor=GREY, label="Unchanged NPC"),
            Line2D([], [], color=ORANGE, marker="o", label="Reference knots"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=4,
        fontsize=7.5,
    )
    save(
        fig,
        a,
        "reference_applicability_selective_handover",
        "interactive_response",
        "Method schematic, not measured trajectories or quantitative evidence. a, sparse knots and joint residuals supply a motion reference, with an unaffected neighboring vehicle following its reference. b, an ego intervention changes the interaction; paired error paths support reference-applicability assessment. c, an affected NPC transitions once from its current actual state to autonomous control while the unaffected vehicle continues tracking. All road geometry and positions in this schematic are illustrative and carry no metric scale; quantitative road snapshots and paired responses are provided in the companion experimental figures. Arrows encode the conceptual action/transition only.",
    )


FUNCTIONS = {
    "long": long_traffic,
    "distributions": long_distributions,
    "factual": factual,
    "paired": response_cases,
    "response": intervention_aggregate,
    "opportunity": opportunity_cases,
    "coverage": topology_coverage,
    "replay": continuity_and_replay,
    "population": driver_population,
    "calibration": npc_calibration,
    "marginals": traffic_marginals,
    "joint": interaction_density,
    "stability": distribution_stability,
    "lateral": lane_execution_distributions,
    "conditional": conditional_behavior_snapshot,
    "factual_distribution": population_factual_distribution,
    "mechanism": selective_handover_schematic,
}


def save_indexes():
    """Merge a rendered subset into the single traffic-world figure index."""
    for path, current in [
        (EVIDENCE / "figure_manifest.json", FIGURES),
        (EVIDENCE / "captions.json", CAPTIONS),
        (EVIDENCE / "input_hashes.json", INPUTS),
    ]:
        previous = json.loads(path.read_text()) if path.exists() else {}
        previous.update(current)
        write_json(path, previous)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--figures", nargs="*", choices=list(FUNCTIONS), default=list(FUNCTIONS)
    )
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    style()
    errors = {}
    for name in args.figures:
        try:
            FUNCTIONS[name]()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            plt.close("all")
            print(f"BLOCKED {name}: {errors[name]}", flush=True)
    record(Path(__file__))
    save_indexes()
    write_json(
        EVIDENCE / "plotting_source_identity.json",
        {"path": str(Path(__file__).relative_to(ROOT)), "sha256": sha(Path(__file__))},
    )
    write_json(EVIDENCE / "font_identity.json", FONTS)
    if errors:
        raise RuntimeError(
            f"Figure revisions blocked by rendered QA or data checks: {list(errors)}"
        )


if __name__ == "__main__":
    main()
