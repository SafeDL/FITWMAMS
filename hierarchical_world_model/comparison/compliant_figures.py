"""M2 source-table figures and physical playback."""

import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ads.comparison.protocol import DOMAINS
from hierarchical_world_model.comparison import compliant_validation as val
from hierarchical_world_model.comparison.compliant_report import (
    ARMS,
    BANDS,
    DISPLAY_NAMES,
    GROUPS,
    TABLES,
    folder,
)
from hierarchical_world_model.comparison.paired_playback import FONT, vehicle
from hierarchical_world_model.comparison.paired_report import BLUE, ORANGE, matrix
from tools.figure_paths import research_figure_directory, save_research_figure
from tools.plot_style import PAPER_INK as INK
from tools.plot_style import manuscript_pyplot

FIG = research_figure_directory(TABLES)
LABELS = [
    "highD · CaRL",
    "highD · Diffusion Planner",
    "exiD · CaRL",
    "rounD · Flow-Planner",
    "inD · VectorPlanner",
]
plt = manuscript_pyplot()


def setup():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    link = TABLES / "figures"
    if not link.exists():
        link.symlink_to(os.path.relpath(FIG, TABLES), target_is_directory=True)
    assert link.resolve() == FIG.resolve()


def save(fig, name):
    save_research_figure(
        fig,
        FIG / f"{name}.png",
        bbox_inches="tight",
        pad_inches=0.1,
        facecolor="white",
    )
    plt.close(fig)


def compression():
    data = pd.read_csv(TABLES / "quantization.csv")
    path = TABLES / "convergence.csv"
    steps = pd.read_csv(path) if path.exists() else None
    rows = 1 if steps is None else 2
    fig, axes = plt.subplots(
        rows, 4, figsize=(7.45, 2.45 * rows), layout="constrained", squeeze=False
    )
    for ax, d in zip(axes[0], DOMAINS, strict=True):
        x = data[data.domain == d]
        ax.plot(range(5), x.rmse_m, color=BLUE, lw=2)
        ax.set_xticks(range(5), x.m)
        ax.set_xlabel("Representatives per group")
        ax.set_ylim(0, x.rmse_m.max() * 1.16)
        ax.set_title(d, fontweight="bold", fontsize=10)
        ax.grid(axis="y", alpha=0.18)
    axes[0, 0].set_ylabel("Train whole-path RMSE (m)")
    if steps is not None:
        for ax, d in zip(axes[1], DOMAINS, strict=True):
            x = steps[steps.domain == d]
            ax.plot(range(5), x.agreement_vs_64, color=ORANGE, lw=2)
            ax.axhline(0.99, color=BLUE, lw=1, alpha=0.7)
            ax.set_xticks(range(5), x.m)
            ax.set_xlabel("Representatives per group")
            ax.set_ylim(min(0.9, x.agreement_vs_64.min() - 0.01), 1.005)
            ax.grid(axis="y", alpha=0.18)
        axes[1, 0].set_ylabel("Val decision agreement with 64")
    fig.suptitle(
        "Codebook resolution    /    Heading errors use a 2 m lever arm", fontsize=11
    )
    save(fig, "quantization")


def arm_table(data, metric, columns, order):
    """Keep the names and row order of the experiment that produced the table."""
    labels = data[["arm", "display_name_en"]].drop_duplicates()
    names = labels.set_index("arm", verify_integrity=True).display_name_en
    values = data.pivot(index="arm", columns=columns, values=metric)
    return values.loc[names.index, order].set_axis(names, axis="index")


def validation():
    data = pd.read_csv(TABLES / "validation.csv").query("panel=='Val'")
    fig, axes = plt.subplots(4, 1, figsize=(8.6, 9.8), layout="constrained")
    for ax, key, title, color in zip(
        axes.flat,
        ["ade_m", "response_rate", "delay_frames", "wall_ratio"],
        [
            "Neutral ADE (m)",
            "Response rate",
            "Mean response delay (frames)",
            "Wall time relative to the 16-pair baseline",
        ],
        [BLUE, BLUE, ORANGE, ORANGE],
        strict=True,
    ):
        x = arm_table(data, key, "domain", list(DOMAINS))
        matrix(ax, x, title, color, percent=key == "response_rate")
    save(fig, "validation")


def spatial():
    table = pd.read_csv(TABLES / "spatial.csv")
    x = arm_table(table, "added", "domain", ["exiD", "rounD", "inD"])
    x.columns = ["exiD  (804)", "rounD  (1,130)", "inD  (218)"]
    fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
    matrix(ax, x, "Additional handovers in spatial controls", ORANGE)
    save(fig, "spatial")


def mechanism():
    table = pd.read_csv(TABLES / "mechanism.csv").query("panel=='M2'")
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.2), layout="constrained")
    for ax, key, title, color in zip(
        axes,
        ["collisions", "handovers"],
        ["Collisions per 1,024 scenarios", "Neighbour handovers per 1,024 scenarios"],
        [ORANGE, BLUE],
        strict=True,
    ):
        x = arm_table(table, key, ["domain", "planner"], GROUPS)
        x.columns = [
            "highD\nCaRL",
            "highD\nDiffusion Planner",
            "exiD\nCaRL",
            "rounD\nFlow-Planner",
            "inD\nVectorPlanner",
        ]
        matrix(ax, x, title, color)
    save(fig, "mechanism")
    bands = pd.read_csv(TABLES / "risk_states.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.7), layout="constrained")
    for i, (key, title, color) in enumerate(
        [
            ("tracking", "Reference", BLUE),
            ("adjustment", "Adjustment", ORANGE),
            ("transfer", "Handover", BLUE),
        ]
    ):
        x = bands.pivot(
            index=["domain", "planner"], columns="band", values=key + "_rate"
        ).loc[GROUPS, BANDS[:4]]
        x.index = LABELS if i == 0 else [""] * len(x)
        x.columns = ["B0", "B1′", "B2", "B3"]
        matrix(axes[i], x, title, color, percent=True)
    fig.suptitle(
        f"{DISPLAY_NAMES[ARMS[4]]}    /    Share of eligible decisions by risk band",
        fontsize=11,
    )
    save(fig, "risk_states")
    data = pd.read_csv(TABLES / "policy_reversal.csv")
    fig, ax = plt.subplots(figsize=(9.0, 3.0), layout="constrained")
    worlds = ["Det", "Emp", *[w for w in data.world.unique() if w not in ("Det", "Emp")]]
    x = data.pivot(index="world", columns="policy", values="violations").loc[
        worlds, ["Base", "conservative", "B"]
    ]
    x.index = [DISPLAY_NAMES[a] for a in x.index]
    x.columns = ["Base", "Conservative", "Continuation B"]
    matrix(
        ax,
        x,
        "highD Diffusion Planner    /    Violations per 1,024 scenarios",
        ORANGE,
    )
    save(fig, "policy_reversal")


MODE_ORDER = ["R", "A", "Route-IDM", "Det", "Emp", ARMS[1], ARMS[2], ARMS[4]]


def factual_accuracy():
    table = pd.read_csv(TABLES / "factual_accuracy.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), layout="constrained")
    width = 0.38
    for ax, d in zip(axes.flat, DOMAINS, strict=True):
        sub = table[table.domain == d].set_index("mode")
        x = sub.loc[[m for m in MODE_ORDER if m in sub.index]]
        pos = np.arange(len(x))
        for shift, key, color, label in (
            (-width / 2, "ade", BLUE, "ADE"),
            (width / 2, "fde", ORANGE, "FDE"),
        ):
            bars = ax.bar(pos + shift, x[key], width, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        ax.set_xticks(pos, [DISPLAY_NAMES[m].replace(" (", "\n(") for m in x.index], rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0, max(x.ade.max(), x.fde.max()) * 1.18)
        ax.set_title(d, fontweight="bold", fontsize=10)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylabel("Position error (m)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Held-out Test neighbour reconstruction error", fontsize=11)
    save(fig, "factual_accuracy")


def marginal_jsd():
    table = pd.read_csv(TABLES / "marginal_jsd.csv")
    features = ["speed", "acceleration", "gap", "headway", "ttc"]
    names = ["Speed", "Accel.", "Gap", "Headway", "TTC"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.4), layout="constrained")
    for ax, d in zip(axes.flat, DOMAINS, strict=True):
        sub = table[table.domain == d].pivot(index="mode", columns="feature", values="jsd_nats")
        x = sub.loc[[m for m in MODE_ORDER if m in sub.index], features]
        x.index = [DISPLAY_NAMES[m] for m in x.index]
        x.columns = names
        matrix(ax, x, f"{d}    /    6 s marginal JSD to held-out recordings (nats)",
               ORANGE, limit=table.jsd_nats.max())
    save(fig, "marginal_jsd")


def playback_data():
    import torch

    from hierarchical_world_model.src.scene_geometry import torch_map_lane_geometry

    torch.set_num_threads(1)
    dest = folder("highD")
    rule = val.chosen("highD")
    decisions_path = dest / f"{ARMS[4]}_decisions.csv.gz"
    adjusted = pd.DataFrame()
    if decisions_path.exists():
        log = pd.read_csv(decisions_path)
        adjusted = log[log.script & log.executed]
    actors = pd.read_csv(dest / "actors.csv")
    if len(adjusted):
        pair = [ARMS[3], ARMS[4]]
        item = adjusted.iloc[0]
    else:
        pair = [ARMS[1], ARMS[2]]
        pivot = actors.pivot(
            index=["window", "slot"], columns="arm", values="ownership"
        ).fillna(-1)
        changed = pivot[pivot[pair[0]] != pivot[pair[1]]]
        item = (changed if len(changed) else pivot).reset_index().iloc[0]
    uid = item.window
    roster = pd.read_csv(dest.parent / "branches/roster.csv")
    runs = val.Run("highD", roster[roster.window == uid].to_dict("records"))
    runs.evaluate("R", None)
    index, slots = runs.cases[0]
    _, arrays, rows, *_ = val.val.branches.bridge._DATA
    centers, present, widths = torch_map_lane_geometry(
        *[
            torch.tensor(arrays[k][rows[[index]]])
            for k in ("map_polylines", "map_polyline_valid")
        ]
    )
    lanes = sorted(
        set(
            np.round(
                [
                    (float(c) + sign * float(w) / 2)
                    for c, w in zip(centers[present], widths[present], strict=True)
                    for sign in (-1, 1)
                ],
                3,
            )
        )
    )
    focus = list(slots).index(item.slot) if len(adjusted) else item.slot
    rows = []
    for arm in pair:
        _, raw, _, events = runs.evaluate(arm, val.settings(rule)[arm])
        check = actors[(actors.arm == arm) & (actors.window == uid)]
        np.testing.assert_array_equal(raw.ownership.values, check.ownership.values)
        trace = runs.traces[uid][arm][1]
        moves = {
            (r.frame, r.slot)
            for r in events[events.script & events.executed].itertuples()
        }
        for f, states in enumerate(trace.states):
            for i, ((x, y, yaw, v), (length, width)) in enumerate(
                zip(states, runs.sizes[uid], strict=True)
            ):
                rows.append(
                    dict(
                        window=uid,
                        frame=f,
                        arm=arm,
                        slot=i,
                        x=x,
                        y=y,
                        yaw=yaw,
                        speed=v,
                        length=length,
                        width=width,
                        focus=i == focus,
                        owned=bool(i and f and trace.owned[f - 1, i - 1]),
                        adjusted=(f - 1, slots[i]) in moves,
                        acceleration=(
                            trace.action[f - 1, i - 1, 0] if f and i else np.nan
                        ),
                        contact=bool(f and trace.contact[f - 1]),
                        boundaries=" ".join(map(str, lanes)),
                    )
                )
    pd.DataFrame(rows).to_csv(TABLES / "playback.csv", index=False)


def playback():
    data = pd.read_csv(TABLES / "playback.csv")
    title = ImageFont.truetype(str(FONT / "Timesbd.TTF"), 25)
    text = ImageFont.truetype(str(FONT / "Times.TTF"), 21)
    frames = []
    lanes = np.fromstring(data.boundaries.iloc[0], sep=" ")
    for f, t in data.groupby("frame"):
        im = Image.new("RGB", (1100, 600), "white")
        draw = ImageDraw.Draw(im)
        draw.text((24, 13), "highD    /    Val     " + t.window.iloc[0], INK, title)
        draw.text(
            (1076, 14),
            f"{'Shared prefix' if f<25 else 'Scripted branch'}     {f/25:.2f} s",
            INK,
            text,
            anchor="ra",
        )
        for j, (arm, x) in enumerate(t.groupby("arm", sort=False)):
            mid = 180 + 245 * j
            target = x[x.focus].iloc[0]
            origin = x[x.slot == 0].iloc[0]
            cx = (origin.x + target.x) / 2
            cy = (origin.y + target.y) / 2
            scale = min(14.0, 870 / (abs(origin.x - target.x) + 10))

            def point(a, b):
                return round(550 + scale * (a - cx)), round(mid - scale * (b - cy))

            draw.rectangle((20, mid - 87, 1080, mid + 87), "#eff4f8")
            draw.text((24, mid - 126), DISPLAY_NAMES[arm], INK, title)
            status = (
                "Autonomous"
                if target.owned
                else "Adjusted" if target.adjusted else "Tracking"
            )
            if f:
                status += f"      {target.acceleration:+.2f} m/s²"
            draw.text((1076, mid - 124), status, INK, text, anchor="ra")
            for level in lanes:
                y = point(cx, level)[1]
                if abs(mid - y) < 86:
                    for pos in range(22, 1050, 44):
                        draw.line((pos, y, pos + 24, y), "#bdcfdc", 2)
            for p in x.itertuples():
                if abs(point(p.x, p.y)[1] - mid) < 65:
                    vehicle(
                        draw,
                        point,
                        p,
                        BLUE if not p.slot else ORANGE if p.focus else "#8c9ead",
                        p.focus,
                    )
        draw.text(
            (22, 555),
            "Blue     Ego                 Orange     Focal neighbour                 Grey     Other traffic",
            INK,
            text,
        )
        frames.append(im.quantize(colors=128))
    frames[0].save(
        FIG / "playback.gif",
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
    )


if __name__ == "__main__":
    setup()
    compression()
    validation()
    spatial()
    mechanism()
    if (TABLES / "factual_accuracy.csv").exists():
        factual_accuracy()
        marginal_jsd()
    if not (TABLES / "playback.csv").is_file():
        playback_data()
    playback()
