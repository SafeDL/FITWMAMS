"""Plot recorded states from a repeat of the first changed highD Val script."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from hierarchical_world_model.comparison import paired_validation as val
from hierarchical_world_model.comparison.paired_report import (
    BLUE,
    FIGURES,
    ORANGE,
    TABLES,
)

FONT = Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman"
INK = "#173149"
ARMS = ("Emp", "Paired-Emp")


class Replay(val.Run):
    def record(self, key, mode, neutral, script, sizes):
        super().record(key, mode, neutral, script, sizes)
        self.sizes = sizes


def trajectories():
    folder = val.folder("highD")
    tables = [pd.read_csv(folder / (a + "_actors.csv")) for a in ARMS]
    a, b = tables
    assert a[["window", "slot"]].equals(b[["window", "slot"]])
    changed = a.ownership.fillna(-1) != b.ownership.fillna(-1)
    chosen = a[changed].iloc[0]
    uid = chosen.window
    roster = val.register("highD")
    run = Replay("highD", roster[roster.window == uid].to_dict("records"))
    run.evaluate("R", None)
    trajectories = []
    for arm, table, rule in zip(ARMS, tables, (None, val.chosen("highD")), strict=True):
        raw = run.evaluate(arm, rule)[1]
        np.testing.assert_array_equal(
            raw.ownership.to_numpy(), table[table.window == uid].ownership.to_numpy()
        )
        trace = run.traces[uid][arm][1]
        for f, states in enumerate(trace.states):
            for i, ((x, y, yaw, v), (length, width)) in enumerate(
                zip(states, run.sizes, strict=True)
            ):
                trajectories.append(
                    {
                        "window": uid,
                        "frame": f,
                        "arm": arm,
                        "slot": i,
                        "x": x,
                        "y": y,
                        "yaw": yaw,
                        "speed": v,
                        "length": length,
                        "width": width,
                        "owned": bool(i and f > 0 and trace.owned[f - 1, i - 1]),
                        "contact": bool(f and trace.contact[f - 1]),
                        "focus": i == chosen.slot,
                    }
                )
    data = pd.DataFrame(trajectories)
    data.to_csv(TABLES / "paired_playback.csv", index=False)
    return data


def vehicle(draw, point, pose, fill, focus):
    l, w = pose.length / 2, pose.width / 2
    c, s = np.cos(pose.yaw), np.sin(pose.yaw)

    def loc(x, y):
        return point(pose.x + c * x - s * y, pose.y + s * x + c * y)

    pts = [
        loc(x * l, y * w)
        for x, y in ((-1, -1), (0.78, -1), (1, -0.6), (1, 0.6), (0.78, 1), (-1, 1))
    ]
    draw.polygon(pts, fill, outline=INK if focus else fill, width=3)
    draw.polygon(
        [
            loc(x * l, y * w)
            for x, y in ((0.28, -0.72), (0.56, -0.6), (0.56, 0.6), (0.28, 0.72))
        ],
        "#E1EDF4",
    )


def render(data):
    title = ImageFont.truetype(str(FONT / "Timesbd.TTF"), 26)
    text = ImageFont.truetype(str(FONT / "Times.TTF"), 21)
    frames = []
    for f, t in data.groupby("frame"):
        im = Image.new("RGB", (1100, 610), "white")
        d = ImageDraw.Draw(im)
        d.text((24, 15), "highD   /   Val cut-in     " + t.window.iloc[0], INK, title)
        d.text(
            (1075, 17),
            f"{'Stimulus' if f>=25 else 'Shared prefix'}      {f/25:.2f} s",
            INK,
            text,
            anchor="ra",
        )
        origin = t[t.slot == 0].x.iloc[0]
        for i, arm in enumerate(ARMS):
            part = t[t.arm == arm]
            y = 58 + 245 * i
            d.text((24, y), arm, INK, title)
            state = (
                "Response active"
                if part[part.focus].owned.any()
                else "Tracking reference"
            )
            if part.contact.any():
                state += "     /     Contact"
            d.text((1075, y + 2), state, INK, text, anchor="ra")
            mid = y + 132
            d.rectangle((22, mid - 94, 1078, mid + 94), "#F0F4F7")

            def point(x, y, mid=mid, origin=origin):
                return (round(550 + 13 * (x - origin)), round(mid - 13 * y))

            for j in range(-2, 2):
                for x in range(int(origin // 6) * 6 - 36, int(origin // 6) * 6 + 38, 6):
                    d.line(
                        (point(x, 3.5 * j + 1.75), point(x + 3, 3.5 * j + 1.75)),
                        "#D7E1E9",
                        2,
                    )
            for p in part.itertuples():
                vehicle(
                    d,
                    point,
                    p,
                    BLUE if not p.slot else ORANGE if p.owned else "#8C9EAD",
                    p.focus,
                )
        for x, c, label in [
            (25, BLUE, "Ego"),
            (175, "#8C9EAD", "Reference"),
            (380, ORANGE, "Responding"),
            (619, INK, "Outlined vehicle = focal neighbour"),
        ]:
            d.rectangle((x, 563, x + 28, 579), c)
            d.text((x + 39, 558), label, INK, text)
        frames.append(im.quantize(colors=128))
    FIGURES.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        FIGURES / "paired_playback.gif",
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    render(trajectories())
