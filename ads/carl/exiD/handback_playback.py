"""Play the first verified finite correction of a collision in the repair ledger."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from ads.carl.exiD import handback_pilot as pilot
from ads.comparison.protocol import sha256
from hierarchical_world_model.comparison.paired_playback import (
    BLUE,
    FONT,
    INK,
    ORANGE,
    vehicle,
)

FIGURES = Path("figures/ads/exiD/carl/handback")
ARMS = ("Original student", "Verified handback")
BG = "#F3F7FA"


def trajectories():
    cases = pilot.register()
    table = pd.read_csv(
        pilot.OUT / "handback_choices.csv",
        dtype={"instance_id": str, "trace_sha256": str},
    )
    matches = table.query("arm=='minimal' and found and collision")
    row = cases[cases.instance_id.isin(matches.instance_id)].iloc[0].to_dict()
    key = row["instance_id"]
    meta = matches.set_index("instance_id").loc[key]
    path = pilot.CASES / key / "minimal.npz"
    assert sha256(path) == meta.trace_sha256
    pilot.initialize()
    item = pilot.native.entry(row, pilot.obs)
    experiment = pilot.native.Experiment(item, pilot.assets, pilot.policy)
    base = experiment.base
    assert base.frame == row["ads_steps"] and base.first_contact_frame[0] >= 0
    with np.load(path) as archive:
        corrected = dict(archive)
    assert pilot.native.digest(corrected) == meta.digest
    start, end = int(meta.frame), int(meta.returned)
    assert 0 <= start < end < len(corrected["commands"])
    np.testing.assert_array_equal(
        base.trace[: start + 1], corrected["trace"][: start + 1]
    )
    records = []
    for name, states, present in (
        (ARMS[0], base.trace[: base.frame + 1], base.present[: base.frame + 1]),
        (ARMS[1], corrected["trace"], corrected["present"]),
    ):
        for frame, poses in enumerate(states):
            for slot in np.flatnonzero(present[frame]):
                x, y, yaw, speed = poses[slot, :4]
                length, width = base.size[slot]
                records.append(
                    {
                        "instance_id": key,
                        "arm": name,
                        "frame": frame,
                        "slot": slot,
                        "x": x,
                        "y": y,
                        "yaw": yaw,
                        "speed": speed,
                        "length": length,
                        "width": width,
                        "mode": meta["mode"],
                        "decisions": int(meta["count"]),
                        "start": start,
                        "returned": end,
                        "active": name == ARMS[1] and start <= frame < end,
                        "contact": name == ARMS[0] and frame == base.frame,
                    }
                )
    data = pd.DataFrame(records)
    data.to_csv(pilot.OUT / "handback_playback.csv", index=False)
    return data, item[1].graph


def render(data, graph, *, output=FIGURES):
    title = ImageFont.truetype(str(FONT / "Timesbd.TTF"), 27)
    text = ImageFont.truetype(str(FONT / "Times.TTF"), 23)
    small = ImageFont.truetype(str(FONT / "Times.TTF"), 20)
    first = data.iloc[0]
    start, end = first.start, first.returned
    initial = data[(data.frame == 0) & (data.slot == 0)].iloc[0]
    c, s = np.cos(initial.yaw), np.sin(initial.yaw)
    rotate = np.array([[c, s], [s, -c]])
    lanes = [
        np.asarray(l.polygon.exterior.coords)
        for l in graph.lanes.values()
        if l.polygon.geom_type == "Polygon"
    ]
    frames = []
    stop = int(data[data.contact].frame.min())
    for f, t in data.groupby("frame"):
        im = Image.new("RGB", (1120, 680), "white")
        d = ImageDraw.Draw(im)
        d.text(
            (28, 15),
            "exiD   /   CaRL       Collision and verified return to student control",
            INK,
            title,
        )
        d.text((1090, 17), f"{f/25:.2f} s", INK, title, anchor="ra")
        ego = t[(t.slot == 0) & (t.arm == ARMS[1])].iloc[0]
        origin = np.array([ego.x, ego.y])
        for i, arm in enumerate(ARMS):
            top = 100 + i * 264
            panel = Image.new("RGB", (1064, 202), BG)
            g = ImageDraw.Draw(panel)
            a = t[t.arm == arm]
            d.text((28, top - 33), arm, INK, title)
            if a.empty:
                d.text(
                    (1090, top - 31),
                    f"Terminated at {stop/25:.2f} s",
                    INK,
                    text,
                    anchor="ra",
                )
                g.text((532, 101), "Episode ended at contact", INK, text, anchor="mm")
            else:
                active = a.active.any()
                status = (
                    "Contact" if a.contact.any() else "Teacher" if active else "Student"
                )
                v = a[a.slot == 0].speed.iloc[0]
                d.text(
                    (1090, top - 31),
                    f"{status}       {v:.1f} m/s",
                    ORANGE if active else INK,
                    text,
                    anchor="ra",
                )
                offset = np.array([430, 101])
                scale = 10.0

                def point(x, y, origin=origin, offset=offset, scale=scale):
                    return tuple((np.array([x, y]) - origin) @ rotate * scale + offset)

                for boundary in lanes:
                    polygon = (boundary - origin) @ rotate * scale + offset
                    if (polygon.max(0) < 0).any() or (
                        polygon.min(0) > panel.size
                    ).any():
                        continue
                    g.polygon(
                        [tuple(p) for p in polygon],
                        "#E1EAF1",
                        outline="#B2C6D6",
                        width=1,
                    )
                for pose in a.sort_values("slot", ascending=False).itertuples():
                    color = (
                        (ORANGE if active else BLUE) if pose.slot == 0 else "#849FB3"
                    )
                    vehicle(g, point, pose, color, pose.slot == 0)
            im.paste(panel, (28, top))
        right = 1092

        def xpos(frame, right=right):
            return 28 + (right - 28) * frame / 149

        d.rectangle((28, 604, right, 616), "#D9E6F0")
        d.rectangle((xpos(start), 604, xpos(end), 616), ORANGE)
        d.line((xpos(f), 598, xpos(f), 622), INK, width=3)
        d.text(
            (28, 634),
            f"Teacher   {first['mode']}     /     {first.decisions} native decision"
            + ("s" if first.decisions > 1 else ""),
            INK,
            small,
        )
        d.text(
            (right, 634),
            f"Takeover   {start/25:.2f} s       Return   {end/25:.2f} s",
            INK,
            small,
            anchor="ra",
        )
        frames.append(im)
    output.mkdir(parents=True, exist_ok=True)
    file = output / "handback_playback.gif"
    frames[0].save(
        file,
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
        optimize=False,
    )
    with Image.open(file) as im:
        assert im.n_frames == len(frames)
    print(file, len(frames), start, end, stop)


if __name__ == "__main__":
    torch.set_num_threads(1)
    render(*trajectories())
