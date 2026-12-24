"""Render matched ADS trajectories for supplementary figures at the original 25 Hz."""

import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

from ads.comparison import restore_replays as archive
from ads.comparison.paired_replays import (
    FIG,
    INTERVAL,
    PANELS,
    RED,
    TITLES,
    read_states,
)
from ads.comparison.replay_scene import Scene
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_FIGURE_DPI,
    PAPER_GRID,
    PAPER_INK,
    PAPER_MUTED,
    PAPER_ORANGE_DARK,
    manuscript_pyplot,
)

WIDTH = round(IEEE_DOUBLE_WIDTH * PAPER_FIGURE_DPI)
MARGIN, GUTTER, HEAD, STRIP = 36, 36, 106, 80
HEIGHTS = {"highD": 420, "exiD": 526, "rounD": 842, "inD": 804}
SEARCH = {
    "carl_guided_tail": "Basic search",
    "carl_adaptive_expanded_tail": "Full-budget adaptive search",
    "carl_adaptive_matched_tail": "Equal-cost adaptive search",
    "recent": "Equal-cost adaptive search",
}


@dataclass
class Case:
    path: Path
    title: str
    condition: str
    names: tuple
    metadata: tuple | None
    tracks: list
    handback: tuple | None = None

    @property
    def frames(self):
        return max(map(len, self.tracks))

    @property
    def domain(self):
        return self.path.parts[0]

    @property
    def output(self):
        name = re.sub(r"_[0-9a-f]{12}\.gif$", ".gif", self.path.name)
        return FIG / self.path.parent.parent / "publication" / name


def load_case(row, relative, staging):
    domain, model, path, uid, metadata = archive.verified_job(row, staging)
    pairs = read_states(domain, path, uid, metadata)
    if ";".join(name for name, _ in pairs) != row["arms"]:
        raise ValueError(f"Changed arm order: {relative}")
    tracks = [t for _, t in pairs]
    planner = "Flow-Planner" if model == "flow_planner" else TITLES[model]
    if path.stem.startswith("challenge_"):
        names = ("Base", "Verified response")
        condition = "Development challenge"
    elif path.stem == "frames":
        names = ("Base", "Verified correction")
        condition = "Correction demonstration"
    else:
        names = ("Base", "Natural-Keep-Only", "Fine-tuned") if len(tracks) == 3 else ("Base", "Fine-tuned")
        condition = PANELS[path.stem.split("_")[0]]
        if domain == "highD":
            condition += "   ·   " + SEARCH[pairs[1][0]]
            names = ("Base", "Fine-tuned with brake retention")
    case = Case(relative, f"{domain}   ·   {planner}", condition, names, metadata, tracks)
    if case.frames != int(row["frames"]) or not np.isclose(
        (case.frames - 1) * INTERVAL, float(row["seconds"])
    ):
        raise ValueError(f"Changed timing: {relative}")
    return case


def handback_case():
    table = pd.read_csv(archive.HANDBACK / "handback_playback.csv", float_precision="round_trip")
    metadata = archive.verified_handback(table)
    first = table.iloc[0]
    tracks = []
    for arm in ("Original student", "Verified handback"):
        data = table[table.arm == arm]
        state = np.full((data.frame.max() + 1, data.slot.max() + 1, 9), np.nan)
        state[data.frame, data.slot, :6] = data[["x", "y", "yaw", "length", "width", "speed"]]
        # Contact was logged per episode. This table does not identify the other vehicle.
        state[data.frame, data.slot, 6:] = 0
        state[data.frame, data.slot, 7] = data.contact & data.slot.eq(0)
        if not np.isfinite(state[:, 0]).all():
            raise ValueError("Incomplete handback trace")
        tracks.append(state)
    return Case(
        Path("exiD/carl/handback/handback_playback.gif"),
        "exiD   ·   CaRL",
        "Control handback",
        ("Original policy", "Verified handback"),
        metadata,
        tracks,
        (int(first.start), int(first.returned)),
    )


def cases(staging):
    for row, relative in archive.receipts():
        yield load_case(row, relative, staging)
    yield handback_case()


def event(case, i, t):
    states = case.tracks[i]
    contact, departure = states[t, 0, 7:]
    if contact or departure:
        flag = "Contact" if contact else "Off-road"
        if (
            contact
            and case.domain == "highD"
            and ("carl" in case.path.parts or "challenge" in case.path.parts)
        ):
            flag = "Crash flag"
        joiner = "  " if len(case.tracks) == 3 else " at "
        return f"{flag}{joiner}{t * INTERVAL:.2f} s", RED
    if case.handback and i == 1:
        start, end = case.handback
        if t >= end:
            return f"Control returned at {end * INTERVAL:.2f} s", PAPER_BLUE_DARK
        if t >= start:
            return "Teacher control", PAPER_ORANGE_DARK
    if t + 1 == len(states) < case.frames:
        return f"End at {t * INTERVAL:.2f} s", PAPER_MUTED
    return "", PAPER_INK


class Layout:
    """The same measured axes and text artists drive the GIF and its typesetting check."""

    def __init__(self, case):
        self.case = case
        self.plt = manuscript_pyplot()
        n = len(case.tracks)
        rows, cols = (n, 1) if case.domain in {"highD", "exiD"} else (1, n)
        w = (WIDTH - 2 * MARGIN - (cols - 1) * GUTTER) // cols
        h = HEIGHTS[case.domain]
        self.scene = Scene(case.domain, case.metadata, case.tracks, (w, h))
        self.height = HEAD + rows * (STRIP + h) + MARGIN
        self.fig = self.plt.figure(
            figsize=(IEEE_DOUBLE_WIDTH, self.height / PAPER_FIGURE_DPI), dpi=PAPER_FIGURE_DPI
        )
        grid = self.fig.add_gridspec(
            rows,
            cols,
            left=MARGIN / WIDTH,
            right=1 - MARGIN / WIDTH,
            top=1 - (HEAD + STRIP) / self.height,
            bottom=MARGIN / self.height,
            wspace=GUTTER / w,
            hspace=STRIP / h,
        )
        self.axes, self.origins, self.labels, self.metrics, self.paths = [], [], [], [], []
        for i, (name, track) in enumerate(zip(case.names, case.tracks, strict=True)):
            ax = self.fig.add_subplot(grid[i])
            ax.set_axis_off()
            self.axes.append(ax)
            x, y = MARGIN + i % cols * (w + GUTTER), HEAD + STRIP + i // cols * (h + STRIP)
            self.origins.append((x, y))
            middle = y - STRIP / 2
            label_size, value_size, gap = (9, 8, 134) if n == 3 else (9.5, 8.5, 176)
            self.labels.append(self.text(x, middle, f"({chr(97 + i)})  {name}", label_size, bold=True))
            # Align on the units so that adding a digit does not shift either column.
            status = self.text(x + w - (0 if n == 3 else 374), middle, "", value_size, right=True, bold=True)
            speed = self.text(x + w - gap, middle, "", value_size, right=True, color=PAPER_MUTED)
            distance = self.text(x + w, middle, "", value_size, right=True, color=PAPER_MUTED)
            self.metrics.append((status, speed, distance))
            self.paths.append(np.r_[0, np.cumsum(np.linalg.norm(np.diff(track[:, 0, :2], axis=0), axis=1))])
        title = self.text(MARGIN, 54, case.title, 12.5, bold=True)
        split = MARGIN + title.get_window_extent().width + 40
        self.line([split, split], [31, 76], PAPER_GRID, 0.8)
        self.condition = self.text(split + 40, 54, case.condition, 9.5, color=PAPER_MUTED)
        meters = 10 if rows > 1 else 5
        end = WIDTH - MARGIN - 330
        start = end - meters * self.scene.ppm
        self.scale_start = start
        self.line([start, start, end, end], [45, 58, 58, 45], PAPER_MUTED, 0.8)
        self.text(end + 20, 54, f"{meters} m", 8.5, color=PAPER_MUTED)
        self.clock = self.text(WIDTH - MARGIN, 54, "", 11.5, bold=True, right=True)
        self.line([MARGIN, WIDTH - MARGIN], [HEAD, HEAD], PAPER_GRID, 0.9)
        self.rule = self.line([MARGIN, MARGIN], [HEAD, HEAD], PAPER_BLUE_DARK, 0.9)
        if case.handback:
            x0, x1 = (self.cursor(t) for t in case.handback)
            self.line([x0, x1], [HEAD, HEAD], PAPER_ORANGE_DARK, 1.9)
        self.frozen = {}

    def cursor(self, tick):
        return MARGIN + (WIDTH - 2 * MARGIN) * tick / (self.case.frames - 1)

    def text(self, x, y, value, size, *, color=PAPER_INK, bold=False, right=False):
        return self.fig.text(
            x / WIDTH,
            1 - y / self.height,
            value,
            fontsize=size,
            color=color,
            ha="right" if right else "left",
            va="center",
            weight="bold" if bold else "normal",
        )

    def line(self, xs, ys, color, width):
        line = Line2D(
            np.array(xs) / WIDTH,
            1 - np.array(ys) / self.height,
            transform=self.fig.transFigure,
            color=color,
            linewidth=width,
            solid_capstyle="butt",
        )
        self.fig.add_artist(line)
        return line

    def update(self, tick):
        self.clock.set_text(f"{tick * INTERVAL:.2f} s")
        self.rule.set_xdata([MARGIN / WIDTH, self.cursor(tick) / WIDTH])
        for i, (metrics, track) in enumerate(zip(self.metrics, self.case.tracks, strict=True)):
            t = min(tick, len(track) - 1)
            status, speed, distance = metrics
            label, color = event(self.case, i, t)
            status.set_text(label)
            status.set_color(color)
            compact = bool(label) and len(self.axes) == 3
            speed.set_text("" if compact else f"{track[t, 0, 5]:.1f} m/s")
            distance.set_text("" if compact else f"{self.paths[i][t]:.1f} m")
            x = self.labels[i].get_window_extent().x1
            for artist in metrics:
                if artist.get_text():
                    box = artist.get_window_extent()
                    if box.x0 - x < 24:
                        raise ValueError(f"Panel text collision: {self.case.path} at {tick}")
                    x = box.x1

    def panel(self, i, tick):
        end = len(self.case.tracks[i]) - 1
        if tick < end:
            return self.scene.frame(i, tick)
        if i not in self.frozen:
            self.frozen[i] = self.scene.frame(i, end)
        return self.frozen[i]

    def frame(self, tick):
        self.update(tick)
        self.fig.canvas.draw()
        picture = Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())).convert("RGB")
        for i, xy in enumerate(self.origins):
            picture.paste(self.panel(i, tick), xy)
        return picture

    def audit(self):
        tick = self.case.frames - 1
        self.update(tick)
        artists = [ax.imshow(self.panel(i, tick), aspect="auto") for i, ax in enumerate(self.axes)]
        self.fig.canvas.draw()
        if self.condition.get_window_extent().x1 + 32 > self.scale_start:
            raise ValueError(f"Insufficient header space: {self.case.path}")
        for ax, (x, y) in zip(self.axes, self.origins, strict=True):
            np.testing.assert_allclose(
                ax.bbox.bounds, (x, self.height - y - self.scene.size[1], *self.scene.size), atol=1e-5
            )
        alignment = require_panel_alignment(self.fig, axes=self.axes, strict=True)
        audit_manuscript_render(self.fig, self.case.path.stem)
        for artist in artists:
            artist.remove()
        return alignment


def palette(layout):
    """Quantize with one palette throughout, including paint, text and terminal flags."""
    samples = Image.new("RGB", (WIDTH, 3 * layout.height))
    for i, tick in enumerate((0, layout.case.frames // 2, layout.case.frames - 1)):
        samples.paste(layout.frame(tick), (0, i * layout.height))
    # Reserve index 255 for unchanged pixels after the first frame.
    colors = samples.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    # Pillow's RGB lookup rounds to 6 bits per channel. Restore the dominant fills
    # (especially paper white) in the indexed output without changing the lookup.
    table = np.array(colors.getpalette(), dtype=np.uint8).reshape(-1, 3)
    common = sorted(samples.getcolors(maxcolors=2**18) or [], reverse=True)[:32]
    if not common:
        raise ValueError("Unexpectedly complex scene palette")
    strip = Image.new("RGB", (len(common), 1))
    strip.putdata([rgb for _, rgb in common])
    ids = strip.quantize(palette=colors, dither=Image.Dither.NONE).tobytes()
    for index, (_, rgb) in reversed(list(zip(ids, common, strict=True))):
        # Keep the mapping one-to-one for the GIF encoder.
        table[np.all(table == rgb, axis=1)] = table[index]
        table[index] = rgb
    return colors, table.tobytes() + bytes(3)


def render(case):
    cv2.setNumThreads(1)
    layout = Layout(case)
    try:
        layout.audit()
        colors, table = palette(layout)
        frames = [
            layout.frame(t).quantize(palette=colors, dither=Image.Dither.NONE) for t in range(case.frames)
        ]
        for frame in frames:
            frame.putpalette(table)
    finally:
        layout.plt.close(layout.fig)
    dest = case.output
    dest.parent.mkdir(exist_ok=True, parents=True)
    durations = [40] * len(frames)
    if not case.handback:
        durations[-1] = 840
    with TemporaryDirectory(dir=dest.parent, prefix=".pending-") as folder:
        tmp = Path(folder) / dest.name
        frames[0].save(
            tmp,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            disposal=1,
            loop=0,
            transparency=255,
            optimize=True,
            palette=table,
        )
        with Image.open(tmp) as image:
            if image.n_frames != case.frames or image.size != (WIDTH, layout.height):
                raise ValueError(f"Frame mismatch: {dest}")
            for tick, duration in enumerate(durations):
                image.seek(tick)
                image.load()
                decoded = image.convert("RGB")
                if tick == 0 and decoded.getpixel((0, 0)) != (255, 255, 255):
                    raise ValueError(f"Paper white changed: {dest}")
                if decoded.tobytes() != frames[tick].convert("RGB").tobytes():
                    raise ValueError(f"Incomplete GIF update at {tick} in {dest}")
                if image.info["duration"] != duration:
                    raise ValueError(f"Timing changed at {tick} in {dest}")
        tmp.replace(dest)
    return dest


def main():
    with TemporaryDirectory() as folder:
        batch = list(cases(Path(folder)))
        if len({case.output for case in batch}) != len(batch):
            raise ValueError("Duplicate output")
        with ProcessPoolExecutor(max_workers=10) as pool:
            for path in pool.map(render, batch):
                print(path.relative_to(FIG), flush=True)


if __name__ == "__main__":
    main()
