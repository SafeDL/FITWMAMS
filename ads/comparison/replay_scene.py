"""Metric, time-synchronized views of recorded ADS physics frames."""

from functools import lru_cache
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from ads.comparison.paired_replays import vehicle
from ads.comparison.replay_map import ROAD, SCALE, junction_center, surface
from tools.plot_style import (
    PAPER_BLUE_DARK,
    PAPER_BLUE_MID,
    PAPER_ORANGE_DARK,
    PAPER_ORANGE_MID,
)

KERB = "#91A2AE"


def blend(a, b, amount):
    rgb = (1 - amount) * np.array(ImageColor.getrgb(a)) + amount * np.array(ImageColor.getrgb(b))
    return tuple(np.rint(rgb).astype(int))


BODY = "#{:02x}{:02x}{:02x}".format(*blend(PAPER_ORANGE_DARK, PAPER_ORANGE_MID, 0.24))
BACKGROUND = "#{:02x}{:02x}{:02x}".format(*blend(PAPER_BLUE_MID, KERB, 0.55))


def camera(domain, metadata, tracks, size):
    """Common world transform until each arm stops. Never change vehicle states."""
    n = max(map(len, tracks))
    origins = np.stack([t[0, 0, :2] for t in tracks])
    np.testing.assert_allclose(origins, np.broadcast_to(origins[0], origins.shape), atol=1e-5)
    angle = 0.0
    if domain == "exiD":
        # Keep one orientation for the whole ramp, including the terminated arm.
        delta = sum(t[-1, 0, :2] - t[0, 0, :2] for t in tracks)
        angle = np.arctan2(delta[1], delta[0])
    c, s = np.cos(angle), np.sin(angle)
    transform = np.array([[c, s], [s, -c]])
    positions = np.full((len(tracks), n, 2), np.nan)
    for i, states in enumerate(tracks):
        positions[i, : len(states)] = states[:, 0, :2] @ transform
    lo, hi = np.nanmin(positions, axis=0), np.nanmax(positions, axis=0)
    center = (lo + hi) / 2
    span = {"highD": 84, "exiD": 77, "rounD": 48, "inD": 34}[domain]
    if domain in {"highD", "exiD"}:
        # Ease out of a split view instead of jumping to the survivor at a termination.
        for stop in sorted({len(t) for t in tracks if len(t) < n}):
            offset = center[stop - 1] - center[stop] + center[stop - 1] - center[max(0, stop - 2)]
            phase = np.minimum(np.arange(n - stop) / 25, 1)
            center[stop:] += (1 - 3 * phase**2 + 2 * phase**3)[:, None] * offset
    if domain == "highD":
        center[:, 1] = 0
        span = max(span, (hi - lo)[:, 0].max() + 32)
    if domain in {"rounD", "inD"}:
        # Place the junction in frame using the available space around all recorded poses.
        start, end = lo.min(0), hi.max(0)
        middle = (start + end) / 2
        focal = junction_center(domain, metadata, middle @ transform.T) @ transform
        margin = 6 if domain == "rounD" else 5
        aspect = np.asarray(size) / size[0]
        span = max(span, np.max((end - start + 2 * margin) / aspect))
        slack = np.maximum(0, (aspect * span - (end - start)) / 2 - margin)
        center[:] = middle + np.clip(0.55 * (focal - middle), -slack, slack)
    ppm = size[0] / span
    return transform, angle, center, ppm


@lru_cache(None)
def trail_colors(ego, ticks):
    return [
        blend(ROAD, PAPER_ORANGE_DARK if ego else PAPER_BLUE_DARK, (i / ticks) ** 0.8 * (1 if ego else 0.59))
        for i in range(1, ticks + 1)
    ]


def trail(draw, history, scale, ego, ticks):
    # Re-entering vehicles must not leave a line across an unobserved interval.
    missing = np.flatnonzero(~np.isfinite(history[:, 0]))
    if len(missing):
        history = history[missing[-1] + 1 :]
    colors = trail_colors(ego, ticks)
    for i, (a, b) in enumerate(pairwise(history), start=ticks + 1 - len(history)):
        width = max(1, round(scale * (0.22 if ego else 0.095) * (i + 1) / ticks))
        draw.line([tuple(a), tuple(b)], fill=colors[i], width=width)


class Scene:
    def __init__(self, domain, metadata, tracks, size):
        self.size = size
        matrix, self.angle, centers, self.ppm = camera(domain, metadata, tracks, size)
        self.base, origin, self.offsets = surface(domain, metadata, matrix, size, centers, self.ppm)
        self.scale = self.ppm * SCALE
        self.history = 40 if domain in {"inD", "rounD"} else 25
        self.tracks = tracks
        self.points = [t[:, :, :2] @ matrix * self.scale - origin for t in tracks]
        self.width, self.height = np.array(size) * SCALE

    def frame(self, arm, tick):
        states = self.tracks[arm][tick]
        offset = self.offsets[tick]
        x, y = offset
        panel = self.base.crop((x, y, x + self.width, y + self.height))
        draw = ImageDraw.Draw(panel)
        xy = self.points[arm][max(0, tick - self.history) : tick + 1] - offset
        visible = np.flatnonzero(np.isfinite(xy[-1, :, 0]))[::-1]
        for i in visible:
            trail(draw, xy[:, i], self.scale, i == 0, self.history)
        for i in visible:
            position = xy[-1, i]
            state = states[i].copy()
            state[2] -= self.angle
            if np.any(
                np.abs(position - [self.width / 2, self.height / 2])
                > np.array(self.size) + state[3] * self.scale
            ):
                continue
            color = BODY if i == 0 else PAPER_BLUE_DARK if state[6] else BACKGROUND
            vehicle(draw, position, state, self.scale, i == 0, color=color)
        return Image.fromarray(cv2.resize(np.asarray(panel), self.size, interpolation=cv2.INTER_AREA))
