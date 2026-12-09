"""Road panels for traffic GIFs, using the natural highD playback palette."""

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from PIL import Image

from tools.plot_style import get_pyplot

EGO_COLOR = "#e31a1c"
TARGET_COLOR = "#1f78b4"
SLOT_COLOR = "#ff7f0e"
BACKGROUND_COLOR = "#bdbdbd"
ROAD_COLOR = "#6f7378"

# Contact marks supplement the role colors, which do not change during playback.
CONTACT_COLOR = "#ffd54f"


def road_boundaries(axis, edges):
    axis.set_facecolor(ROAD_COLOR)
    for index, edge in enumerate(edges):
        outer = index in (0, len(edges) - 1)
        axis.axhline(
            edge, color="white", linewidth=0.8,
            linestyle="-" if outer else "--", alpha=0.45 if outer else 0.28,
        )


def road_panel(
    states, frame, valid, dimensions, lane_edges, *,
    size, view_width=160.0, focus=None, secondary=(), crashed=None, pairs=(),
    title=None,
):
    """Render one observed road frame with metric axes and 2 s of past motion."""
    plt = get_pyplot()
    width, height = size
    figure, axis = plt.subplots(figsize=(width / 120, height / 120), dpi=120)
    figure.subplots_adjust(left=0.082, right=0.98, bottom=0.24, top=0.85)
    xy = states[frame, :, :2]
    left, right = xy[0, 0] - view_width / 2, xy[0, 0] + view_width / 2
    visible = [int(i) for i in np.flatnonzero(valid) if left <= xy[i, 0] <= right]
    colors = [
        EGO_COLOR if i == 0 else TARGET_COLOR if i == focus else
        SLOT_COLOR if i in secondary else BACKGROUND_COLOR
        for i in visible
    ]
    trails = states[max(0, frame - 50):frame + 1, visible, :2]
    axis.add_collection(LineCollection(trails.swapaxes(0, 1), colors=colors,
                                       linewidths=1.3, alpha=0.72))
    heading = np.arctan2(states[frame, visible, 3], states[frame, visible, 2])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    local = dimensions[visible, None, :] * corners[None, :, :] / 2
    cosine, sine = np.cos(heading)[:, None], np.sin(heading)[:, None]
    x = cosine * local[..., 0] - sine * local[..., 1]
    y = sine * local[..., 0] + cosine * local[..., 1]
    vertices = np.stack([x, y], axis=-1) + xy[visible, None, :]
    outlines = ["black" if crashed is None or not crashed[i] else CONTACT_COLOR
                for i in visible]
    axis.add_collection(PolyCollection(vertices, facecolors=colors, edgecolors=outlines,
                                       linewidths=0.85, zorder=3))
    for a, b in pairs:
        axis.plot(*xy[[a, b]].T, color=CONTACT_COLOR, linewidth=1.1, zorder=4)
    for i in visible:
        axis.text(
            xy[i, 0], xy[i, 1] + dimensions[i, 1] / 2 + 0.1,
            "Ego" if i == 0 else f"NPC {i}", fontsize=7, ha="center",
            clip_on=True, zorder=5,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.7},
        )
    road_boundaries(axis, lane_edges)
    axis.set(xlim=(left, right), ylim=(lane_edges[0] - 2, lane_edges[-1] + 2),
             aspect="equal")
    axis.set_xlabel("x [m]", fontsize=9)
    axis.set_ylabel("y [m]", fontsize=9)
    axis.tick_params(labelsize=8)
    prefix = f"{title} | " if title else ""
    axis.set_title(f"{prefix}{len(visible)}/{int(valid.sum())} vehicles in view", fontsize=9)
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(figure)
    return image


def generated_lane_edges(geometry):
    centers = np.asarray([np.asarray(line)[:, 1].mean() for line in geometry.centerlines])
    widths = np.asarray(geometry.lane_widths)
    order = centers.argsort()
    lateral_min, lateral_max = geometry.lateral_bounds
    boundaries = (centers[order][:-1] + widths[order][:-1] / 2
                  + centers[order][1:] - widths[order][1:] / 2) / 2
    return np.r_[lateral_min, boundaries, lateral_max]
