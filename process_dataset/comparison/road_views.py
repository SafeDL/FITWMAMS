"""Shared geometry and scoring of measured and conditional road interactions."""

import numpy as np
import shapely
from matplotlib.transforms import Affine2D

from process_dataset.highD.plot_natural_tail import car
from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.safety_envelope_risk import (
    oriented_pair_intrusion,
    smoothmax_axis,
    trajectory_safety_envelope_risk_trace,
)
from tools import plot_style as style
from tools.dataset_paths import world_directory

TIMES = np.arange(150) * 0.04


def risk_series(state, size, active, *, omitted=0):
    """Recompute the instantaneous and running scores on co-active reference frames."""
    traces = np.zeros((len(size) - 1, len(TIMES)), np.float32)
    for j in range(1, len(size)):
        valid = active[j] & active[0]
        if valid.any():
            traces[j - 1, valid] = oriented_pair_intrusion(
                state[0, valid], size[0], state[j, valid], size[j]
            )
    instant = smoothmax_axis(
        np.pad(traces, ((0, omitted), (0, 0))), OPTIONS.pair_smooth_beta, axis=0
    )
    score = trajectory_safety_envelope_risk_trace(instant, options=OPTIONS, dt_seconds=0.04)
    return instant, score, traces


def road_graph(domain, *, recording=None, topology=None):
    if domain == "rounD":
        from process_dataset.rounD.road import road_graph as graph

        return graph()
    from normalizing_flow.exid_ind.curved_conditions import Observations

    obs = Observations(domain, world_directory(domain))
    return obs.graph(recording) if recording is not None else obs.graph_for_topology(int(topology))


def road(ax, graph, center, width, height):
    """Draw native map polygons and lane centerlines at a fixed metric scale."""
    x, y = center
    ax.set(
        xlim=(x - width / 2, x + width / 2), ylim=(y - height / 2, y + height / 2), aspect="equal"
    )
    ax.set_axis_off()
    view = shapely.box(
        *np.r_[
            np.array(center) - [width / 2, height / 2], np.array(center) + [width / 2, height / 2]
        ]
    )
    for part in shapely.get_parts(graph.drivable.intersection(view)):
        if part.geom_type == "Polygon":
            ax.fill(
                *part.exterior.xy, color=style.PAPER_GRID, ec=style.PAPER_MUTED, lw=0.5, zorder=0
            )
            for hole in part.interiors:
                ax.fill(*hole.xy, color="white", ec=style.PAPER_MUTED, lw=0.5, zorder=0.1)
    for lane in graph.lanes.values():
        if lane.polygon.intersects(view):
            draw_path(ax, lane.center, color="white", lw=0.8, ls=(0, (3, 2)), zorder=0.5)


def draw_path(ax, points, **kwargs):
    if len(points) < 2:
        return
    view = shapely.box(*ax.viewLim.extents)
    for line in shapely.get_parts(shapely.LineString(points).intersection(view)):
        if line.geom_type == "LineString" and not line.is_empty:
            ax.plot(*line.xy, **kwargs)


def vehicle(ax, pose, size, color):
    x, y, yaw = pose
    if not ax.viewLim.contains(x, y):
        return
    count = len(ax.patches)
    car(ax, np.array([x, y]), np.asarray(size), color)
    transform = Affine2D().rotate_around(x, y, yaw) + ax.transData
    for patch in ax.patches[count:]:
        patch.set_transform(transform)
