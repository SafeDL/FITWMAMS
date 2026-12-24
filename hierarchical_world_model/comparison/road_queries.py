"""Exact memoization across twin rollouts and indexed rectangle containment for large queries."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import shapely
from numba import njit

from hierarchical_world_model.exid_ind import curved_world as lane
from process_dataset.exid_ind.lanelet_graph import Route

CELL = 5.0
RADIUS = 13.0
EPS = 0.0005


@njit(cache=True)
def classify(poses, sizes, origin, width, inside, offsets, edges):
    result = np.full(len(poses), -1, np.int8)
    for i in range(len(poses)):
        x, y, h = poses[i]
        a, b = sizes[i] * 0.5
        if not (a > 0 and b > 0 and a * a + b * b < RADIUS**2):
            continue
        ix = int(np.floor((x - origin[0]) / CELL))
        iy = int(np.floor((y - origin[1]) / CELL))
        key = iy * width + ix
        if ix < 0 or iy < 0 or ix >= width or key >= len(inside):
            continue
        center = inside[key]
        vx = origin[0] + (ix + 0.5) * CELL - x
        vy = origin[1] + (iy + 0.5) * CELL - y
        c = np.cos(h)
        s = np.sin(h)
        uncertain = False
        rejected = False
        for j in range(offsets[key], offsets[key + 1]):
            px, py, qx, qy = edges[j]
            px -= x
            py -= y
            qx -= x
            qy -= y
            # Test the segment against the rectangle and the path to the tile center.
            if (
                min(px, qx) > max(vx, a + b) + EPS
                or max(px, qx) < min(vx, -a - b) - EPS
                or min(py, qy) > max(vy, a + b) + EPS
                or max(py, qy) < min(vy, -a - b) - EPS
            ):
                continue
            u = c * px + s * py
            v = c * py - s * px
            w = c * qx + s * qy
            z = c * qy - s * qx
            du = w - u
            dv = z - v
            length = np.sqrt(du * du + dv * dv)
            if length < EPS:
                uncertain = True
                continue
            gap = max(
                min(u, w) - a,
                -max(u, w) - a,
                min(v, z) - b,
                -max(v, z) - b,
                (abs(du * v - dv * u) - abs(du) * b - abs(dv) * a) / length,
            )
            if gap < -EPS:
                rejected = True
                break
            if gap < EPS:
                uncertain = True
            if (
                min(px, qx) > max(vx, 0.0)
                or max(px, qx) < min(vx, 0.0)
                or min(py, qy) > max(vy, 0.0)
                or max(py, qy) < min(vy, 0.0)
            ):
                continue
            left = px * vy - py * vx
            right = qx * vy - qy * vx
            one = px * qy - qx * py
            two = (px - vx) * (qy - vy) - (qx - vx) * (py - vy)
            if min(abs(left), abs(right), abs(one), abs(two)) < 1e-8:
                uncertain = True
            elif (left * right < 0) and (one * two < 0):
                center = not center
        if rejected:
            result[i] = 0
        elif not uncertain:
            result[i] = int(center)
    return result


@lru_cache(4)
def index(graph):
    road = graph.drivable
    lines = shapely.get_parts(road.boundary)
    coords = np.concatenate(
        [
            np.column_stack((a[:-1], a[1:]))
            for a in (np.asarray(line.coords) for line in lines)
        ]
    )
    tree = shapely.STRtree(shapely.linestrings(coords.reshape(-1, 2, 2)))
    bounds = np.array(road.bounds)
    origin = bounds[:2] - CELL
    width, height = np.ceil((bounds[2:] - origin) / CELL + 1).astype(int)
    y, x = np.mgrid[:height, :width]
    a = x.ravel() * CELL + origin[0]
    b = y.ravel() * CELL + origin[1]
    inside = shapely.contains_xy(road, a + CELL / 2, b + CELL / 2)
    bins, items = tree.query(
        shapely.box(a - RADIUS, b - RADIUS, a + CELL + RADIUS, b + CELL + RADIUS)
    )
    offsets = np.r_[0, np.bincount(bins, minlength=len(inside)).cumsum()]
    return origin, width, inside, offsets, coords[items[bins.argsort()]]


@contextmanager
def memoize(scene, check=False):
    graph = scene.graph
    exact = graph.on_road
    lookup = index(graph)
    original = Route.to_frenet
    nominal = lane.constrained_tracking
    steer = lane.track_reference
    corridor = lane.corridor_control
    control_cache = {}
    tracking = {}
    support = {}

    @lru_cache(25000)
    def project(path, raw, dtype):
        return original(path, np.frombuffer(raw, dtype=dtype))

    def convert(path, pose):
        if isinstance(pose, np.ndarray) and pose.shape == (3,):
            return project(path, pose.tobytes(), pose.dtype).copy()
        return original(path, pose)

    def road(pose, size):
        if pose.size < 12:
            return exact(pose, size)
        dims = np.broadcast_to(size, (*pose.shape[:-1], 2))
        p = np.ascontiguousarray(pose, dtype=np.float64).reshape(-1, 3)
        q = np.ascontiguousarray(dims, dtype=np.float64).reshape(-1, 2)
        flags = classify(p, q, *lookup)
        result = (flags > 0).reshape(pose.shape[:-1])
        fallback = (flags < 0).reshape(result.shape)
        if fallback.any():
            result[fallback] = exact(pose[fallback], dims[fallback])
        if check:
            np.testing.assert_array_equal(result, exact(pose, size))
        return result

    def constrained(g, values, sizes, commands, slots, config):
        if not slots:
            return
        key = (tuple(slots), values[slots].tobytes(), commands[slots].tobytes())
        if key not in control_cache:
            nominal(g, values, sizes, commands, slots, config)
            control_cache[key] = commands[slots].copy()
        else:
            commands[slots] = control_cache[key]

    def tracking_action(vehicle, ref, frame, settings):
        key = (
            ref.ctypes.data,
            frame,
            vehicle.position.tobytes(),
            vehicle.heading,
            vehicle.speed,
        )
        if key not in tracking:
            tracking[key] = steer(vehicle, ref, frame, settings)
        return tracking[key]

    def supported(g, path, state, size, requested, settings, *, clearance):
        key = (path, state.tobytes(), size.tobytes(), requested.tobytes())
        if key not in support:
            support[key] = corridor(
                g, path, state, size, requested, settings, clearance=clearance
            ).copy()
        return support[key]

    with (
        patch.object(graph, "on_road", road),
        patch.object(Route, "to_frenet", convert),
        patch.object(lane, "constrained_tracking", constrained),
        patch.object(lane, "track_reference", tracking_action),
        patch.object(lane, "corridor_control", supported),
    ):
        yield
