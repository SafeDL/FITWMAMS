"""Joint mask, route, initial-state and soft-knot representation."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from process_dataset.rounD.config import EVT, HISTORY, WORK, K, N
from process_dataset.rounD.road import RoundaboutRoadGraph, fit_corridor
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

KNOTS = np.array([0, 50, 100, 149])
DIM = 12
CONTEXT_DIM = 13


@dataclass
class Scene:
    routes: tuple
    anchors: np.ndarray
    physical: np.ndarray
    graph: RoundaboutRoadGraph
    activity: np.ndarray

    def __post_init__(self):
        self.paths = [self.graph.route(route) for route in self.routes]

    @property
    def size(self):
        return self.physical[:, 4:6]

    def initial_s(self):
        segments = np.array([lane_range(r, anchor) for r, anchor in zip(self.paths, self.anchors)])
        return segments[:, 0] + self.physical[:, 0] * (segments[:, 1] - segments[:, 0])

    def knots(self):
        s = self.initial_s()
        forward = s[:, None] + np.cumsum(self.physical[:, 6:9], axis=1)
        return np.stack((np.column_stack((s, forward)), self.physical[:, [1, 9, 10, 11]]), axis=-1)

    def soft(self):
        plans = []
        for (first, last), knots in zip(self.activity, corridor_knots(self)):
            times = first + KNOTS * (last - first) / (N - 1)
            plans.append(PchipInterpolator(times, knots)(np.clip(np.arange(N), first, last)))
        return np.stack(plans)

    def start(self):
        return np.stack([p.from_frenet(s, item[1], item[2])
                         for p, s, item in zip(self.paths, self.initial_s(), self.physical)])

    def context(self):
        return context(self.paths, self.anchors, self.activity, self.graph)


def lane_range(path, anchor):
    i = np.flatnonzero(path.lane_ids == anchor)[0]
    return (path.lane_end[i - 1] if i else 0., path.lane_end[i])


def corridor_knots(scene):
    knots = scene.knots()
    for i, route in enumerate(scene.paths):
        progress = np.clip(knots[i, :, 0], 0, route.s[-1])
        center = route.from_frenet(progress)
        yaw = center[:, 2] - np.arcsin(np.clip(route.curvature(progress) * scene.size[i, 0] / 2, -.24, .24))
        _, lateral = fit_corridor(scene.graph, route, progress, knots[i, :, 1], yaw, scene.size[i])
        knots[i, 1:, 0] = progress[1:]
        knots[i, 1:, 1] = lateral[1:]
    return knots


def context(paths, anchors, activity, graph):
    ctx = np.zeros((K + 1, CONTEXT_DIM), np.float32)
    for i, (route, identifier, interval) in enumerate(zip(paths, anchors, activity)):
        a, b = lane_range(route, identifier)
        middle = route.from_frenet((a + b) / 2, 0, 0)
        relation = graph.classify(identifier)
        if i and identifier == anchors[0]:
            relation = 0
        ctx[i] = [1., (middle[0] - 78) / 50, (middle[1] + 46) / 45,
                  np.cos(middle[2]), np.sin(middle[2]), (b - a) / 25,
                  (route.s[-1] - b) / 70, *(np.arange(4) == relation), *(interval / (N - 1))]
    return ctx


def observed_scene(state, coordinates, size, routes, graph, activity):
    encoded = []
    keep = coordinates[:len(routes), HISTORY:]
    activity = activity[:len(routes)]
    speed = np.linalg.norm(state[np.arange(len(routes)), HISTORY + activity[:, 0], 3:5], axis=-1)
    anchor = []
    for xyz, v, dim, identifiers, (first, last) in zip(keep, speed, size, routes, activity):
        path = graph.route(identifiers)
        samples = np.rint(first + KNOTS * (last - first) / (N - 1)).astype(int)
        knot = xyz[samples]
        lane = int(path.lane(knot[0, 0]))
        a, b = lane_range(path, lane)
        anchor.append(lane)
        encoded.append([(knot[0, 0] - a) / (b - a), *knot[0, 1:], v, *dim,
                        *np.diff(knot[:, 0]), *knot[1:, 1]])
    return Scene(routes, np.asarray(anchor), np.asarray(encoded, np.float32), graph, activity)


@lru_cache(maxsize=4)
def recording(number):
    with np.load(WORK / "recordings" / f"{number:02d}.npz") as data:
        return tuple(data[key] for key in ("states", "frenet", "size", "routes", "observed", "activity"))


def observation(row, graph):
    cached = recording(int(row.recording_id))
    state, coords, size, routes = (x[int(row.recording_index)] for x in cached[:4])
    identifiers = tuple(tuple(map(int, route.split())) for route in routes if route)
    return observed_scene(state, coords, size, identifiers, graph, cached[5][int(row.recording_index)]), state, coords


def observed_frames(row):
    return recording(int(row.recording_id))[4][int(row.recording_index)]


def read_events():
    events = pd.read_csv(EVT / "events.csv")
    return events.loc[events.slots.gt(0)]


def legal(scene):
    pose = scene.start()
    i, j = np.triu_indices(len(pose), 1)
    same_time = scene.activity[i, 0] == scene.activity[j, 0]
    i, j = i[same_time], j[same_time]
    return bool(scene.graph.on_road(pose, scene.size).all() and
                (oriented_box_gap(pose[i], scene.size[i], pose[j], scene.size[j]) > 0).all())


def project(scene):
    original = scene.physical
    state = original.copy()
    state[:, 0] = np.clip(state[:, 0], 0.01, 0.99)
    state[:, 1] = np.clip(state[:, 1], -2, 2)
    state[:, 2] = np.clip(wrap(state[:, 2]), -.45, .45)
    state[:, 3] = np.clip(state[:, 3], 0, 20)
    state[:, 4:6] = np.clip(state[:, 4:6], [2.8, 1.35], [18.75, 2.6])
    state[:, 6:9] = np.maximum(state[:, 6:9], 0)
    state[:, 9:] = np.clip(state[:, 9:], -1.4, 1.4)
    corrected = Scene(scene.routes, scene.anchors.copy(), state, scene.graph, scene.activity.copy())
    for i, route in enumerate(corrected.paths):
        a, b = lane_range(route, corrected.anchors[i])
        s = corrected.initial_s()[i]
        available = route.s[-1] - s
        total = state[i, 6:9].sum()
        if total > available:
            state[i, 6:9] *= max(available, 0) / total
        simultaneous = corrected.activity[:i, 0] == corrected.activity[i, 0]
        placed = corrected.start()[:i][simultaneous]
        offsets = (0., -.8, .8, -1.6, 1.6, -3.2, 3.2, -5.5, 5.5)
        candidates = np.array([(np.clip(s + delta, a + .02, b - .02),
                                state[i, 1] * f, state[i, 2] * g)
                               for delta in offsets for f, g in [(1., 1.), (.5, .65), (0., 0.)]])
        poses = route.from_frenet(*candidates.T)
        valid = scene.graph.on_road(poses, state[i, 4:6])
        if len(placed):
            gaps = oriented_box_gap(poses[:, None, :], state[i, 4:6],
                                   placed[None, :, :], state[:i, 4:6][simultaneous][None, :, :])
            valid &= (gaps > .08).all(axis=-1)
        if not valid.any():
            return corrected, False
        residual = (poses[:, :2] - scene.start()[i, :2]) ** 2
        inset = scene.graph.on_road(poses, state[i, 4:6] + [.08, .14])
        cost = residual.sum(-1) + .15 * (candidates[:, 2] - state[i, 2]) ** 2 + .20 * ~inset
        best = np.argmin(np.where(valid, cost, np.inf))
        state[i, :3] = [(candidates[best, 0] - a) / (b - a), *candidates[best, 1:]]
        available = route.s[-1] - candidates[best, 0]
        total = state[i, 6:9].sum()
        if total > available:
            state[i, 6:9] *= available / total
    return corrected, legal(corrected)
