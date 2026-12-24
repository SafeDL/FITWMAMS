"""Joint fixed-slot representation for directed multi-topology traffic scenes."""

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS, decode_route
from process_dataset.exid_ind.lanelet_graph import load_graph, recording_map
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools.artifact_paths import (
    PROJECT_ROOT,
    relocated_source_digest,
    resolve_artifact_path,
)

KNOTS = np.array([0, 50, 100, 149])
C0_DIM, K_DIM, CONTEXT_DIM = 4, 6, 17
LOG_REPLAY_MOVING_CENTER_LIMIT = .01
LOG_REPLAY_CHECKS = ("geometry_and_seams", "source_annotations_and_maps", "moving_center", "highway_env_exits")
LOG_REPLAY_EVIDENCE = ("ego_corridor.csv", "map_geometry.csv", "exit_step_check.csv", "raw_annotation_check.csv",
                       "raw_annotation_check.json", "orthophoto_frames.csv", "opendrive_check.csv")


def fit_corridor(graph, route, progress, lateral, angle, size):
    """Inset rotated footprints with fixed longitudinal progress."""
    pose = route.from_frenet(progress, lateral, angle)
    invalid = ~graph.on_road(pose, size + [.10, .18])
    if not invalid.any():
        return pose, lateral
    offsets = np.array([1., .8, .5, .25, 0., -.25, -.5, -.8, -1.])
    shifts = np.column_stack((lateral[invalid, None] * offsets,
                              np.broadcast_to([-.4, .4, -.8, .8, -1.2, 1.2], (invalid.sum(), 6))))
    turn = np.column_stack((angle[invalid], .5 * angle[invalid], np.zeros(invalid.sum())))
    ds = np.repeat(shifts, turn.shape[1], axis=1)
    yaw = np.tile(turn, (1, shifts.shape[1]))
    trial = route.from_frenet(progress[invalid, None], ds, yaw)
    legal = graph.on_road(trial, size)
    buffered = graph.on_road(trial, size + [.10, .18])
    cost = (ds - lateral[invalid, None])**2 + .25 * wrap(yaw - angle[invalid, None])**2
    chosen = np.where(legal, cost + .35 * ~buffered, np.inf).argmin(axis=1)
    supported = np.flatnonzero(legal.any(axis=1))
    slots = np.flatnonzero(invalid)[supported]
    pose[slots] = trial[supported, chosen[supported]]
    lateral = lateral.copy()
    lateral[slots] = ds[supported, chosen[supported]]
    return pose, lateral


@dataclass(frozen=True)
class Scene:
    graph: object
    topology: int
    route_keys: tuple
    anchors: np.ndarray
    activity: np.ndarray
    classes: np.ndarray
    size: np.ndarray
    c0: np.ndarray
    k: np.ndarray

    @property
    def paths(self):
        return tuple(self.graph.route(*decode_route(key)) for key in self.route_keys)

    def ranges(self):
        return np.stack([anchor_range(path, a) for path, a in zip(self.paths, self.anchors, strict=True)])

    def initial_s(self):
        intervals = self.ranges()
        return intervals[:, 0] + self.c0[:, 0] * np.diff(intervals, axis=1)[:, 0]

    def start(self):
        return np.stack([path.from_frenet(s, c[1], c[2]) for path, s, c in
                         zip(self.paths, self.initial_s(), self.c0, strict=True)])

    def knots(self):
        s = self.initial_s()
        progress = np.column_stack((s, s[:, None] + np.cumsum(self.k[:, :3], axis=1)))
        lateral = np.column_stack((self.c0[:, 1], self.k[:, 3:]))
        return np.stack((progress, lateral), axis=-1)

    def soft(self, *, constrain=True):
        knots = self.knots()
        full = []
        for i, (path, (first, last), points) in enumerate(zip(self.paths, self.activity, knots, strict=True)):
            if constrain:
                s, d = points.T
                s[1:] = np.clip(s[1:], s[0], path.s[-1])
                relative = -np.arcsin(np.clip(path.curvature(s) * self.size[i, 0] / 2, -.23, .23))
                _, d[1:] = fit_corridor(self.graph, path, s[1:], d[1:], relative[1:], self.size[i])
            frames = first + KNOTS * (last - first) / (FRAMES - 1)
            full.append(PchipInterpolator(frames, points)(np.clip(np.arange(FRAMES), first, last)))
        return np.stack(full)


def anchor_range(route, anchor):
    return np.asarray((route.lane_end[anchor - 1] if anchor else 0., route.lane_end[anchor]))


def context(scene, topology_count):
    ctx = np.zeros((SLOTS, CONTEXT_DIM), np.float32)
    for i, (path, (a, b), (first, last), kind) in enumerate(zip(
            scene.paths, scene.ranges(), scene.activity, scene.classes, strict=True)):
        start = path.from_frenet(a)
        mid = path.from_frenet((a + b) / 2)
        lane = scene.graph.lanes[int(path.lane((a + b) / 2))]
        role = lane.role
        speed_limit = lane.speed_limit
        ctx[i] = (1., mid[0] / 500., mid[1] / 500., np.cos(mid[2]), np.sin(mid[2]),
                  (b - a) / 200., a / 250., (path.s[-1] - b) / 250.,
                  wrap(path.heading[-1] - start[2]) / np.pi,
                  first / 149., last / 149., *(np.arange(3) == kind),
                  float(role == "onramp" or lane.identifier in scene.graph.yield_lanes),
                  float(role in {"offramp", "interchange"}), 0. if speed_limit is None else speed_limit / 40.)
    topo = np.eye(topology_count, dtype=np.float32)[scene.topology]
    return np.concatenate((ctx.ravel(), topo))


def legal(scene):
    count = len(scene.route_keys)
    pose = scene.start()
    i, j = np.triu_indices(count, 1)
    simultaneous = scene.activity[i, 0] == scene.activity[j, 0]
    i, j = i[simultaneous], j[simultaneous]
    return bool(np.isfinite(scene.c0).all() and scene.graph.on_road(pose, scene.size).all()
                and (oriented_box_gap(pose[i], scene.size[i], pose[j], scene.size[j]) > .02).all())


def project_initial(scene, *, speed_limit):
    values = scene.c0.copy()
    if not np.isfinite(values).all() or not np.isfinite(scene.size).all() or (scene.size <= 0).any():
        return None
    values[:, 0] = np.clip(values[:, 0], .001, .999)
    values[:, 2] = np.clip(wrap(values[:, 2]), -.95, .95)
    values[:, 3] = np.clip(values[:, 3], 0., speed_limit)
    candidate = replace(scene, c0=values)
    poses = candidate.start()
    ranges = candidate.ranges()
    for i, (path, (a, b)) in enumerate(zip(candidate.paths, ranges, strict=True)):
        simultaneous = np.flatnonzero(scene.activity[:i, 0] == scene.activity[i, 0])
        if (scene.graph.on_road(poses[i], scene.size[i])
                and (oriented_box_gap(poses[i], scene.size[i], poses[simultaneous], scene.size[simultaneous]) > .02).all()):
            continue
        s = a + values[i, 0] * (b - a)
        lower, upper = a + .001 * (b - a), b - .001 * (b - a)
        if upper <= lower:
            return None
        candidates = np.asarray([(np.clip(s + offset, lower, upper), values[i, 1] * shrink, values[i, 2] * turn)
                                 for offset in (0., -.4, .4, -.8, .8, -1.6, 1.6, -3.2, 3.2, -5.5, 5.5)
                                 for shrink, turn in ((1., 1.), (.6, .65), (.25, .3), (0., 0.))])
        trial = path.from_frenet(*candidates.T)
        admissible = scene.graph.on_road(trial, scene.size[i])
        if len(simultaneous):
            gaps = oriented_box_gap(trial[:, None], scene.size[i], poses[simultaneous], scene.size[simultaneous])
            admissible &= (gaps > .02).all(axis=1)
        if not admissible.any():
            return None
        cost = np.square(trial[:, :2] - poses[i, :2]).sum(axis=1) + .2 * (candidates[:, 2] - values[i, 2])**2
        best = np.where(admissible, cost, np.inf).argmin()
        s, d, yaw = candidates[best]
        values[i, :3] = ((s - a) / (b - a), d, yaw)
        poses[i] = trial[best]
    return candidate if legal(candidate) else None


def constrain_knots(scene, knots):
    knots = knots.copy()
    knots[:, :3] = np.maximum(knots[:, :3], 0.)
    remaining = np.asarray([route.s[-1] for route in scene.paths]) - scene.initial_s()
    knots[:, :3] *= np.minimum(1., remaining.clip(min=0.) / np.maximum(knots[:, :3].sum(axis=1), 1e-8))[:, None]
    return replace(scene, k=knots)


def observed_scene(graph, topology, state, coordinates, size, routes, activity, classes):
    count = int(np.sum(classes >= 0))
    route_keys = tuple(routes[:count])
    activity, classes = activity[:count], classes[:count]
    anchors, c0, k = [], [], []
    for i, (route, (first, last)) in enumerate(zip(route_keys, activity, strict=True)):
        path = graph.route(*decode_route(route))
        frames = np.rint(first + KNOTS * (last - first) / (FRAMES - 1)).astype(int)
        track = coordinates[i, frames]
        s = np.clip(track[0, 0], 0., path.s[-1])
        a = int(np.clip(np.searchsorted(path.lane_end, s, side="right"), 0, len(path.lane_end) - 1))
        lo, hi = anchor_range(path, a)
        if hi <= lo:
            raise ValueError(f"Degenerate anchor on route {route!r}")
        initial_speed = np.linalg.norm(state[i, first, 3:5])
        anchors.append(a)
        c0.append(((s - lo) / (hi - lo), *track[0, 1:], initial_speed))
        k.append((*np.diff(track[:, 0]).clip(min=0.), *track[1:, 1]))
    return Scene(graph, topology, route_keys, np.asarray(anchors), activity, classes, size[:count],
                 np.asarray(c0, np.float32), np.asarray(k, np.float32))


class Observations:
    def __init__(self, dataset, run):
        self.dataset, self.run = dataset, Path(run)
        self.split = json.loads((self.run / "recording_split.json").read_text())
        self.strata = self.split["strata"]
        self.topologies = {(row["site"], row["variant"]): i for i, row in enumerate(self.strata)}

    def require_log_replay_gate(self):
        if not self.split.get("revised_geometry", False):
            return
        folder = self.run / "world_evaluation/log_replay_gate"
        receipt = json.loads((folder / "report.json").read_text())
        test = sorted(int(number) for number, item in self.split["recordings"].items() if item["split"] == "test")
        geometry = PROJECT_ROOT / "process_dataset/exid_ind/lanelet_graph.py"
        if (receipt["dataset"] != self.dataset or receipt["test_recordings"] != test
                or receipt["windows_sha256"] != sha256(self.run / "slots/windows.csv")
                or relocated_source_digest(geometry, receipt["lanelet_geometry_sha256"]) != sha256(geometry)
                or not receipt["passed"] or receipt["new_offroad_frames"]
                or not all(receipt.get("checks", {}).get(name) for name in LOG_REPLAY_CHECKS)
                or not 0. <= receipt["moving_center_outside_rate"] <= LOG_REPLAY_MOVING_CENTER_LIMIT
                or any(receipt["evidence_sha256"].get(name) != sha256(folder / name) for name in LOG_REPLAY_EVIDENCE)):
            raise ValueError(f"{self.dataset} Phase 0b log-replay gate failed, inspect {folder / 'report.json'}")

    @property
    def windows(self):
        return pd.read_csv(self.run / "slots" / "windows.csv")

    def graph(self, record):
        row = self.split["recordings"][str(record)]
        return load_graph(recording_map(self.dataset, row["site"], record,
                                        revised_geometry=self.split.get("revised_geometry", False)))

    def graph_for_topology(self, topo):
        return self.graph(self.strata[topo]["train"][0])

    @lru_cache(maxsize=2)
    def recording(self, record):
        with np.load(self.run / "slots" / "recordings" / f"{record:02d}.npz") as data:
            return tuple(data[key] for key in ("state", "frenet", "size", "routes", "activity", "classes"))

    def scene(self, record, index):
        row = self.split["recordings"][str(record)]
        values = tuple(array[index] for array in self.recording(record))
        scene = observed_scene(self.graph(record), self.topologies[row["site"], row["variant"]], *values)
        return scene, values[0], values[1]


def domain_run(dataset, run_name):
    from tools.dataset_paths import MAPPED_EXIT_WORLD, ads_directory, world_directory

    if run_name in (MAPPED_EXIT_WORLD, "traffic_world"):
        return world_directory(dataset, run_name)
    if run_name == "carl_highway_repair":
        return ads_directory(dataset, "carl")
    if run_name == "flow_routed_repair":
        return ads_directory(dataset, "flow_planner")
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("Expected an experiment directory name")
    run = world_directory(dataset, run_name)
    if run.is_dir():
        return run
    return resolve_artifact_path(PROJECT_ROOT / "results" / dataset / "runs" / run_name)
