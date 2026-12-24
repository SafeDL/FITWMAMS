"""Directed Neuweiler Lanelet2 geometry in the recording coordinate system."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import networkx as nx
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from process_dataset.shared.geometry import corners, read_lanelet2, wrap
from tools.artifact_paths import PROJECT_ROOT

RAW = PROJECT_ROOT / "natural_dataset/rounD"
MAP = RAW / "maps/lanelets/0_neuweiler/location0.osm"


def fit_corridor(graph, route, progress, lateral, yaw, size):
    """Inset oriented footprints while preserving longitudinal route progress."""
    middle = route.from_frenet(progress)
    pose = route.from_frenet(progress, lateral, wrap(yaw - middle[:, 2]))
    inset = size + [.12, .32]
    outside = ~graph.on_road(pose, inset)
    if not outside.any():
        return pose, lateral
    d = lateral[outside]
    base_yaw = middle[outside, 2]
    alternatives = np.column_stack((d, .8 * d, .55 * d, .25 * d, np.broadcast_to(
        [0., -.18, .18, -.38, .38, -.7, .7, -1., 1., -1.35, 1.35], (len(d), 11))))
    angle = wrap(yaw[outside] - base_yaw)
    trial_d = np.repeat(alternatives, 5, axis=1)
    angles = np.column_stack((angle, .5 * angle, np.zeros_like(angle), angle - .18, angle + .18))
    trial_angle = np.tile(angles, (1, alternatives.shape[1]))
    trials = route.from_frenet(progress[outside, None], trial_d, trial_angle)
    legal = graph.on_road(trials, size)
    buffered = graph.on_road(trials, inset)
    deviation = np.square(trial_d - d[:, None]) + .25 * np.square(trial_angle - angle[:, None])
    rank = np.where(legal, deviation + 10 * ~buffered, np.inf)
    selected = rank.argmin(axis=1)
    slots = np.flatnonzero(outside)[legal.any(axis=1)]
    if len(slots):
        indices = np.flatnonzero(legal.any(axis=1))
        pose[slots] = trials[indices, selected[indices]]
        lateral = lateral.copy()
        lateral[slots] = trial_d[indices, selected[indices]]
    return pose, lateral


@dataclass
class Lanelet:
    identifier: int
    center: np.ndarray
    left: tuple
    right: tuple
    polygon: Polygon
    speed_limit: float
    left_points: np.ndarray
    right_points: np.ndarray


class Route:
    def __init__(self, points, lane_ids, lane_end):
        clean = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=-1) > 1e-6]
        self.points = np.asarray(points)[clean]
        self.delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        self.u = self.delta / self.lengths[:, None]
        self.s = np.r_[0.0, self.lengths.cumsum()]
        self.heading = np.unwrap(np.arctan2(self.u[:, 1], self.u[:, 0]))
        self.heading_s = (self.s[:-1] + self.s[1:]) / 2
        self.lane_ids = np.asarray(lane_ids)
        self.lane_end = np.asarray(lane_end)

    def to_frenet(self, pose):
        pose = np.asarray(pose)
        offset = pose[..., None, :2] - self.points[:-1]
        along = np.clip(np.sum(offset * self.u, axis=-1), 0, self.lengths)
        rest = offset - along[..., None] * self.u
        idx = np.argmin(np.sum(rest * rest, axis=-1), axis=-1)
        s = self.s[idx] + np.take_along_axis(along, idx[..., None], axis=-1)[..., 0]
        displacement = np.take_along_axis(rest, idx[..., None, None], axis=-2)[..., 0, :]
        lateral = -self.u[idx, 1] * displacement[..., 0] + self.u[idx, 0] * displacement[..., 1]
        return np.stack((s, lateral, wrap(pose[..., 2] - self.heading[idx])), axis=-1)

    def from_frenet(self, s, d=0, angle=0):
        s, d, angle = np.broadcast_arrays(s, d, angle)
        idx = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.u) - 1)
        xy = self.points[idx] + (s - self.s[idx])[..., None] * self.u[idx]
        xy = xy + d[..., None] * np.stack((-self.u[idx, 1], self.u[idx, 0]), axis=-1)
        yaw = wrap(self.heading[idx] + angle)
        return np.concatenate((xy, yaw[..., None]), axis=-1)

    def curvature(self, s):
        around = np.interp(np.asarray(s)[..., None] + [-1, 1], self.heading_s, self.heading)
        return (around[..., 1] - around[..., 0]) / 2

    def lane(self, s):
        return self.lane_ids[np.clip(np.searchsorted(self.lane_end, s, side="right"), 0, len(self.lane_ids) - 1)]


class RoundaboutRoadGraph:
    def __init__(self, path=MAP, origin=(301221.3650, 5641501.3410)):
        nodes, ways, relations = read_lanelet2(path, origin=origin)
        self.lanes, self.yield_lanes = {}, set()
        ref_lines = []
        for relation in relations:
            tags = {tag.get("k"): tag.get("v") for tag in relation.findall("tag")}
            members = [(m.get("role"), int(m.get("ref"))) for m in relation.findall("member")]
            if tags.get("subtype") == "right_of_way":
                self.yield_lanes.update(i for role, i in members if role == "yield")
                ref_lines.extend(LineString([nodes[n] for n in ways[i]]) for role, i in members if role == "ref_line")
            if tags.get("type") != "lanelet" or tags.get("subtype") != "road":
                continue
            identifier = int(relation.get("id"))
            bounds = dict(members)
            left, right = ways[bounds["left"]], ways[bounds["right"]]
            a, b = [np.array([nodes[i] for i in bound]) for bound in (left, right)]
            if np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]) < np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]):
                b, right = b[::-1], right[::-1]
            vector = a[-1] + b[-1] - a[0] - b[0]
            side = (a[0] + a[-1] - b[0] - b[-1]) / 2
            if vector[0] * side[1] - vector[1] * side[0] < 0:
                a, b, left, right = a[::-1], b[::-1], left[::-1], right[::-1]
            la, lb = LineString(a), LineString(b)
            fractions = np.linspace(0, 1, max(3, int(np.ceil(max(la.length, lb.length) / .5)) + 1))
            center = ((shapely.get_coordinates(shapely.line_interpolate_point(la, fractions, normalized=True))
                      + shapely.get_coordinates(shapely.line_interpolate_point(lb, fractions, normalized=True))) / 2)
            if "centerline" in bounds:
                center = np.array([nodes[i] for i in ways[bounds["centerline"]]])
                if np.linalg.norm(center[0] - (a[0] + b[0]) / 2) > np.linalg.norm(center[-1] - (a[0] + b[0]) / 2):
                    center = center[::-1]
            polygon = shapely.make_valid(Polygon(np.vstack((a, b[::-1]))))
            self.lanes[identifier] = Lanelet(identifier, center, left, right, polygon,
                                             float(tags["speed_limit"].split()[0]) / 3.6, a, b)
        merged = shapely.union_all([lane.polygon for lane in self.lanes.values()])
        polygons = [merged] if merged.geom_type == "Polygon" else list(merged.geoms)
        # Adjacent Lanelets share vertices to floating-point precision. Remove
        # zero-area seam rings without moving the road exterior or real island.
        self.drivable = shapely.union_all([
            Polygon(polygon.exterior, [ring for ring in polygon.interiors if Polygon(ring).area > 1e-8])
            for polygon in polygons
        ])
        self.conflict_area = shapely.union_all(ref_lines).buffer(7.0)
        shapely.prepare(self.drivable)
        graph = self.graph = nx.DiGraph()
        graph.add_nodes_from(self.lanes)
        for a in self.lanes.values():
            for b in self.lanes.values():
                if (a.left[-1], a.right[-1]) == (b.left[0], b.right[0]) and a.identifier != b.identifier:
                    graph.add_edge(a.identifier, b.identifier)
        # The east-side circulating link overlaps the north exit. Its start
        # cross-section is a diagonal through that exit, with one common node
        # on each boundary instead of a shared cross-section.
        for upstream in (3814, 3832):
            graph.add_edge(upstream, 3818)
        self.circulating = max(nx.strongly_connected_components(graph), key=len)
        if len(self.circulating) < 10:
            raise ValueError("The Neuweiler circulation is disconnected")
        self.entry = {
            lane for lane in graph if lane not in self.circulating
            and self.circulating.intersection(nx.single_source_shortest_path_length(graph, lane, cutoff=4))
        }
        self.exit = {
            lane for lane in graph if lane not in self.circulating and lane not in self.entry
            and self.circulating.intersection(nx.single_source_shortest_path_length(graph.reverse(copy=False), lane, cutoff=4))
        }
        self.ids = np.array(list(self.lanes))
        self.paths = dict(nx.all_pairs_shortest_path(graph, cutoff=4))
        self.transitions = np.full((len(self.ids), len(self.ids)), 75.0)
        for i, a in enumerate(self.ids):
            for j, b in enumerate(self.ids):
                if b in self.paths[a]:
                    self.transitions[i, j] = (len(self.paths[a][b]) - 1) * .6
        # Index dense centerline samples for heading-aware map matching.
        from scipy.spatial import cKDTree
        point_lists, heading_lists, owner = [], [], []
        for i, lane in enumerate(self.lanes.values()):
            pts = lane.center
            direction = np.gradient(pts, axis=0)
            point_lists.append(pts)
            heading_lists.append(np.arctan2(direction[:, 1], direction[:, 0]))
            owner.extend([i] * len(pts))
        self.point_index = cKDTree(np.concatenate(point_lists))
        self.point_heading = np.concatenate(heading_lists)
        self.point_owner = np.array(owner)

    def on_road(self, pose, size):
        return shapely.covers(self.drivable, shapely.polygons(corners(pose, size)))

    def classify(self, lane):
        if lane in self.circulating:
            return 2
        if lane in self.entry or lane in self.yield_lanes:
            return 1
        if lane in self.exit:
            return 3
        return 0

    @lru_cache(maxsize=4096)
    def route(self, lane_ids):
        if not lane_ids or any(not self.graph.has_edge(a, b) for a, b in pairwise(lane_ids)):
            raise ValueError(f"Disconnected route {lane_ids}")
        parts = [self.lanes[i].center for i in lane_ids]
        joined = [parts[0]]
        for previous, part in pairwise(parts):
            joined.append(part[1:] if np.linalg.norm(previous[-1] - part[0]) < 1e-6 else part)
        lengths = [LineString(parts[0]).length]
        lengths.extend(LineString(np.vstack((previous[-1], part))).length
                       for previous, part in pairwise(parts))
        path = Route(np.concatenate(joined), lane_ids, np.cumsum(lengths))
        return path

    def map_match(self, pose):
        stride = 10
        data = pose[np.r_[np.arange(0, len(pose) - 1, stride), len(pose) - 1]]
        distances, near = self.point_index.query(data[:, :2], k=20)
        cost = distances ** 2 + 10 * wrap(data[:, 2, None] - self.point_heading[near]) ** 2
        emission = np.full((len(data), len(self.ids)), 200.0)
        np.minimum.at(emission, (np.arange(len(data))[:, None], self.point_owner[near]), cost)
        best = emission[0]
        parent = np.empty_like(emission, dtype=np.int16)
        for i in range(1, len(data)):
            all_costs = best[:, None] + self.transitions
            parent[i] = all_costs.argmin(axis=0)
            best = emission[i] + all_costs[parent[i], np.arange(len(self.ids))]
        seq = [int(np.argmin(best))]
        for i in range(len(data) - 1, 0, -1):
            seq.append(parent[i, seq[-1]])
        matched = self.ids[seq[::-1]]
        route = [int(matched[0])]
        for a, b in pairwise(matched):
            if b not in self.paths[a]:
                return None
            route.extend(int(i) for i in self.paths[a][b][1:])
        return tuple(route)


@lru_cache(maxsize=1)
def road_graph() -> RoundaboutRoadGraph:
    """Share the default Neuweiler map within each worker process."""
    return RoundaboutRoadGraph()
