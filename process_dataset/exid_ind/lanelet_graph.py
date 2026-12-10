"""Directed Lanelet2 corridors in the native recording coordinate system."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree

import networkx as nx
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from process_dataset.shared.geometry import corners, read_lanelet2, wrap
from tools.artifact_paths import PROJECT_ROOT

EXIT_EXTENSION_M = 20.


@dataclass(frozen=True)
class MapSpec:
    path: Path
    site: int
    variant: str
    origin: tuple[float, float]
    speed_limit: float | None
    vehicle_subtypes: frozenset[str]
    revised_geometry: bool = False


def recording_map(dataset, site, recording, *, raw=None, revised_geometry=False):
    if dataset not in {"exiD", "inD"}:
        raise ValueError(f"Unsupported Lanelet2 dataset {dataset!r}")
    raw = Path(raw) if raw is not None else PROJECT_ROOT / "natural_dataset" / dataset
    with (raw / "data" / f"{recording:02d}_recordingMeta.csv").open() as stream:
        meta, = csv.DictReader(stream)
    if int(meta["locationId"]) != site or int(meta["recordingId"]) != recording or float(meta["frameRate"]) != 25.:
        raise ValueError(f"Inconsistent recording metadata for {dataset} site {site}, recording {recording}")
    construction = dataset == "inD" and site == 1 and 11 <= recording <= 17
    variant = "construction" if construction else "standard"
    pattern = f"location{site}{'_construction' if construction else ''}.osm"
    folder = "lanelet2" if dataset == "exiD" else "lanelets"
    path, = (raw / "maps" / folder).glob(f"*/{pattern}")
    speed = float(meta["speedLimit"])
    return MapSpec(path, site, variant, (float(meta["xUtmOrigin"]), float(meta["yUtmOrigin"])),
                   speed if speed > 0 else None, frozenset({"highway" if dataset == "exiD" else "road"}),
                   revised_geometry)


def tags(element):
    return {item.get("k"): item.get("v") for item in element.findall("tag")}


def physical_exclusions(path, relations, ways, nodes):
    areas = {"traffic_island", "vegetation", "keepout", "park", "building"}
    lines = {"curbstone", "road_border", "wall", "fence", "guard_rail"}
    features = []
    for relation in relations:
        attrs = tags(relation)
        if attrs.get("type") == "multipolygon" and attrs.get("subtype") in areas:
            for member in relation.findall("member"):
                if member.get("type") == "way" and member.get("role") == "outer":
                    boundary = [nodes[node] for node in ways[int(member.get("ref"))]]
                    if len(boundary) >= 4 and np.array_equal(boundary[0], boundary[-1]):
                        features.append(shapely.make_valid(Polygon(boundary)))
    for way in ElementTree.parse(path).getroot().findall("way"):
        if tags(way).get("type") in lines:
            points = [nodes[node] for node in ways[int(way.get("id"))]]
            if len(points) >= 2:
                features.append(LineString(points))
    return shapely.union_all(features)


@dataclass(frozen=True)
class MapExit:
    corridor: object
    edge: np.ndarray
    direction: np.ndarray
    outside_obstacles: object

    def state(self, pose, size):
        vertices = corners(pose, size)
        displacement = vertices - self.edge[0]
        station = displacement @ self.direction
        gate = (self.edge - self.edge[0]) @ self.direction
        normal = np.array([-self.direction[1], self.direction[0]])
        lateral, width = displacement @ normal, (self.edge - self.edge[0]) @ normal
        beyond = station >= gate.max()
        stays_in_lane = (~beyond | ((lateral >= width.min() - 1e-6) & (lateral <= width.max() + 1e-6))).all(axis=-1)
        aligned = (np.cos(pose[..., 2]) * self.direction[0] +
                   np.sin(pose[..., 2]) * self.direction[1]) >= np.cos(np.deg2rad(20.))
        reachable = (station.max(axis=-1) >= gate.min()) & (station.max(axis=-1) <= gate.max() + EXIT_EXTENSION_M)
        footprint = shapely.polygons(vertices)
        legal = (aligned & stays_in_lane & reachable & shapely.covers(self.corridor, footprint)
                 & ~shapely.intersects(self.outside_obstacles, footprint))
        cleared = legal & beyond.all(axis=-1)
        return legal, cleared


def distance(points):
    return np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def samples(line, fractions):
    return shapely.get_coordinates(shapely.line_interpolate_point(line, fractions, normalized=True))


class Route:
    """Arc-length Frenet geometry with endpoint tangent extension."""

    def __init__(self, points, lane_ids, lane_end):
        points = np.asarray(points, float)
        self.points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
        if len(self.points) < 2:
            raise ValueError("A route requires at least two distinct points")
        self.delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        self.u = self.delta / self.lengths[:, None]
        self.s = np.r_[0., self.lengths.cumsum()]
        self.heading = np.unwrap(np.arctan2(self.u[:, 1], self.u[:, 0]))
        self.heading_s = (self.s[1:] + self.s[:-1]) / 2
        self.lane_ids = np.asarray(lane_ids)
        self.lane_end = np.asarray(lane_end)
        self._index = cKDTree(self.points) if len(self.points) > 128 else None

    def to_frenet(self, pose):
        pose = np.asarray(pose)
        # Nearby vertices identify candidate edges on the dense centerlines.
        # Short lines use all edges, including tangent projections at the ends.
        if self._index is None:
            indices = np.arange(len(self.lengths))
        else:
            _, nearest = self._index.query(pose[..., :2], k=8)
            indices = np.clip(np.concatenate((nearest - 1, nearest), axis=-1), 0, len(self.lengths) - 1)
        offsets = pose[..., None, :2] - self.points[indices]
        direction = self.u[indices]
        along = np.sum(offsets * direction, axis=-1)
        along = np.minimum(np.maximum(along, 0.), self.lengths[indices])
        rest = offsets - along[..., None] * direction
        chosen = np.sum(rest ** 2, axis=-1).argmin(axis=-1)
        best = np.take_along_axis(np.broadcast_to(indices, along.shape), chosen[..., None], axis=-1)[..., 0]
        along = np.take_along_axis(along, chosen[..., None], axis=-1)[..., 0]
        axis = self.u[best]
        offset = pose[..., :2] - self.points[best]
        progress = self.s[best] + along
        raw_along = np.sum(offset * axis, axis=-1)
        progress = np.where((best == 0) & (raw_along < 0), raw_along, progress)
        progress = np.where((best == len(self.lengths) - 1) & (raw_along > self.lengths[-1]),
                            self.s[-2] + raw_along, progress)
        lateral = axis[..., 0] * offset[..., 1] - axis[..., 1] * offset[..., 0]
        return np.stack((progress, lateral, wrap(pose[..., 2] - self.heading[best])), axis=-1)

    def from_frenet(self, s, d=0., angle=0.):
        s, d, angle = np.broadcast_arrays(s, d, angle)
        idx = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.u) - 1)
        axis = self.u[idx]
        normal = np.stack((-axis[..., 1], axis[..., 0]), axis=-1)
        xy = self.points[idx] + (s - self.s[idx])[..., None] * axis + d[..., None] * normal
        return np.concatenate((xy, wrap(self.heading[idx] + angle)[..., None]), axis=-1)

    def curvature(self, s):
        before, after = np.moveaxis(np.interp(np.asarray(s)[..., None] + [-1., 1.], self.heading_s, self.heading), -1, 0)
        return (after - before) / 2

    def lane(self, s):
        return self.lane_ids[np.clip(np.searchsorted(self.lane_end, s, side="right"), 0, len(self.lane_ids) - 1)]


@dataclass(frozen=True)
class Lanelet:
    identifier: int
    center: np.ndarray
    left: tuple
    right: tuple
    polygon: object
    attributes: dict

    @cached_property
    def path(self):
        return Route(self.center, (self.identifier,), (LineString(self.center).length,))

    @property
    def speed_limit(self):
        value = self.attributes.get("speed_limit")
        return None if value in {None, "none"} else float(value.split()[0]) / 3.6

    @property
    def role(self):
        return next((key for key in ("onramp", "offramp", "interchange") if self.attributes.get(key) == "yes"), "through")


@dataclass(frozen=True)
class Priority:
    identifier: int
    yield_lanes: tuple[int, ...]
    priority_lanes: tuple[int, ...]
    reference_lines: tuple


def lane_geometry(identifier, attrs, members, ways, nodes):
    left, right = ways[members["left"]], ways[members["right"]]
    a, b = (np.array([nodes[i] for i in bound]) for bound in (left, right))
    if np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]) < np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]):
        b, right = b[::-1], right[::-1]
    a_line, b_line = LineString(a), LineString(b)
    fractions = np.linspace(0., 1., 1 + max(2, int(np.ceil(max(a_line.length, b_line.length) / .5))))
    a_sample, b_sample = samples(a_line, fractions), samples(b_line, fractions)
    middle = (a_sample + b_sample) / 2
    direction = np.diff(middle, axis=0)
    leftward = (a_sample - b_sample)[:-1]
    if np.sum(direction[:, 0] * leftward[:, 1] - direction[:, 1] * leftward[:, 0]) < 0:
        a, b, left, right, middle = a[::-1], b[::-1], left[::-1], right[::-1], middle[::-1]
    if "centerline" in members:
        center = LineString([nodes[i] for i in ways[members["centerline"]]])
        middle = samples(center, np.linspace(0., 1., 1 + max(2, int(np.ceil(center.length / .5)))))
        if np.linalg.norm(middle[-1] - (a[0] + b[0]) / 2) < np.linalg.norm(middle[0] - (a[0] + b[0]) / 2):
            middle = middle[::-1]
    return Lanelet(identifier, middle, left, right,
                   shapely.make_valid(Polygon(np.vstack((a, b[::-1])))), attrs)


class LaneletGraph:
    def __init__(self, spec):
        self.spec = spec
        nodes, ways, relations = read_lanelet2(spec.path, origin=spec.origin)
        self.lanes, self.excluded, self.priorities = {}, {}, []
        boundaries = defaultdict(list)
        for relation in relations:
            attrs, identifier = tags(relation), int(relation.get("id"))
            members = defaultdict(list)
            for member in relation.findall("member"):
                members[member.get("role")].append(int(member.get("ref")))
            if attrs.get("type") == "regulatory_element" and attrs.get("subtype") == "right_of_way":
                lines = tuple(LineString([nodes[n] for n in ways[w]]) for w in members["ref_line"])
                self.priorities.append(Priority(identifier, tuple(members["yield"]), tuple(members["right_of_way"]), lines))
            if attrs.get("type") != "lanelet":
                continue
            if attrs.get("subtype") not in spec.vehicle_subtypes:
                self.excluded[identifier] = attrs.get("subtype")
                continue
            bounds = {role: ids[0] for role, ids in members.items() if len(ids) == 1}
            self.lanes[identifier] = lane_geometry(identifier, attrs, bounds, ways, nodes)
            for side in ("left", "right"):
                boundaries[bounds[side]].append((identifier, side))
        self.yield_lanes = frozenset(i for rule in self.priorities for i in rule.yield_lanes)
        self.priority_pairs = frozenset((y, p) for rule in self.priorities for y in rule.yield_lanes
                                        for p in rule.priority_lanes)
        merged = shapely.union_all([lane.polygon for lane in self.lanes.values()], grid_size=1e-6)
        protected = physical_exclusions(spec.path, relations, ways, nodes) if spec.revised_geometry else None
        retained, seams = [], []
        lane_polygons = np.asarray([lane.polygon for lane in self.lanes.values()], dtype=object)
        for part in shapely.get_parts(merged):
            if part.geom_type != "Polygon":
                continue
            holes = []
            for ring in part.interiors:
                hole = Polygon(ring)
                if hole.area <= 1e-8:
                    continue
                if (spec.revised_geometry and hole.area < 2.
                        and (shapely.distance(lane_polygons, hole) < 1e-4).sum() >= 3
                        and not shapely.intersects(protected, hole.buffer(-1e-3))):
                    seams.append(hole)
                else:
                    holes.append(ring)
            retained.append(Polygon(part.exterior, holes))
        self.filled_seams = tuple(seams)
        self.drivable = shapely.union_all(retained)
        shapely.prepare(self.drivable)
        self.conflict_area = shapely.union_all([line for rule in self.priorities for line in rule.reference_lines]).buffer(7.)
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.lanes)
        starts = defaultdict(list)
        for lane in self.lanes.values():
            starts[lane.left[0], lane.right[0]].append(lane.identifier)
        for lane in self.lanes.values():
            self.graph.add_edges_from((lane.identifier, successor) for successor in starts[lane.left[-1], lane.right[-1]]
                                      if successor != lane.identifier)
        self.exits = self.map_exits(nodes, protected) if spec.revised_geometry else {}
        self.lateral = nx.DiGraph()
        self.lateral.add_nodes_from(self.lanes)
        for sides in boundaries.values():
            for a, side_a in sides:
                for b, side_b in sides:
                    if a != b and side_a != side_b:
                        self.lateral.add_edge(a, b)
        connected = self.graph.copy()
        connected.add_edges_from(self.lateral.edges)
        self.transitions = dict(nx.all_pairs_shortest_path(connected, cutoff=4))
        self.ids = np.asarray(list(self.lanes))
        self._id_index = {int(i): j for j, i in enumerate(self.ids)}
        self._match_transitions = np.full((len(self.ids), len(self.ids)), 500.)
        for a, paths in self.transitions.items():
            for b, path in paths.items():
                self._match_transitions[self._id_index[a], self._id_index[b]] = (len(path) - 1) * 1.2
        points, headings, owners = [], [], []
        for i, lane in enumerate(self.lanes.values()):
            points.append(lane.center)
            gradient = np.gradient(lane.center, axis=0)
            headings.append(np.arctan2(gradient[:, 1], gradient[:, 0]))
            owners.append(np.full(len(lane.center), i))
        self.point_index = cKDTree(np.concatenate(points))
        self.point_heading = np.concatenate(headings)
        self.point_owner = np.concatenate(owners)

    def on_road(self, pose, size):
        return shapely.covers(self.drivable, shapely.polygons(corners(pose, size)))

    def map_exits(self, nodes, protected):
        exits = {}
        for lane_id, lane in self.lanes.items():
            if self.graph.out_degree(lane_id) or lane.role == "onramp":
                continue
            edge = np.stack([nodes[lane.left[-1]], nodes[lane.right[-1]]])
            axis = lane.path.u[-1]
            center = edge.mean(axis=0)
            probe = LineString([center + .4 * axis, center + 3. * axis])
            if (self.drivable.intersects(probe) or protected.intersects(probe)
                    or self.drivable.boundary.distance(Point(center)) > 1e-4):
                continue
            strip = Polygon(np.vstack((edge - 1. * axis, (edge + EXIT_EXTENSION_M * axis)[::-1])))
            outside = Polygon(np.vstack((edge, (edge + EXIT_EXTENSION_M * axis)[::-1])))
            # Test the vehicle's footprint during clearance so remote curbs do not close the exit.
            obstacles = shapely.intersection(protected, outside.buffer(-.08))
            corridor = shapely.union(self.drivable, strip, grid_size=1e-6)
            shapely.prepare(corridor)
            exits[lane_id] = MapExit(corridor, edge, axis, obstacles)
        return exits

    @lru_cache(maxsize=4096)
    def route(self, lane_ids, change_bins=()):
        """Connect longitudinal lanelets and smooth observed lateral transitions."""
        if not lane_ids:
            raise ValueError("Empty route")
        if change_bins and len(change_bins) != len(lane_ids) - 1:
            raise ValueError("Expected one change-bin marker per route edge")
        changes = change_bins or (-1,) * (len(lane_ids) - 1)
        parts, lengths, current_start = [], [], 0.
        for (a, b), change in zip(pairwise(lane_ids), changes, strict=True):
            first, second = self.lanes[a].path, self.lanes[b].path
            if change < 0:
                if not self.graph.has_edge(a, b):
                    raise ValueError(f"Disconnected longitudinal route {a}→{b}")
                stop, next_start, bridge = first.s[-1], 0., np.empty((0, 2))
            else:
                if not self.lateral.has_edge(a, b):
                    raise ValueError(f"Disconnected lateral route {a}→{b}")
                stop, next_start, bridge = self._lane_change(first, second, current_start, change)
            part = self._section(first, current_start, stop)
            parts.append(np.concatenate((part, bridge[:len(bridge)//2])))
            lengths.append(len(np.concatenate(parts)))
            parts.append(bridge[len(bridge)//2:])
            current_start = next_start
        last = self.lanes[lane_ids[-1]].path
        parts.append(self._section(last, current_start, last.s[-1]))
        points = np.concatenate(parts)
        progress = distance(points)
        return Route(points, lane_ids, progress[np.r_[np.asarray(lengths, dtype=int) - 1, len(points) - 1]])

    @staticmethod
    def _section(path, begin, end):
        s = np.r_[begin, path.s[(path.s > begin) & (path.s < end)], end]
        return path.from_frenet(s)[:, :2]

    @staticmethod
    def _lane_change(first, second, begin, change):
        anchor = first.s[-1] * change / 20
        speed_independent_extent = np.clip(first.s[-1] * .30, 8., 34.)
        stop = float(np.clip(anchor - speed_independent_extent / 2, begin, first.s[-1]))
        finish = float(np.clip(anchor + speed_independent_extent / 2, stop, first.s[-1]))
        s = np.linspace(stop, finish, max(3, int((finish - stop) / .5) + 1))
        a = first.from_frenet(s)
        b_s = np.clip(second.to_frenet(a)[:, 0], 0., second.s[-1])
        b = second.from_frenet(b_s)
        t = np.linspace(0., 1., len(a))
        blend = t**3 * (10 + t * (-15 + 6 * t))
        bridge = a[:, :2] + blend[:, None] * (b[:, :2] - a[:, :2])
        return stop, float(b_s[-1]), bridge[1:-1]

    def match(self, pose, hints=None):
        """Use geometry, heading and valid native Lanelet IDs to match an observed path."""
        stride = np.unique(np.r_[np.arange(0, len(pose), 8), len(pose) - 1])
        data = pose[stride]
        proximity, near = self.point_index.query(data[:, :2], k=32)
        cost = proximity**2 + 14 * wrap(data[:, 2, None] - self.point_heading[near])**2
        emission = np.full((len(data), len(self.ids)), 225.)
        np.minimum.at(emission, (np.arange(len(data))[:, None], self.point_owner[near]), cost)
        if hints is not None:
            for j, hint in enumerate(hints[stride]):
                # A semicolon means both lanelets overlap the observed footprint.
                for candidate in str(hint).split(";"):
                    if candidate.strip().lstrip("-").isdigit():
                        idx = self._id_index.get(int(candidate))
                        if idx is not None and emission[j, idx] < 26.:
                            emission[j, idx] -= 4.
        best = emission[0]
        parents = np.zeros_like(emission, dtype=np.int16)
        for k in range(1, len(data)):
            previous = best[:, None] + self._match_transitions
            parents[k] = previous.argmin(axis=0)
            best = emission[k] + previous.min(axis=0)
        seq = [best.argmin()]
        for k in range(len(data) - 1, 0, -1):
            seq.append(parents[k, seq[-1]])
        seq = self.ids[seq[::-1]]
        route, changes = [int(seq[0])], []
        for k, (a, b) in enumerate(pairwise(seq)):
            if b not in self.transitions[a]:
                return None
            for before, after in pairwise(self.transitions[a][b]):
                route.append(int(after))
                change = -1
                if not self.graph.has_edge(before, after):
                    first = self.lanes[before].path
                    s = first.to_frenet(data[k + 1])[0]
                    change = int(np.clip(np.rint(20 * s / first.s[-1]), 0, 20))
                changes.append(change)
        return tuple(route), tuple(changes)


@lru_cache(maxsize=32)
def load_graph(spec):
    return LaneletGraph(spec)
