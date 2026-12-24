"""Lanelet2 and reached HighwayEnv state at the pinned native planner boundary."""

import sys
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

from ads.common.nuplan.features import rear_offset
from hierarchical_world_model.exid_ind.curved_world import DT, tangent
from process_dataset.exid_ind.lanelet_graph import lane_geometry, tags
from process_dataset.shared.geometry import read_lanelet2, wrap
from tools.artifact_paths import PROJECT_ROOT

WORKSPACE = PROJECT_ROOT / "external_resources/nuplan_workspace"
EPOCH_US = 10_000_000
CONTROL_US = 100_000
PHYSICS_US = int(round(DT * 1_000_000))


def vendor_path(name):
    path = PROJECT_ROOT / "external_resources/upstream_code" / name
    if not path.is_dir():
        raise FileNotFoundError(path)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


vendor_path("nuplan-devkit")
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)


def due(frame):
    return frame == 0 or (frame * PHYSICS_US // CONTROL_US > (frame - 1) * PHYSICS_US // CONTROL_US)


def timepoint(frame):
    return TimePoint(EPOCH_US + round(frame * PHYSICS_US))


def vehicle_parameters(size):
    length, width = map(float, size[0])
    offset = rear_offset(size)
    return VehicleParameters(width, length / 2 + offset, length / 2 - offset, offset, length,
                             "Lanelet2 measured motor vehicle", "Lanelet2")


def ego_state(row, frame, vehicle, *, yaw_rate=0., yaw_accel=0., steer_rate=0.):
    x, y, heading, speed, acceleration, steering = row
    axle = np.array([x, y]) - vehicle.rear_axle_to_center * tangent(heading)
    return EgoState.build_from_rear_axle(
        StateSE2(*axle, heading), StateVector2D(speed, 0.), StateVector2D(acceleration, 0.),
        steering, timepoint(frame), vehicle, angular_vel=yaw_rate, angular_accel=yaw_accel,
        tire_steering_rate=steer_rate,
    )


def detected(states, present, size, frame):
    actors = []
    timestamp = timepoint(frame).time_us
    for i in np.flatnonzero(present):
        if i == 0:
            continue
        x, y, heading, speed = states[i, :4]
        token = str(int(i))
        box = OrientedBox(StateSE2(x, y, heading), *map(float, size[i]), 1.6)
        actors.append(Agent(TrackedObjectType.VEHICLE, box, StateVector2D(*(speed * tangent(heading))),
                            SceneObjectMetadata(timestamp, f"{token}:{timestamp}", int(i), token)))
    return DetectionsTracks(TrackedObjects(actors))


@lru_cache(maxsize=1)
def track_table(dataset, recording):
    source = PROJECT_ROOT / "natural_dataset" / dataset / "data" / f"{recording:02d}_tracks.csv"
    columns = ["trackId", "frame", "xCenter", "yCenter", "heading", "lonVelocity", "lonAcceleration"]
    return pd.read_csv(source, usecols=columns).set_index(columns[:2]).sort_index()[columns[2:]]


def logged_past(dataset, recording, frame, ids):
    table = track_table(dataset, recording)
    key = pd.MultiIndex.from_product([ids, np.arange(frame - 50, frame)], names=("trackId", "frame"))
    values = table.reindex(key).to_numpy().reshape(len(ids), 50, 5).transpose(1, 0, 2)
    valid = np.isfinite(values).all(axis=-1)
    values[~valid] = 0.
    values[..., 2] = np.deg2rad(values[..., 2])
    values[..., 3] = np.maximum(values[..., 3], 0.)
    return np.pad(values, ((0, 0), (0, 0), (0, 1))), valid


class WorldInput:
    def __init__(self, world, past=None):
        self.world = world
        self.past = past
        self.vehicle = vehicle_parameters(world.size)
        self.map_api = LaneletMap(world.scene.graph, world.scene.paths[0])
        self.current = {}

    def native_pair(self, frame):
        if frame in self.current:
            return self.current[frame]
        world = self.world
        if frame < 0 and self.past is not None and self.past[1][frame, 0]:
            state, valid = self.past[0][frame], self.past[1][frame]
        elif frame >= 0:
            state, valid = world.trace[frame], world.present[frame]
        else:
            # The earliest visible ego sample initializes missing ego history.
            # Missing neighbors are left absent; no track is synthesized.
            indices = np.flatnonzero(self.past[1][:, 0]) if self.past is not None else []
            earliest = self.past[0][indices[0], 0] if len(indices) else world.trace[0, 0]
            state = np.zeros_like(world.trace[0])
            state[0] = earliest
            valid = np.zeros(world.count, bool)
            valid[0] = True
        pair = ego_state(state[0], frame, self.vehicle), detected(state, valid, world.size, frame)
        self.current[frame] = pair
        return pair

    def build(self, *, history=False):
        world = self.world
        frame = world.frame
        state = world.trace[frame, 0]
        rates = [0., 0., 0.]
        if frame > 0:
            prior = world.trace[frame - 1, 0]
            yaw = wrap(state[2] - prior[2]) / DT
            older_yaw = wrap(prior[2] - world.trace[frame - 2, 0, 2]) / DT if frame > 1 else yaw
            rates = [yaw, (yaw - older_yaw) / DT, (state[5] - prior[5]) / DT]
        elif self.past is not None and self.past[1][-1, 0]:
            # World initialization runs through HighwayEnv. Limited pre-roll
            # measurements inform angular velocity without modifying initial pose.
            rates[0] = wrap(state[2] - self.past[0][-1, 0, 2]) / DT
        ego = ego_state(state, frame, self.vehicle, yaw_rate=rates[0], yaw_accel=rates[1], steer_rate=rates[2])
        tracks = detected(world.trace[frame], world.present[frame], world.size, frame)
        if history:
            clock = frame - np.arange(20, -1, -1) * CONTROL_US / PHYSICS_US
            pairs = [self.native_pair(i) for i in np.floor(clock[:-1]).astype(int)]
            # Causal resampler uses most recent observed physical frame. The
            # history timestamps use the corresponding regular 10 Hz clock.
            states, dets = zip(*pairs)
            ego_buffer = [EgoState(s.car_footprint, s.dynamic_car_state, s.tire_steering_angle,
                                   s.is_in_auto_mode, timepoint(t)) for s, t in zip(states, clock[:-1])] + [ego]
            det_buffer = list(dets) + [tracks]
        else:
            ego_buffer, det_buffer = [ego], [tracks]
        iteration = SimulationIteration(timepoint(frame), frame * PHYSICS_US // CONTROL_US)
        return PlannerInput(iteration, SimpleNamespace(
            current_state=(ego, tracks), ego_state_buffer=ego_buffer, observation_buffer=det_buffer,
            ego_states=ego_buffer), [])


def map_polyline(points, *, dense=False):
    line = LineString(points)
    if dense:
        stations = np.r_[np.arange(0., line.length, .25), line.length]
        points = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    heading = np.arctan2(*(np.gradient(points, axis=0).T[::-1]))
    path = [StateSE2(x, y, yaw) for (x, y), yaw in zip(points, heading, strict=True)]
    return SimpleNamespace(discrete_path=path, linestring=line)


@lru_cache(maxsize=16)
def static_features(graph):
    nodes, ways, relations = read_lanelet2(graph.spec.path, origin=graph.spec.origin)
    lanes, walks = {}, []
    for key, lane in graph.lanes.items():
        lanes[str(key)] = SimpleNamespace(
            id=str(key), polygon=lane.polygon, baseline_path=map_polyline(lane.center, dense=True),
            left_boundary=map_polyline(np.array([nodes[i] for i in lane.left])),
            right_boundary=map_polyline(np.array([nodes[i] for i in lane.right])),
            speed_limit_mps=lane.speed_limit if lane.speed_limit is not None else graph.spec.speed_limit,
        )
    for relation in relations:
        attrs = tags(relation)
        if attrs.get("subtype") != "crosswalk":
            continue
        members = {way.get("role"): int(way.get("ref")) for way in relation.findall("member")
                   if way.get("type") == "way"}
        if {"left", "right"} <= members.keys():
            key = int(relation.get("id"))
            walk = lane_geometry(key, attrs, members, ways, nodes)
            walks.append(SimpleNamespace(id=str(key), polygon=walk.polygon))
    polygons = tuple(SimpleNamespace(id=f"drivable/{i}", polygon=p)
                     for i, p in enumerate(shapely.get_parts(graph.drivable)))
    return lanes, walks, polygons


class LaneletMap:
    """Map projection with ordered fixed task roadblocks and source lane semantics."""

    def __init__(self, graph, route):
        self.lanes, self.walks, self.drivable = static_features(graph)
        self.route = {}
        last = None
        for i, (key, start, end) in enumerate(zip(route.lane_ids, np.r_[0., route.lane_end[:-1]],
                                                  route.lane_end, strict=True)):
            lane = self.lanes[str(key)]
            bound = end + (15. if i == len(route.lane_ids) - 1 and key in graph.exits else 0.)
            if bound - start < .25:
                continue
            stations = np.linspace(start, bound, 1 + max(1, int(np.ceil((bound - start) / .25))))
            path = map_polyline(route.from_frenet(stations)[:, :2])
            identifier = f"task/{i}"
            edge = SimpleNamespace(id=identifier, polygon=lane.polygon, baseline_path=path,
                                   speed_limit_mps=lane.speed_limit_mps, outgoing_edges=[])
            self.route[identifier] = SimpleNamespace(id=identifier, polygon=lane.polygon, interior_edges=[edge])
            if last:
                last.outgoing_edges.append(edge)
            last = edge

    @property
    def ids(self):
        return list(self.route)

    def get_proximal_map_objects(self, query, radius, layers):
        point = Point(query.x, query.y)
        objects = {Layer.LANE: self.lanes.values(), Layer.ROADBLOCK: self.route.values(), Layer.CROSSWALK: self.walks}
        return {layer: [x for x in objects.get(layer, ()) if x.polygon.distance(point) <= radius] for layer in layers}

    def get_map_object(self, identifier, layer):
        if layer == Layer.ROADBLOCK:
            return self.route.get(identifier)
        if layer == Layer.LANE:
            return self.lanes.get(identifier)
        return None
