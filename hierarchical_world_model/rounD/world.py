"""25 Hz curved reference tracking, empirical takeover and causal gap acceptance."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np

from hierarchical_world_model.src.highway import _highway_classes
from highway_env.road.lane import AbstractLane
from highway_env.road.road import RoadNetwork
from highway_env.vehicle.kinematics import Vehicle
from process_dataset.rounD.config import HISTORY, N
from process_dataset.rounD.road import Route
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

DT = .04
FORECAST = np.arange(0, 1.501, .2)
FORECAST = np.r_[FORECAST, 1.5]
FORECAST_FRAMES = np.round(FORECAST / DT).astype(int)
INTERVAL = 5


class CurvedLane(AbstractLane):
    def __init__(self, identifier, points, speed_limit):
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        self.path = Route(points, [identifier], [length])
        self.length, self.speed_limit = self.path.s[-1], speed_limit

    def local_coordinates(self, position):
        return self.path.to_frenet(np.r_[position, 0.])[:2]

    def position(self, longitudinal, lateral):
        return self.path.from_frenet(longitudinal, lateral)[:2]

    def heading_at(self, longitudinal):
        return float(self.path.from_frenet(longitudinal)[2])

    def width_at(self, longitudinal):
        return 3.5

    def to_config(self):
        return {"id": int(self.path.lane_ids[0]), "points": self.path.points.tolist(), "speed_limit": self.speed_limit}


class RoundVehicle(Vehicle):
    MIN_SPEED = 0.

    def __init__(self, road, pose, speed, dimensions, path, index):
        self.LENGTH, self.WIDTH = map(float, dimensions)
        self.path, self.lane_index = path, (str(index), str(index + 1), 0)
        self.active_lane_index = self.lane_index
        # RoadObject queries the network in its constructor. Each actor has
        # an intended route, and on-road tests use the Lanelet2 polygons.
        super().__init__(None, pose[:2], float(pose[2]), float(speed))
        self.road = road
        self.on_state_update()
        self.impact = None

    def on_state_update(self):
        self.lane_index = self.active_lane_index
        self.lane = self.road.network.get_lane(self.lane_index)

    def handle_collisions(self, other, dt=0):
        # Query upstream oriented-polygon contact at this integration frame.
        # No speculative contact impulses are applied to the next step.
        delta = other.position - self.position
        if delta @ delta > ((self.diagonal + other.diagonal) / 2) ** 2:
            return
        super().handle_collisions(other, 0.)
        self.impact = other.impact = None


@dataclass(frozen=True)
class NPC:
    desired_speed: float
    acceleration: float
    comfortable_brake: float
    time_gap: float
    minimum_gap: float
    accepted_gap: float

    def follow(self, speed, leader_speed, gap):
        desired = self.minimum_gap + max(0., speed * self.time_gap
                  + speed * (speed - leader_speed) / (2 * np.sqrt(self.acceleration * self.comfortable_brake)))
        term = (desired / max(.1, gap)) ** 2 if np.isfinite(gap) else 0.
        return float(self.acceleration * (1 - (speed / self.desired_speed) ** 4 - term))


@dataclass(frozen=True)
class Control:
    position_gain: float = 2.0
    speed_gain: float = 3.5
    lookahead_s: float = .30
    accel_limit: float = 4.0
    brake_limit: float = 7.0
    steering_limit: float = .68
    boundary_horizon_s: float = .28


@dataclass
class WorldAssets:
    errors: np.ndarray
    npc: NPC
    control: Control
    deviation_m: float
    deviation_speed: float


def snapshot(vehicles):
    return np.array([[*v.position, v.heading, v.speed, v.action["acceleration"], v.action["steering"]] for v in vehicles])


def tangent(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def steer_for_target(vehicle, target, limit):
    rear = vehicle.position - vehicle.LENGTH / 2 * tangent(vehicle.heading)
    difference = target - rear
    direction = tangent(vehicle.heading)
    lateral = direction[0] * difference[1] - direction[1] * difference[0]
    return float(np.clip(np.arctan2(2 * vehicle.LENGTH * lateral, max(difference @ difference, .2)), -limit, limit))


def track_reference(vehicle, reference, frame, settings):
    curvature = abs(float(vehicle.path.curvature(reference[frame, 4])))
    lookahead = settings.lookahead_s / (1. + 11 * curvature)
    future = min(frame + max(3, round(lookahead / DT)), len(reference) - 1)
    upcoming = reference[future]
    desired_rear = upcoming[:2] - vehicle.LENGTH / 2 * tangent(upcoming[2])
    yaw_offset = wrap(upcoming[2] - vehicle.heading)
    if np.linalg.norm(upcoming[:2] - vehicle.position) < .5:
        steering = float(np.clip(.9 * yaw_offset, -settings.steering_limit, settings.steering_limit))
    else:
        steering = steer_for_target(vehicle, desired_rear, settings.steering_limit)
    prior = reference[frame]
    local_error = (prior[:2] - vehicle.position) @ tangent(prior[2])
    next_frame = min(frame + 1, len(reference) - 1)
    dv = (reference[next_frame, 3] - prior[3]) / DT
    accel = settings.speed_gain * (prior[3] - vehicle.speed) + settings.position_gain * local_error + .55 * dv
    return accel, steering


def forward(path, state):
    s, d, yaw = path.to_frenet(state[:3])
    acceleration = np.clip(state[4], -5., 3.)
    horizon = FORECAST if acceleration >= 0 else np.minimum(FORECAST, state[3] / -acceleration)
    advance = state[3] * horizon + .5 * acceleration * horizon ** 2
    path_pose = path.from_frenet(s + advance, d * np.exp(-FORECAST), yaw * np.exp(-FORECAST * 2))
    path_pose[0] = state[:3]
    return path_pose


def reference_future(ref, frame, current, path):
    selected = ref[np.minimum(frame + FORECAST_FRAMES, len(ref) - 1), :3].copy()
    # Current tracking error is carried forward with decaying influence.
    weight = np.exp(-2.5 * FORECAST)
    offset = current[:3] - selected[0]
    offset[2] = wrap(offset[2])
    selected += weight[:, None] * offset
    return selected


def perturb(pose, errors):
    u = tangent(pose[:, 2])
    v = np.column_stack((-u[:, 1], u[:, 0]))
    path = np.broadcast_to(pose, (len(errors), *pose.shape)).copy()
    path[:, :, :2] += errors[:, :, 0, None] * u + errors[:, :, 1, None] * v
    path[:, :, 2] += errors[:, :, 2]
    return path


@lru_cache(maxsize=4096)
def approach_merges(path, circulating):
    return [float(path.lane_end[i])
            for i, (a, b) in enumerate(pairwise(path.lane_ids)) if a not in circulating and b in circulating]


@lru_cache(maxsize=16384)
def merge_conflict_zones(entrant, through, circulating):
    """Shared entry/ring corridor, indexed by directed distance on both routes."""
    zones = []
    samples = (through.s[1:] + through.s[:-1]) / 2
    samples = samples[np.isin(through.lane(samples), list(circulating))]
    if not len(samples):
        return zones
    crossing = through.from_frenet(samples)
    for s in approach_merges(entrant, circulating):
        join = entrant.from_frenet(s)
        outgoing = entrant.from_frenet(s + 2.)
        distances = np.linalg.norm(crossing[:, :2] - join[:2], axis=1)
        aligned = np.abs(wrap(crossing[:, 2] - outgoing[2])) < .85
        near = aligned & (distances < 3.1)
        if near.any():
            i = int(np.argmin(np.where(near, distances, np.inf)))
            zones.append((s, float(samples[i]), join, crossing[i]))
    return zones


def leader_for(path, state, others, dimensions, own):
    coordinate = path.to_frenet(state[:3])
    route_state = path.to_frenet(others[:, :3])
    forward_gap = route_state[:, 0] - coordinate[0]
    laterally_near = np.abs(route_state[:, 1] - coordinate[1]) < .55 * (dimensions[:, 1] + own[1])
    route_projection = path.from_frenet(route_state[:, 0], route_state[:, 1])
    near_route = np.linalg.norm(route_projection[:, :2] - others[:, :2], axis=-1) < 1.0
    same = (np.abs(route_state[:, 2]) < .42) & (forward_gap > .1) & laterally_near & near_route
    if same.any():
        gaps = np.where(same, forward_gap - (dimensions[:, 0] + own[0]) / 2, np.inf)
        leader = int(gaps.argmin())
        return float(others[leader, 3]), float(gaps[leader])
    return float(state[3]), float("inf")


def merge_gap(path, state, other_paths, others, circulating):
    """Current route-based arrival estimate, using states at this frame only."""
    coordinate = path.to_frenet(state[:3])
    ahead = [s for s in approach_merges(path, circulating) if -.5 < s - coordinate[0] < 24]
    if not ahead:
        return float("inf"), float("inf"), -1
    s = ahead[0]
    xy = path.from_frenet(s)[:2]
    distance = s - coordinate[0]
    earliest, slot = float("inf"), -1
    for i, (route, actor) in enumerate(zip(other_paths, others)):
        if np.linalg.norm(actor[:2] - xy) > 28:
            continue
        zones = merge_conflict_zones(path, route, circulating)
        shared = [ring_s for entry_s, ring_s, _, _ in zones if entry_s == s]
        if not shared:
            continue
        current, lateral, angle = route.to_frenet(actor[:3])
        if route.lane(current) not in circulating or abs(angle) > .65 or abs(lateral) > 2.2:
            continue
        travel = shared[0] - current
        if -4.0 < travel < 28:
            arrival = max(0., travel - 1.5) / max(actor[3], .5)
            planned = max(0., distance - 1.5) / max(state[3], 2.)
            if slot < 0 or abs(arrival - planned) < abs(earliest - planned):
                earliest, slot = arrival, i
    return distance, earliest, slot


def occupancy_start(poses, gate, size):
    direction = tangent(gate[2])
    delta = poses[..., :2] - gate[:2]
    longitudinal = delta @ direction
    lateral = delta @ np.array([-direction[1], direction[0]])
    present = (np.abs(longitudinal) <= 1.45 + size[0] / 2) & (np.abs(lateral) <= 1.35 + size[1] / 2)
    return np.min(np.where(present, FORECAST, np.inf), axis=-1)


def newly_conflicting_arrivals(path_a, path_b, ego, npc, actual, expected, following, size_a, size_b, circulating, gap):
    added = np.zeros(len(actual), dtype=bool)
    for entrant, through, entr_state, ring_state, entr_size, ring_size, ego_enters in (
        (path_a, path_b, ego, npc, size_a, size_b, True),
        (path_b, path_a, npc, ego, size_b, size_a, False),
    ):
        for entry_s, ring_s, entry_gate, ring_gate in merge_conflict_zones(entrant, through, circulating):
            if np.linalg.norm(entr_state[:2] - entry_gate[:2]) > 18 or np.linalg.norm(ring_state[:2] - ring_gate[:2]) > 22:
                continue
            s_entry = entrant.to_frenet(entr_state[:3])[0]
            s_ring = through.to_frenet(ring_state[:3])[0]
            if s_entry > entry_s + 1.5 or not -ring_size[0] < ring_s - s_ring < 24:
                continue
            if through.lane(s_ring) not in circulating:
                continue
            if ego_enters:
                actual_enter = occupancy_start(actual, entry_gate, entr_size)
                nominal_enter = occupancy_start(expected, entry_gate, entr_size)
                actual_ring = nominal_ring = occupancy_start(following, ring_gate, ring_size)
            else:
                actual_enter = nominal_enter = occupancy_start(following, entry_gate, entr_size)
                actual_ring = occupancy_start(actual, ring_gate, ring_size)
                nominal_ring = occupancy_start(expected, ring_gate, ring_size)
            finite = np.isfinite(actual_enter) & np.isfinite(actual_ring)
            actual_delta = np.full(len(actual), np.inf)
            nominal_delta = actual_delta.copy()
            np.subtract(actual_enter, actual_ring, out=actual_delta, where=finite)
            np.subtract(nominal_enter, nominal_ring, out=nominal_delta,
                        where=np.isfinite(nominal_enter) & np.isfinite(nominal_ring))
            added |= (np.abs(actual_delta) < gap) & (np.abs(actual_delta) + .20 < np.abs(nominal_delta))
    return added


def newly_unsafe_following(actual, expected, following, ego, npc, size_a, size_b):
    direction = tangent(npc[2])
    normal = np.array([-direction[1], direction[0]])
    half_length = (size_a[0] + size_b[0]) / 2
    initial = ego[:2] - npc[:2]
    if not .1 < initial @ direction < 24 or abs(initial @ normal) > 2.4 or abs(wrap(ego[2] - npc[2])) > .45:
        return np.zeros(len(actual), dtype=bool)
    tangent_future = tangent(following[..., 2])
    normal_future = np.stack((-tangent_future[..., 1], tangent_future[..., 0]), axis=-1)
    change, nominal = actual[..., :2] - following[..., :2], expected[..., :2] - following[..., :2]
    new_gap = np.sum(change * tangent_future, axis=-1) - half_length
    old_gap = np.sum(nominal * tangent_future, axis=-1) - half_length
    same_lane = np.abs(np.sum(change * normal_future, axis=-1)) < .53 * (size_a[1] + size_b[1])
    return (same_lane & (new_gap < 1.1 + .4 * npc[3]) & (old_gap - new_gap > .65)).any(axis=1)


def autonomous(vehicles, values, i, scene, npc, steering_limit, present):
    vehicle, path, state = vehicles[i], scene.paths[i], values[i]
    other = (np.arange(len(values)) != i) & present
    leader_speed, gap = leader_for(path, state, values[other], scene.size[other], scene.size[i])
    distance, arrival, _ = merge_gap(path, state, [p for j, p in enumerate(scene.paths) if other[j]],
                                     values[other], frozenset(scene.graph.circulating))
    s, d, _ = path.to_frenet(state[:3])
    move = max(2.2, state[3] * .36)
    curvature_cap = np.sqrt(2.6 / max(.003, abs(float(path.curvature(s + move)))))
    acceleration = min(npc.follow(state[3], leader_speed, gap), (curvature_cap - state[3]) * 1.5)
    eta = max(0., distance - 1.5) / max(state[3], 2.)
    if distance < 24 and np.isfinite(arrival) and abs(arrival - eta) < npc.accepted_gap:
        stopping_distance = max(.25, distance - vehicle.LENGTH / 2 - .7)
        acceleration = min(acceleration, (np.sqrt(2 * npc.comfortable_brake * stopping_distance) - state[3]) * 2)
        if stopping_distance < .4:
            acceleration = min(acceleration, -2.5 * state[3])
    center = path.from_frenet(s + move, np.clip(d * .70, -.6, .6))
    rear = center[:2] - vehicle.LENGTH / 2 * tangent(center[2])
    return acceleration, steer_for_target(vehicle, rear, steering_limit)


def controls_forecast(state, length, accelerations, steerings, horizon):
    """Small command-held bicycle rollout used for map-only control feasibility."""
    az = np.arctan(.5 * np.tan(steerings))
    stop = np.where(accelerations < 0, state[3] / np.maximum(-accelerations, 1e-8), np.inf)
    t = np.minimum(stop[:, None], horizon)
    distance = state[3] * t + .5 * accelerations[:, None] * t ** 2
    yaw_change = 2 * np.sin(az[:, None]) / length * distance
    direction = state[2] + az[:, None] + yaw_change / 2
    displacement = distance[..., None] * np.sinc(yaw_change / (2 * np.pi))[..., None] * tangent(direction)
    result = np.concatenate((state[:2] + displacement, (state[2] + yaw_change)[..., None]), axis=-1)
    # The first step matches the actual HighwayEnv Euler update exactly.
    result[:, 0, :2] = state[:2] + DT * state[3] * tangent(state[2] + az)
    result[:, 0, 2] = state[2] + DT * state[3] * np.sin(az) * 2 / length
    return result


def constrained_tracking(graph, values, sizes, commands, controlled, settings):
    if settings.boundary_horizon_s <= 0 or not controlled:
        return
    # First filter the nominal commands in one batched footprint query.
    h = settings.boundary_horizon_s
    horizons = np.array([DT, .33 * h, .67 * h, h])
    proposals = np.concatenate([
        controls_forecast(values[i], sizes[i, 0], commands[i:i + 1, 0], commands[i:i + 1, 1], horizons)
        for i in controlled
    ])
    legal = graph.on_road(proposals, sizes[controlled, None, :] + [.15, .42])
    for k in np.flatnonzero(~legal.all(axis=-1)):
        i = controlled[k]
        accel, steering = commands[i]
        steer = np.clip(steering + np.array([0., -.09, .09, -.20, .20, -.35, .35, -.55, .55]),
                        -settings.steering_limit, settings.steering_limit)
        options = np.stack(np.meshgrid(np.unique(np.maximum(
            [accel, min(accel, -1.75), min(accel, -4.), -settings.brake_limit], -values[i, 3] / DT)),
            steer, indexing="ij"), axis=-1).reshape(-1, 2)
        proposed = controls_forecast(values[i], sizes[i, 0], options[:, 0], options[:, 1], horizons)
        admissible = graph.on_road(proposed, sizes[i])
        longest = np.cumprod(admissible, axis=1).sum(axis=-1)
        inset = graph.on_road(proposed, sizes[i] + [.08, .31]).sum(axis=-1)
        cost = ((options - commands[i]) / [6., .22]) ** 2
        best = np.argmin(cost.sum(axis=-1) - 100 * longest - .85 * inset)
        commands[i] = options[best]


class World:
    def __init__(self, scene, references, assets, *, mode="selective", historical=None):
        self.scene, self.references, self.assets = scene, references, assets
        self.mode, self.frame = mode, 0
        self.count = len(scene.routes)
        self.size = scene.size
        _, Road, _, _, _ = _highway_classes()
        network = RoadNetwork()
        self.vehicles = []
        self.road = Road(network, vehicles=self.vehicles)
        self.present = np.zeros((N, self.count), dtype=bool)
        self.exited = np.zeros(self.count, dtype=bool)
        for i, (route, (first, _), data) in enumerate(zip(scene.paths, scene.activity, scene.physical)):
            lane = CurvedLane(i, route.points, 13.89)
            network.add_lane(str(i), str(i + 1), lane)
            vehicle = RoundVehicle(self.road, references[i, first, :3], data[3], data[4:6], route, i)
            self.vehicles.append(vehicle)
        self.present[0] = scene.activity[:, 0] == 0
        self.road.vehicles = [v for i, v in enumerate(self.vehicles) if self.present[0, i]]
        self.trace = np.zeros((N, self.count, 6), dtype=float)
        self.trace[0] = snapshot(self.vehicles)
        self.switched = np.zeros(self.count, dtype=bool)
        self.takeovers = []
        self.collision_pairs = set()
        self.offroad = np.zeros(self.count, dtype=bool)
        self.first_violation = None
        self.commands = np.zeros((N - 1, self.count, 2))
        self.occupancy_release = np.full(self.count, -1)
        self.deviated_frame = -1
        self.first_conflict_frame = -1
        self.front_protection_frames = 0
        self.merge_protection_frames = 0
        self.historical = generated_history(scene) if historical is None else historical[:self.count, :HISTORY].copy()

    def update_boundaries(self):
        """Admit vehicles at map entrances and release only reached road outlets."""
        current = self.present[self.frame]
        np.logical_or(self.present[self.frame - 1], self.scene.activity[:, 0] == self.frame, out=current)
        for i in np.flatnonzero(current & (self.scene.activity[:, 1] < N - 1)
                                & (self.scene.activity[:, 1] <= self.frame)):
            last = self.scene.activity[i, 1]
            vehicle, target = self.vehicles[i], self.references[i, last]
            if np.linalg.norm(vehicle.position - target[:2]) > 1.6:
                continue
            state = np.r_[vehicle.position, vehicle.heading]
            if vehicle.path.to_frenet(state)[0] >= target[4] - .45:
                current[i] = False
                self.exited[i] = True
        self.road.vehicles = [v for i, v in enumerate(self.vehicles) if current[i]]
        joining = current & ~self.present[self.frame - 1]
        for i in np.flatnonzero(joining):
            for j in np.flatnonzero(current):
                if i != j and (not joining[j] or i < j):
                    self.vehicles[i].handle_collisions(self.vehicles[j], 0.)

    def check_takeover(self, values, external):
        if self.mode == "autonomous":
            self.switched[1:] |= self.present[self.frame, 1:]
            return
        if self.mode != "selective" or not external:
            return
        ego = values[0]
        nominal = self.references[0, self.frame]
        speed_delta = abs(ego[3] - nominal[3])
        position_delta = np.linalg.norm(ego[:2] - nominal[:2])
        if position_delta < self.assets.deviation_m and speed_delta < self.assets.deviation_speed:
            return
        if self.deviated_frame < 0:
            self.deviated_frame = self.frame
        ego_real = forward(self.scene.paths[0], ego)
        ego_nominal = self.references[0, np.minimum(self.frame + FORECAST_FRAMES, N - 1), :3]
        errors = self.assets.errors
        eligible = self.present[self.frame, 1:] & ~self.switched[1:]
        if not eligible.any():
            return
        actual = perturb(ego_real, errors[:, 0])
        expected = perturb(ego_nominal, errors[:, 0])
        for i in np.flatnonzero(eligible) + 1:
            if np.linalg.norm(ego[:2] - values[i, :2]) > 28:
                continue
            npc_ref = reference_future(self.references[i], self.frame, values[i], self.scene.paths[i])
            following = perturb(npc_ref, errors[:, 1])
            hits = (oriented_box_gap(actual, self.size[0], following, self.size[i]) <= 0).any(axis=1)
            nominal_hits = (oriented_box_gap(expected, self.size[0], following, self.size[i]) <= 0).any(axis=1)
            new = hits & ~nominal_hits
            circulating = frozenset(self.scene.graph.circulating)
            merge = newly_conflicting_arrivals(
                self.scene.paths[0], self.scene.paths[i], ego, values[i], actual, expected, following,
                self.size[0], self.size[i], circulating, float(np.clip(.75 * self.assets.npc.accepted_gap, .85, 1.15)),
            )
            rear = newly_unsafe_following(actual, expected, following, ego, values[i], self.size[0], self.size[i])
            new |= merge | rear
            if new.any():
                if self.first_conflict_frame < 0:
                    self.first_conflict_frame = self.frame
                self.switched[i] = True
                self.takeovers.append({"frame": self.frame, "slot": i, "support": int(new.sum()) / 16.,
                                       "nominal_support": int(nominal_hits.sum()) / 16.,
                                       "merge_support": int(merge.sum()) / 16., "following_support": int(rear.sum()) / 16.,
                                       "trigger_pos_delta_m": float(position_delta),
                                       "trigger_speed_delta_mps": float(speed_delta),
                                       "state_jump_m": 0.})

    def step(self, ego_command=None, *, external=False):
        if self.frame >= N - 1:
            raise ValueError("The 5.96 s window is complete")
        f = self.frame
        values = self.trace[f]
        if f % INTERVAL == 0:
            self.check_takeover(values, external)
        settings = self.assets.control
        commands = self.commands[f]
        present = self.present[f]
        active = np.flatnonzero(present)
        for i in active:
            vehicle = self.vehicles[i]
            if i == 0 and ego_command is not None:
                accel, steer = ego_command
            elif i and self.switched[i]:
                accel, steer = autonomous(self.vehicles, values, i, self.scene, self.assets.npc,
                                          settings.steering_limit, present)
            else:
                accel, steer = track_reference(vehicle, self.references[i], f, settings)
            acc = float(np.clip(accel, max(-settings.brake_limit, -vehicle.speed / DT), settings.accel_limit))
            steering = float(np.clip(steer, -settings.steering_limit, settings.steering_limit))
            commands[i] = acc, steering
        controlled = active[int(external):].tolist()
        constrained_tracking(self.scene.graph, values, self.size, commands, controlled, settings)
        for i in active:
            vehicle, (acc, steering) = self.vehicles[i], commands[i]
            vehicle.act({"acceleration": float(acc), "steering": float(steering)})
        self.road.step(DT)
        self.frame += 1
        self.update_boundaries()
        current = self.trace[self.frame] = snapshot(self.vehicles)
        active = np.flatnonzero(self.present[self.frame])
        self.offroad[active] |= ~self.scene.graph.on_road(current[active, :3], self.size[active])
        if any(v.crashed for v in self.vehicles):
            for k, i in enumerate(active):
                for j in active[k + 1:]:
                    if oriented_box_gap(current[i, :3], self.size[i], current[j, :3], self.size[j]) <= 0:
                        self.collision_pairs.add((i, j))
        if self.first_violation is None and (self.offroad[0] or any(i == 0 for i, _ in self.collision_pairs)):
            self.first_violation = self.frame
        for record in self.takeovers:
            i = record["slot"]
            if self.occupancy_release[i] >= 0:
                continue
            if not self.present[self.frame, i]:
                self.occupancy_release[i] = self.frame
                continue
            # Release the conflict window once the cause separates and current
            # route-based projection no longer supports any box interaction.
            if self.frame % INTERVAL == 0 and self.frame > record["frame"]:
                e, b = [forward(self.scene.paths[j], current[j]) for j in (0, i)]
                if (oriented_box_gap(e, self.size[0], b, self.size[i]) > 1.).all():
                    self.occupancy_release[i] = self.frame
        return self.first_violation is None

    def valid_trace(self):
        return self.trace[:self.frame + 1]

    def summary(self):
        trace = self.valid_trace()
        route = self.scene.paths[0]
        s = route.to_frenet(trace[:, 0, :3])[:, 0]
        return {"collision": any(i == 0 for i, _ in self.collision_pairs), "offroad": bool(self.offroad[0]),
                "background_offroad": int(self.offroad[1:].sum()),
                "background_collision": any(i != 0 for i, _ in self.collision_pairs),
                "progress_m": float(s[-1] - s[0]), "terminal_frame": self.frame,
                "takeovers": len(self.takeovers), "deviated_frame": self.deviated_frame,
                "conflict_frame": self.first_conflict_frame,
                "front_protection_frames": self.front_protection_frames, "merge_protection_frames": self.merge_protection_frames,
                "finite": bool(np.isfinite(trace).all())}


def generated_history(scene):
    t = np.arange(-HISTORY, 0) * DT
    result = []
    for route, s0, info in zip(scene.paths, scene.initial_s(), scene.physical):
        s = s0 + t * info[3]
        poses = route.from_frenet(s, info[1], info[2] * np.exp(t))
        velocity = tangent(poses[:, 2]) * info[3]
        result.append(np.column_stack((poses, velocity, np.zeros(len(t)))))
    return np.stack(result)
