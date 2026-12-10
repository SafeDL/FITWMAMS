"""Drive a shared Lanelet2 traffic world with local HighwayEnv physics."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import LineString

from hierarchical_world_model.exid_ind.curved_support import corridor_control
from hierarchical_world_model.src.highway import _highway_classes

_, Road, RoadNetwork, _, Vehicle = _highway_classes()
from highway_env.road.lane import AbstractLane

from hierarchical_world_model.rounD.world import (
    DT,
    FORECAST,
    FORECAST_FRAMES,
    INTERVAL,
    NPC,
    Control,
    constrained_tracking,
    forward,
    leader_for,
    occupancy_start,
    perturb,
    reference_future,
    snapshot,
    steer_for_target,
    tangent,
    track_reference,
)
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

IND_CORRIDOR_CLEARANCE = (.02, .04)


class CurvedLane(AbstractLane):
    def __init__(self, route, speed_limit, width):
        self.path = route
        self.length = route.s[-1]
        self.speed_limit, self.width = speed_limit, width

    def local_coordinates(self, position):
        return self.path.to_frenet(np.r_[position, 0.])[:2]

    def position(self, longitudinal, lateral):
        return self.path.from_frenet(longitudinal, lateral)[:2]

    def heading_at(self, longitudinal):
        return float(self.path.from_frenet(longitudinal)[2])

    def width_at(self, longitudinal):
        return self.width


class CurvedVehicle(Vehicle):
    MIN_SPEED = 0.

    def __init__(self, road, pose, speed, dimensions, path, index, max_speed):
        self.LENGTH, self.WIDTH = map(float, dimensions)
        self.MAX_SPEED = max_speed
        self.path, self.active_lane_index = path, (f"source_{index}", f"target_{index}", 0)
        super().__init__(None, pose[:2].copy(), float(pose[2]), float(speed))
        self.road = road
        self.on_state_update()

    def on_state_update(self):
        self.lane_index = self.active_lane_index
        self.lane = self.road.network.get_lane(self.lane_index)

    def handle_collisions(self, other, dt=0):
        delta = other.position - self.position
        if delta @ delta > ((self.diagonal + other.diagonal) / 2)**2:
            return
        super().handle_collisions(other, 0.)
        self.impact = other.impact = None


@dataclass(frozen=True)
class Assets:
    dataset: str
    models: tuple[NPC, ...]
    errors: np.ndarray
    speed_limit: float
    deviation_m: float
    deviation_speed: float
    interaction_distance: float
    control: Control = Control()

    def __post_init__(self):
        errors = np.asarray(self.errors)
        if errors.shape != (16, 2, len(FORECAST), 3) or not np.isfinite(errors).all():
            raise ValueError("The traffic world requires 16 whole paired empirical error trajectories")
        if self.dataset not in {"exiD", "inD"} or len(self.models) != 2:
            raise ValueError("Expected one passenger and one heavy-vehicle NPC fit")


def occupancy_mask(scene):
    return (np.arange(FRAMES)[:, None] >= scene.activity[:, 0]) & (np.arange(FRAMES)[:, None] <= scene.activity[:, 1])


@lru_cache(maxsize=16384)
def conflict_geometry(first, second):
    """Return directed progress coordinates where two route centerlines meet."""
    a, b = LineString(first.points), LineString(second.points)
    if first is second or not shapely.intersects(a, b):
        return ()
    inter = shapely.intersection(a, b)
    seen = []
    for part in shapely.get_parts(inter):
        if part.is_empty:
            continue
        if part.geom_type == "Point" or part.geom_type == "LineString":
            xy = np.asarray(part.coords[0])
        else:
            continue
        pose = np.r_[xy, 0.]
        s, t = first.to_frenet(pose)[0], second.to_frenet(pose)[0]
        if all(np.hypot(s - u, t - v) > 3. for u, v in seen):
            seen.append((float(s), float(t)))
    return tuple(seen)


def lane_set(path, progress, gap):
    return frozenset(map(int, path.lane(progress + np.array([-gap, -.5 * gap, -1., 0., 1.]))))


def has_priority(dataset, graph, yielding, blocker, s, t, own_distance, other_distance):
    first, second = lane_set(yielding, s, 28.), lane_set(blocker, t, 28.)
    if dataset == "exiD":
        return (any(graph.lanes[i].role in {"onramp", "interchange"} for i in first)
                and all(graph.lanes[i].role == "through" for i in second))
    if any((a, b) in graph.priority_pairs for a in first for b in second):
        return True
    if any((b, a) in graph.priority_pairs for a in first for b in second):
        return False
    # Vehicles already occupying a geometrically crossing region clear first.
    return -8. < other_distance < 3. and own_distance > 4.


def gap_proposal(dataset, graph, path, state, size, other_paths, states, *, distance_cap):
    own_s = path.to_frenet(state[:3])[0]
    best = (float("inf"), float("inf"))
    for other, rival in zip(other_paths, states, strict=True):
        if np.linalg.norm(state[:2] - rival[:2]) > distance_cap * 1.45:
            continue
        other_s, lateral, angle = other.to_frenet(rival[:3])
        if abs(lateral) > 3.6 or abs(angle) > .95:
            continue
        for s, t in conflict_geometry(path, other):
            a, b = s - own_s, t - other_s
            if not (.5 < a < distance_cap and -8. < b < distance_cap):
                continue
            if not has_priority(dataset, graph, path, other, s, t, a, b):
                continue
            arrive = max(0., b) / max(rival[3], .6)
            planned = max(0., a - size[0] / 2) / max(state[3], .6)
            delta = abs(arrive - planned)
            if delta < best[1]:
                best = (a, delta)
    return best


def reachable_merge(scene, path, state):
    """Return the planned lateral transition before the actor has committed."""
    s = path.to_frenet(state[:3])[0]
    here = int(path.lane(s))
    next_lane = int(path.lane(s + max(10., state[3] * 1.05)))
    if not scene.graph.lateral.has_edge(here, next_lane):
        return None
    current = scene.graph.lanes[here].path
    p, lateral, yaw = current.to_frenet(state[:3])
    if abs(lateral) > .85 or abs(yaw) > .16 or p < 0. or p > current.s[-1]:
        return None
    return current, scene.graph.lanes[next_lane].path


def merge_incentive(model, state, own_size, current, target, rivals, sizes):
    """Evaluate target-lane ego benefit and the observable target follower loss."""
    lead, gap = leader_for(current, state, rivals, sizes, own_size)
    current_acc = model.follow(state[3], lead, gap)
    s = target.to_frenet(state[:3])[0]
    on_target = target.from_frenet(s)
    inserted = np.r_[on_target, state[3:]]
    lead, gap = leader_for(target, inserted, rivals, sizes, own_size)
    target_acc = model.follow(state[3], lead, gap)
    relative = target.to_frenet(rivals[:, :3])
    behind = (relative[:, 0] < s) & (abs(relative[:, 1]) < 1.65) & (abs(relative[:, 2]) < .30)
    if not behind.any():
        return target_acc - current_acc, np.inf
    index = int(np.where(behind, relative[:, 0], -np.inf).argmax())
    actor = rivals[index]
    own_gap = max(.1, s - relative[index, 0] - (own_size[0] + sizes[index, 0]) / 2)
    other = np.arange(len(rivals)) != index
    leader, original_gap = leader_for(target, actor, rivals[other], sizes[other], sizes[index])
    prior = model.follow(actor[3], leader, original_gap)
    forecast = model.follow(actor[3], state[3], own_gap)
    return target_acc - current_acc + .30 * (forecast - prior), forecast


def autonomous_command(scene, values, vehicles, slot, active, assets, own_corridor):
    path, state = scene.paths[slot], values[slot]
    model = assets.models[int(scene.classes[slot] != 0)]
    near = (active != slot) & (np.linalg.norm(values[active, :2] - state[:2], axis=1) <= assets.interaction_distance * 1.5)
    others = active[near]
    rivals = values[others]
    leader_speed, gap = leader_for(path, state, rivals, scene.size[others], scene.size[slot])
    cap = assets.interaction_distance * .85
    distance, delay = gap_proposal(assets.dataset, scene.graph, path, state, scene.size[slot],
                                   [scene.paths[j] for j in others], rivals, distance_cap=cap)
    s, d, _ = path.to_frenet(state[:3])
    move = max(2.2, state[3] * .34)
    curvature_cap = upcoming_speed_limit(path, state, model, assets.speed_limit)
    acceleration = min(model.follow(state[3], leader_speed, gap), (curvature_cap - state[3]) * 1.5)
    if distance < cap and delay < model.accepted_gap:
        stopping_distance = max(.10, distance - vehicles[slot].LENGTH / 2 - .85)
        acceleration = min(acceleration, (np.sqrt(2 * model.comfortable_brake * stopping_distance) - state[3]) * 2)
        if stopping_distance < .35:
            acceleration = min(acceleration, -2.5 * state[3])
    merge = reachable_merge(scene, path, state) if assets.dataset == "exiD" else None
    got_merge_hold = False
    if merge:
        current, target = merge
        incentive, rear_acceleration = merge_incentive(model, state, scene.size[slot], current, target, rivals,
                                                     scene.size[others])
        if rear_acceleration < -2.0 * model.comfortable_brake or (incentive < -.6 and delay < model.accepted_gap):
            s, d, _ = current.to_frenet(state[:3])
            if s + move < current.s[-1] - scene.size[slot, 0] / 2:
                path = current
                acceleration = min(acceleration, 0.)
                got_merge_hold = True
    lateral_gain = .20 if assets.dataset == "inD" else .65
    lateral = float(np.clip(lateral_gain * d, -.8, .8))
    guided = not got_merge_hold and own_corridor[0, 4] <= s + move <= own_corridor[-1, 4]
    if guided:
        # A lane-change corridor is indexed by map progress. The autonomous
        # longitudinal policy uses current traffic only, independent of its pace.
        lateral = float(np.interp(s + move, own_corridor[:, 4], own_corridor[:, 5]))
        course = np.unwrap(own_corridor[:, 2])
        pose = np.asarray([np.interp(s + move, own_corridor[:, 4], axis) for axis in
                           (own_corridor[:, 0], own_corridor[:, 1], course)])
    else:
        pose = path.from_frenet(s + move, lateral)
    if assets.dataset == "inD" or not scene.graph.on_road(pose, scene.size[slot] + [.10, .18]):
        offsets = (np.asarray([lateral, 0., -.25, .25, -.55, .55, -.85, .85]) if assets.dataset == "inD"
                   else lateral + np.asarray([0., -.25, .25, -.55, .55, -.85, .85]))
        candidate = path.from_frenet(s + move, offsets)
        admissible = scene.graph.on_road(candidate, scene.size[slot] + [.10, .18])
        if admissible.any():
            pose = candidate[np.argmin(np.where(admissible, (offsets - lateral)**2, np.inf))]
    rear = pose[:2] - vehicles[slot].LENGTH / 2 * tangent(pose[2])
    return acceleration, steer_for_target(vehicles[slot], rear, assets.control.steering_limit)


def newly_constrained(actual, expected, following, size_a, size_b, speed):
    """Compare causal and intended interaction under each of 16 shared draws."""
    gap = oriented_box_gap(actual, size_a, following, size_b)
    nominal_gap = oriented_box_gap(expected, size_a, following, size_b)
    collision = ((gap <= 0.) & (nominal_gap > 0.)).any(axis=1)
    axis = tangent(following[..., 2])
    normal = np.stack((-axis[..., 1], axis[..., 0]), axis=-1)
    change = actual[..., :2] - following[..., :2]
    nominal = expected[..., :2] - following[..., :2]
    longitudinal, lateral = np.sum(change * axis, axis=-1), np.abs(np.sum(change * normal, axis=-1))
    old_long = np.sum(nominal * axis, axis=-1)
    old_lateral = np.abs(np.sum(nominal * normal, axis=-1))
    min_length = (size_a[0] + size_b[0]) / 2
    max_lateral = (size_a[1] + size_b[1]) / 2 + .12
    threshold = min_length + .38 * speed + .8
    following_pressure = ((longitudinal > 0.) & (longitudinal < threshold) & (lateral < max_lateral)
                          & ((old_long > longitudinal + .7) | (old_lateral >= max_lateral))
                          & (np.abs(wrap(actual[..., 2] - following[..., 2])) < .62)).any(axis=1)
    return collision | following_pressure, nominal_gap


def changed_conflict(scene, assets, slot, ego, actor, actual, expected, following):
    """Check arrival changes at a merge or crossing using directed map gates."""
    ego_path, npc_path = scene.paths[0], scene.paths[slot]
    ego_s, npc_s = (p.to_frenet(state[:3])[0] for p, state in ((ego_path, ego), (npc_path, actor)))
    result = np.zeros((2, len(actual)), dtype=bool)
    threshold = assets.models[int(scene.classes[slot] != 0)].accepted_gap
    for s, t in conflict_geometry(ego_path, npc_path):
        da, db = s - ego_s, t - npc_s
        if not (-5. < da < assets.interaction_distance and -5. < db < assets.interaction_distance):
            continue
        yields = has_priority(assets.dataset, scene.graph, npc_path, ego_path, t, s, db, da)
        other_yields = has_priority(assets.dataset, scene.graph, ego_path, npc_path, s, t, da, db)
        if not (yields or other_yields):
            continue
        ego_gate, npc_gate = ego_path.from_frenet(s), npc_path.from_frenet(t)
        real = occupancy_start(actual, ego_gate, scene.size[0])
        nominal = occupancy_start(expected, ego_gate, scene.size[0])
        own = occupancy_start(following, npc_gate, scene.size[slot])
        close_real = np.isfinite(real) & np.isfinite(own)
        close_nominal = np.isfinite(nominal) & np.isfinite(own)
        real_gap, nominal_gap = np.full(len(actual), np.inf), np.full(len(actual), np.inf)
        np.subtract(real, own, out=real_gap, where=close_real)
        np.subtract(nominal, own, out=nominal_gap, where=close_nominal)
        real_gap, nominal_gap = np.abs(real_gap), np.abs(nominal_gap)
        result[0] |= (real_gap < threshold) & (real_gap + .20 < nominal_gap)
        result[1] |= (nominal_gap < threshold) & (nominal_gap + .35 < real_gap)
    return result


def spatially_disjoint_opposing(scene, slot, ego, actor, actual, expected, following):
    """Opposite-direction traffic needs a physically supported crossing or intrusion."""
    if abs(wrap(ego[2] - actor[2])) < 2.35:
        return False
    gaps = [oriented_box_gap(candidate, scene.size[0], following, scene.size[slot]) for candidate in (actual, expected)]
    if min(np.min(gap) for gap in gaps) <= .35:
        return False
    a, b = scene.paths[0], scene.paths[slot]
    here, other = a.to_frenet(ego[:3])[0], b.to_frenet(actor[:3])[0]
    return not any(-3. < s - here < 3. + 1.5 * ego[3] and -3. < t - other < 3. + 1.5 * actor[3]
                   for s, t in conflict_geometry(a, b))


def upcoming_speed_limit(path, state, model, limit):
    """Brake for mapped curvature far enough ahead to meet the lateral bound."""
    s = path.to_frenet(state[:3])[0]
    distance = np.linspace(1.5, max(6., 1.45 * state[3]), 8)
    curvature = np.maximum(np.abs(path.curvature(s + distance)), .0001)
    lateral_cap = np.sqrt(2.55 / curvature)
    return float(np.minimum(limit, np.sqrt(lateral_cap**2 + 2 * model.comfortable_brake * distance)).min())


class CurvedWorld:
    """Reference execution with an immutable, current-state-triggered takeover."""

    def __init__(self, scene, references, assets=None, *, mode="selective", background_only=False,
                 control=None, speed_limit=None):
        if mode not in {"reference", "autonomous", "selective"} or (mode != "reference" and assets is None):
            raise ValueError("The requested traffic mode requires frozen assets")
        self.scene, self.references, self.assets, self.mode = scene, np.asarray(references), assets, mode
        self.control = assets.control if assets else control or Control()
        self.speed_limit = assets.speed_limit if assets else float(speed_limit)
        self.count = len(scene.route_keys)
        if (self.references.shape != (self.count, FRAMES, 6) or not np.isfinite(self.references).all()
                or scene.activity[0, 0] != 0 or not np.isfinite(self.speed_limit)):
            raise ValueError("Invalid inputs to the curved traffic world")
        self.enabled = np.ones(self.count, bool)
        self.enabled[0] = not background_only
        self.size = scene.size
        self.road = Road(RoadNetwork())
        self.vehicles = []
        for i, (path, first, dims) in enumerate(zip(scene.paths, scene.activity[:, 0], scene.size, strict=True)):
            lane_limit = scene.graph.lanes[int(path.lane(references[i, first, 4]))].speed_limit
            lane = CurvedLane(path, lane_limit, width=3.5)
            self.road.network.add_lane(f"source_{i}", f"target_{i}", lane)
            self.vehicles.append(CurvedVehicle(self.road, references[i, first, :3], scene.c0[i, 3], dims,
                                              path, i, self.speed_limit))
        self.frame = 0
        self.present = np.zeros((FRAMES, self.count), bool)
        self.present[0] = (scene.activity[:, 0] == 0) & self.enabled
        self.trace = np.zeros((FRAMES, self.count, 6))
        self.trace[0] = snapshot(self.vehicles)
        self.commands = np.zeros((FRAMES - 1, self.count, 2))
        self.corridor_clearance = IND_CORRIDOR_CLEARANCE if assets and assets.dataset == "inD" else None
        self.corridor_control_steps = np.zeros(self.count, dtype=int)
        self.corridor_control_changes = np.zeros(self.count, dtype=int)
        self.switched = np.zeros(self.count, bool)
        self.takeovers = []
        self.offroad = np.zeros(self.count, bool)
        self.first_offroad_frame = np.full(self.count, -1, dtype=int)
        self.first_contact_frame = np.full(self.count, -1, dtype=int)
        self.exit_frames = np.full(self.count, -1, dtype=int)
        self.ego_map_exit = scene.graph.exits.get(int(self.vehicles[0].path.lane_ids[-1])) if scene.graph.spec.revised_geometry else None
        self.collision_pairs = set()
        self.first_violation = None
        self._test_current_geometry()

    @property
    def complete(self):
        return self.frame == FRAMES - 1 or self.exit_frames[0] >= 0

    def _test_current_geometry(self):
        active = np.flatnonzero(self.present[self.frame])
        self.road.vehicles = [self.vehicles[i] for i in active]
        values = self.trace[self.frame]
        legal = self.scene.graph.on_road(values[active, :3], self.size[active])
        cleared = False
        if self.ego_map_exit is not None and len(active) and active[0] == 0 and self.frame > 0 and not self.offroad[0]:
            at_exit, cleared = self.ego_map_exit.state(values[0, :3], self.size[0])
            legal[0] |= at_exit
        invalid = active[~legal]
        self.first_offroad_frame[invalid[self.first_offroad_frame[invalid] < 0]] = self.frame
        self.offroad[invalid] = True
        a, b = np.triu_indices(len(active), 1)
        i, j = active[a], active[b]
        collided = oriented_box_gap(values[i, :3], self.size[i], values[j, :3], self.size[j]) <= 0.
        for left, right in zip(i[collided], j[collided]):
            self.vehicles[left].handle_collisions(self.vehicles[right], 0.)
            self.collision_pairs.add((int(left), int(right)))
            for actor in (left, right):
                if self.first_contact_frame[actor] < 0:
                    self.first_contact_frame[actor] = self.frame
        if self.first_violation is None and (self.offroad[0] or any(i == 0 for i, _ in self.collision_pairs)):
            self.first_violation = self.frame
        if cleared and self.first_violation is None:
            self.exit_frames[0] = self.frame

    def _advance_presence(self):
        starts, ends = self.scene.activity.T
        present = self.present[self.frame]
        present[:] = (self.present[self.frame - 1] | (starts == self.frame)) & self.enabled & (self.exit_frames < 0)
        retiring = np.flatnonzero(present & (ends < FRAMES - 1) & ((ends < self.frame) | self.switched))
        for i in retiring:
            vehicle, destination = self.vehicles[i], self.references[i, ends[i]]
            state = np.r_[vehicle.position, vehicle.heading]
            normal = tangent(destination[2] + np.pi / 2)
            longitudinal = (state[:2] - destination[:2]) @ tangent(destination[2])
            lateral = abs((state[:2] - destination[:2]) @ normal)
            if -.6 <= longitudinal <= max(2., vehicle.speed * .12) and lateral < 1.65 and abs(wrap(state[2] - destination[2])) < .8:
                self.exit_frames[i] = self.frame

    def _takeover(self, values, external):
        present = self.present[self.frame]
        if self.mode == "autonomous":
            self.switched[1:] |= present[1:]
        if self.mode != "selective" or not external or not present[0]:
            return
        ego, f = values[0], self.frame
        nominal = self.references[0, f]
        dx, dv = float(np.linalg.norm(ego[:2] - nominal[:2])), float(abs(ego[3] - nominal[3]))
        if dx < self.assets.deviation_m and dv < self.assets.deviation_speed:
            return
        errors = self.assets.errors
        nominal_ego = self.references[0, np.minimum(f + FORECAST_FRAMES, FRAMES - 1), :3]
        actual_ego = forward(self.scene.paths[0], ego)
        expected = perturb(nominal_ego, errors[:, 0])
        actual = perturb(actual_ego, errors[:, 0])
        for i in np.flatnonzero(present[1:] & ~self.switched[1:]) + 1:
            if np.linalg.norm(ego[:2] - values[i, :2]) > self.assets.interaction_distance:
                continue
            forecast = reference_future(self.references[i], f, values[i], self.scene.paths[i])
            geometric_support = min(np.linalg.norm(actual_ego[:, :2] - forecast[:, :2], axis=-1).min(),
                                    np.linalg.norm(nominal_ego[:, :2] - forecast[:, :2], axis=-1).min())
            neighborhood = (self.size[0, 0] + self.size[i, 0]) / 2 + max(2.5, .40 * values[i, 3])
            if geometric_support > neighborhood:
                continue
            if spatially_disjoint_opposing(self.scene, i, ego, values[i], actual_ego, nominal_ego, forecast):
                continue
            following = perturb(forecast, errors[:, 1])
            new, nominal_gap = newly_constrained(actual, expected, following, self.size[0], self.size[i], values[i, 3])
            arrival, release = changed_conflict(self.scene, self.assets, i, ego, values[i], actual, expected, following)
            support = int((new | arrival | release).sum())
            if support:
                self.switched[i] = True
                self.takeovers.append({"frame": f, "slot": int(i), "support": support / 16,
                                       "nominal_support": float((nominal_gap <= 0).any(axis=1).mean()),
                                       "arrival_support": float(arrival.mean()), "release_support": float(release.mean()),
                                       "position_delta_m": dx, "speed_delta_mps": dv, "state_jump_m": 0.})

    def step(self, ego_command=None, *, external=False):
        f = self.frame
        if f >= FRAMES - 1:
            raise ValueError("The reference window is complete")
        values = self.trace[f]
        if f % INTERVAL == 0:
            self._takeover(values, external)
        active = np.flatnonzero(self.present[f])
        for i in active:
            vehicle = self.vehicles[i]
            if i == 0 and ego_command is not None:
                acceleration, steering = ego_command
            elif i > 0 and self.switched[i]:
                acceleration, steering = autonomous_command(
                    self.scene, values, self.vehicles, i, active, self.assets, self.references[i])
            else:
                acceleration, steering = track_reference(vehicle, self.references[i], f, self.control)
            lower = max(-self.control.brake_limit, -vehicle.speed / DT)
            upper = min(self.control.accel_limit, max(0., (self.speed_limit - vehicle.speed) / DT))
            self.commands[f, i] = (np.clip(acceleration, lower, upper),
                                   np.clip(steering, -self.control.steering_limit, self.control.steering_limit))
        controlled = [int(i) for i in active if i != 0 or not external]
        nominal = [i for i in controlled if not self.switched[i]]
        constrained_tracking(self.scene.graph, values, self.size, self.commands[f], nominal, self.control)
        for i in controlled:
            if self.switched[i]:
                command = self.commands[f, i]
                choice = corridor_control(self.scene.graph, self.vehicles[i].path, values[i], self.size[i],
                                          command, self.control, clearance=self.corridor_clearance)
                if self.corridor_clearance is not None:
                    self.corridor_control_steps[i] += 1
                    self.corridor_control_changes[i] += not np.array_equal(command, choice)
                self.commands[f, i] = choice
        for i in active:
            a, steer = self.commands[f, i]
            self.vehicles[i].act({"acceleration": float(a), "steering": float(steer)})
        self.road.step(DT)
        self.frame += 1
        self.trace[self.frame] = snapshot(self.vehicles)
        self._advance_presence()
        self._test_current_geometry()
        return self.first_violation is None


def qualify_background(scene, reference, speed_limit, *, control=Control()):
    """Run no-ADS traffic through all 149 actual HighwayEnv advances."""
    from normalizing_flow.exid_ind.curved_conditions import legal

    if not legal(scene):
        return {"qualified": False, "world_valid_prefix": False, "initial_legal": False, "physical_steps": 0}
    world = CurvedWorld(scene, reference, mode="reference", background_only=True,
                        control=control, speed_limit=speed_limit)
    for _ in range(FRAMES - 1):
        world.step()
    offroad = world.offroad[1:].any()
    collisions = bool(world.collision_pairs)
    valid = bool(not offroad and not collisions)
    return {"qualified": valid, "world_valid_prefix": valid, "initial_legal": True,
            "background_offroad": bool(offroad), "background_collision": collisions, "physical_steps": world.frame}
