"""Find native-LQR witnesses using only the observed actor states and map geometry."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ads.common.observations import to_local
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.planner import DECISION_FRAMES
from hierarchical_world_model.rounD.world import (
    DT,
    FORECAST,
    autonomous,
    forward,
    leader_for,
    merge_gap,
    tangent,
)
from process_dataset.rounD.config import N
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


@dataclass(frozen=True)
class Response:
    name: str
    family: str
    pace: float = 1.
    acceleration: float = 0.


PACE = (Response("pace_match_1.15", "pace", 1.15), Response("pace_match_1.30", "pace", 1.30))


ESCAPE = (Response("rear_escape_boost_1.5", "pace", 1.15, 1.5), Response("rear_escape_boost_2.5", "pace", 1.30, 2.5))


YIELD = (Response("yield_until_clear", "yield", .95, -2.5),
         Response("firm_brake_2.5", "yield", 1., -2.5), Response("firm_brake_4.5", "yield", 1., -4.5))


TRACK = (Response("autonomous", "track"), Response("moderate", "track", .80), Response("slow", "track", .60))


def strategies(family):
    if family == "rear":
        return (*ESCAPE, *PACE, TRACK[0], *YIELD, *TRACK[1:])
    if family == "offroad":
        return (TRACK[0], TRACK[1], *PACE, YIELD[0], TRACK[2], *YIELD[1:], *ESCAPE)
    return (YIELD[0], YIELD[1], TRACK[0], YIELD[2], TRACK[1], *PACE, *ESCAPE, TRACK[2])


def command(world, response):
    """Use the current focal state, currently present neighbors, and route geometry."""
    values, scene = world.trace[world.frame], world.scene
    control, npc = world.assets.control, world.assets.npc
    present = world.present[world.frame]
    ego, path = values[0], scene.paths[0]
    speed = ego[3]
    nominal, steering = autonomous(world.vehicles, values, 0, scene, npc, control.steering_limit, present)
    s, d, _ = path.to_frenet(ego[:3])
    lane = scene.graph.lanes[int(path.lane(s))]
    if response.family == "track":
        return min(nominal, 1.5 * (lane.speed_limit * response.pace - speed)), steering

    ids = np.flatnonzero(present[1:]) + 1
    actors = values[ids]
    leader, gap = leader_for(path, ego, actors, scene.size[ids], scene.size[0])
    gate, arrival, _ = merge_gap(path, ego, [scene.paths[i] for i in ids], actors, frozenset(scene.graph.circulating))
    eta = max(0., gate - 1.5) / max(speed, 2.)
    merge_blocked = arrival <= 4. and arrival - eta < npc.accepted_gap and eta - arrival < npc.accepted_gap + .8
    forward_blocked = gap < max(3.0, 1.1 * speed + .75 * max(0., speed - leader))
    curb_speed = np.sqrt(2.6 / max(.003, abs(float(path.curvature(s + max(2.2, speed * .36))))))
    target = min(lane.speed_limit, curb_speed, npc.desired_speed * response.pace)

    if response.family == "yield":
        braking = abs(response.acceleration)
        if response.name == "yield_until_clear" and arrival <= 4. and gate <= 18.:
            margin = max(0., gate - scene.size[0, 0] / 2 - 1.)
            # Aim for a stop ahead of the merge, then reevaluate the observed
            # occupancy every step. Release only when the gap is sufficient.
            gate_speed = np.sqrt(2 * braking * margin)
            if merge_blocked or arrival <= eta + npc.accepted_gap:
                return min(nominal, np.clip(2. * (gate_speed - speed), -braking, 0.)), steering
        urgent = gap < max(2.5, speed * .6 + max(0., speed - leader)**2 / (2 * braking))
        if urgent or (merge_blocked and gate <= max(6., speed**2 / (2 * braking) + 4.)):
            return min(nominal, -braking), steering
        return min(nominal, 1.5 * (target - speed)), steering

    if forward_blocked or merge_blocked or abs(d) > .8:
        return min(nominal, 1.5 * (target - speed)), steering
    location = path.to_frenet(actors[:, :3])
    behind = s - location[:, 0]
    chasing = ((behind > .1) & (behind < 22.) & (np.abs(location[:, 2]) < .55)
               & (np.abs(location[:, 1] - d) < .55 * (scene.size[ids, 1] + scene.size[0, 1]))
               & (actors[:, 3] > speed + 1.0))
    boost = response.acceleration if chasing.any() else 0.
    if boost:
        target = min(lane.speed_limit, curb_speed, max(target, float(actors[chasing, 3].max()) + .5))
    return min(1.5 * (target - speed), max(nominal, boost, 1.5)), steering


def starts_for(scene, trace, present, terminal, contact_actor):
    """Choose at most three reached decision states from the failed execution."""

    def decision(frame):
        return max(0, frame // DECISION_FRAMES * DECISION_FRAMES)

    options = list(dict.fromkeys(filter(None, (decision(terminal - offset) for offset in (15, 30, 50, 75)))))
    if contact_actor is not None and options:
        slot = contact_actor
        gaps = oriented_box_gap(trace[:terminal, 0, :3], scene.size[0],
                                trace[:terminal, slot, :3], scene.size[slot])
        visible = np.flatnonzero(present[:terminal, slot] & (gaps < 8.))
        if visible.size:
            first = decision(int(visible[0]))
            options.sort(key=lambda point: (abs(point - first), point))
    reached = options[:3]
    return [*reached, 0]


def background_failure(world):
    return bool(world.offroad[1:].any() or any(a != 0 for a, _ in world.collision_pairs))


def validate_prefix(expected, world):
    if not np.array_equal(expected, world.valid_trace()[:len(expected)]):
        raise ValueError("Causal witness changed the already executed state prefix")


def safe(world):
    stats = world.summary()
    expected = world.scene.physical[0, 6:9].sum()
    required = min(6., max(.75, .22 * expected))
    return (world.frame == N - 1 and stats["finite"] and not world.offroad.any()
            and not world.collision_pairs and stats["progress_m"] >= required)


def labels_in_context(trajectory, frame, context):
    rows = np.arange(len(trajectory)) * DT
    query = frame * DT + (np.arange(80) + 1) * .1
    angle = np.interp(query, rows, np.unwrap(trajectory[:, 0, 2]))
    pos = np.stack([np.interp(query, rows, trajectory[:, 0, i]) for i in (0, 1)], axis=-1)
    heading = context["heading"]
    origin = context["position"] - context["offset"] * tangent(heading)
    rear = pos - context["offset"] * tangent(angle)
    poses = np.column_stack((to_local(rear, np.r_[origin, tangent(heading)]), wrap(angle - heading))).astype(np.float32)
    return poses, query <= rows[-1] + 1e-8


PLAN_TIMES = .1 * np.arange(1, 81)


GAP_PACE = Response("visible_gap_pace", "pace")


GAP_YIELD = Response("visible_gap_yield", "yield", acceleration=-2.5)


def earlier_reached_start(starts, terminal):
    if len(starts) < 4:
        return starts
    early = max(DECISION_FRAMES, (terminal - 75) // DECISION_FRAMES * DECISION_FRAMES)
    return list(dict.fromkeys([*starts[:2], early, starts[-1]]))


def projected_acceleration(world, response):
    """Compare local accelerations against extrapolations of observed neighbors."""
    scene, frame = world.scene, world.frame
    values, control = world.trace[frame], world.assets.control
    ids = np.flatnonzero(world.present[frame, 1:]) + 1
    offsets = np.linalg.norm(values[ids, :2] - values[0, :2], axis=1)
    ids = ids[offsets < 28.]
    baseline, _ = command(world, response)
    if not ids.size:
        return baseline
    actors = np.stack([forward(scene.paths[slot], values[slot]) for slot in ids], axis=1)
    path, speed = scene.paths[0], values[0, 3]
    s, d, heading = path.to_frenet(values[0, :3])
    lane = scene.graph.lanes[int(path.lane(s))]
    candidates = np.clip([baseline, -4.5, -2.5, -1., 0., 1.5, 2.5, control.accel_limit],
                         -control.brake_limit, control.accel_limit)
    speed_cap = np.sqrt(2.6 / max(.003, abs(float(path.curvature(s + max(speed * .5, 2.))))))
    limit = min(lane.speed_limit, speed_cap)
    times = FORECAST[None, :]
    velocity = np.clip(speed + candidates[:, None] * times, 0., max(limit, speed))
    travel = np.cumsum((velocity[:, 1:] + velocity[:, :-1]) * np.diff(times) * .5, axis=1)
    travel = np.column_stack((np.zeros(len(candidates)), travel))
    focal = path.from_frenet(s + travel, d * np.exp(-travel / 6.), heading * np.exp(-travel / 4.))
    focal[:, 0] = values[0, :3]
    gaps = oriented_box_gap(focal[:, :, None], scene.size[0], actors[None], scene.size[ids]).min(axis=-1)
    near = gaps[:, 1:] - .75
    road_margin = scene.graph.on_road(focal[:, 1:], scene.size[0])
    preferred = max(baseline, 1.5) if response.family == "pace" else min(baseline, 0.)
    soft_cost = np.maximum(-near, 0.).sum(axis=-1) + .35 * np.abs(candidates - preferred)
    score = soft_cost + 15. * (~road_margin).sum(axis=-1) + 8. * (gaps[:, 1:] <= 0.).sum(axis=-1)
    return float(candidates[score.argmin()])


def route_plan(world, observation, acceleration):
    """Build a locally re-anchored rear-axle plan from current speed and map."""
    state = world.trace[world.frame, 0]
    control = world.assets.control
    path = world.scene.paths[0]
    s, d, heading_error = path.to_frenet(state[:3])
    acceleration = np.clip(acceleration, -control.brake_limit, control.accel_limit)
    lane_limit = world.scene.graph.lanes[int(path.lane(s))].speed_limit
    max_speed = max(lane_limit, state[3]) if acceleration <= 0. else lane_limit
    driven = np.minimum(PLAN_TIMES, 1.20)
    speed = np.clip(state[3] + acceleration * driven, 0., max_speed)
    step_speed = (np.r_[state[3], speed[:-1]] + speed) * .5
    distance = np.cumsum(step_speed) * .1
    # Blend to the directed centerline per metre rather than changing yaw
    # or lateral offset in place when the response stops at a give-way line.
    lateral = d * np.exp(-distance / 6.)
    yaw = np.interp(s + distance, path.heading_s, path.heading) + heading_error * np.exp(-distance / 4.)
    pose = path.from_frenet(s + distance, lateral)
    rear = pose[:, :2] - observation["offset"] * tangent(yaw)
    origin = np.r_[observation["position"] - observation["offset"] * tangent(observation["heading"]),
                   tangent(observation["heading"])]
    local = to_local(rear, origin)
    return np.column_stack((local, wrap(yaw - observation["heading"])))


def execute(scene, reference, assets, response, prefix, factory, observer, *, capture=False):
    world = factory(scene, reference, assets)
    saved, tracker = [], None
    while world.frame < N - 1 and world.first_violation is None:
        frame = world.frame
        if frame < len(prefix):
            action = prefix[frame]
        else:
            if tracker is None or frame % DECISION_FRAMES == 0:
                observation = observer(world)
                if response in (GAP_PACE, GAP_YIELD):
                    acceleration = projected_acceleration(world, response)
                else:
                    acceleration, _ = command(world, response)
                poses = route_plan(world, observation, acceleration)
                tracker = NativeTracker(poses, observation, frame)
                if capture:
                    saved.append((frame, observation))
            action = tracker.command(world)
        world.step(action, external=True)
        if background_failure(world):
            break
    return world, saved


def _solve_native(scene, reference, assets, starts, family, *, factory, observer, trace, commands, present, per_start,
          projected=False):
    spent, trials = 0, []
    choices = strategies(family)
    if projected:
        alternative = (GAP_PACE, GAP_YIELD) if family == "rear" else (GAP_YIELD, GAP_PACE)
        choices = (*choices[:2], *alternative, *choices[2:])
    for start in starts:
        prefix = commands[:start, 0]
        beginning = spent
        for response in choices:
            if per_start - (spent - beginning) < 2 * (N - 1):
                break
            trial, _ = execute(scene, reference, assets, response, prefix, factory, observer)
            spent += trial.frame
            attempt = {"start": start, "response": response.name, "trial_steps": trial.frame, "verification_steps": 0}
            trials.append(attempt)
            if not safe(trial):
                continue
            check, captured = execute(scene, reference, assets, response, prefix, factory, observer, capture=True)
            attempt["verification_steps"] = check.frame
            spent += check.frame
            validate_prefix(trace[:start + 1], check)
            is_replay = (safe(check) and np.array_equal(trial.valid_trace(), check.valid_trace())
                         and np.array_equal(trial.present, check.present) and np.array_equal(trial.commands, check.commands)
                         and np.array_equal(check.present[:start + 1], present[:start + 1])
                         and np.array_equal(check.commands[:start, 0], prefix))
            if not is_replay:
                raise ValueError("Native causal plan could not be replayed exactly")
            labels = []
            for frame, observation in captured:
                target, valid = labels_in_context(check.valid_trace(), frame, observation)
                if valid[0]:
                    labels.append((frame, observation, target, valid))
            return check, labels, spent, trials, response, start
    return None, [], spent, trials, None, None


def nearest_lanes(graph, states):
    distances, index = graph.point_index.query(states[:, :2], k=20)
    yaw_error = wrap(states[:, 2, None] - graph.point_heading[index])
    best = (distances**2 + 10. * yaw_error**2).argmin(axis=1)
    owner = graph.point_owner[index[np.arange(len(states)), best]]
    return graph.ids[owner]


def turn_angle(graph, first, second):
    start, end = graph.lanes[first].center, graph.lanes[second].center
    down, up = start[-1] - start[-2], end[1] - end[0]
    return abs(wrap(np.arctan2(up[1], up[0]) - np.arctan2(down[1], down[0])))


@lru_cache(maxsize=512)
def continuation(graph, lane):
    route = [int(lane)]
    while len(route) < 7:
        current = route[-1]
        following = set(graph.graph.successors(current)).difference(route)
        if not following:
            break
        route.append(min(following, key=lambda candidate: (
            current in graph.circulating and candidate not in graph.circulating,
            turn_angle(graph, current, candidate), candidate)))
    return graph.route(tuple(route))


class ResponseScene:
    def __init__(self, world):
        self.graph = world.scene.graph
        self.size = world.scene.size
        self.physical = world.scene.physical[:1]
        ids = np.flatnonzero(world.present[world.frame, 1:]) + 1
        paths = [None] * len(self.size)
        paths[0] = world.scene.paths[0]
        if ids.size:
            visible = world.trace[world.frame, ids]
            for slot, lane in zip(ids, nearest_lanes(self.graph, visible), strict=True):
                paths[slot] = continuation(self.graph, lane)
        self.paths = tuple(paths)


class CausalResponseWorld:
    def __init__(self, world):
        self.actual = world
        self.cached = (-1, None)

    @property
    def scene(self):
        if self.cached[0] != self.actual.frame:
            self.cached = self.actual.frame, ResponseScene(self.actual)
        return self.cached[1]

    def __getattr__(self, key):
        return getattr(self.actual, key)


def solve(scene, reference, assets, starts, family, *, factory, observer, **options):
    def response_world(*args):
        return CausalResponseWorld(factory(*args))

    def observe(world):
        return observer(world.actual)

    world, *rest = _solve_native(scene, reference, assets, starts, family, factory=response_world,
                               observer=observe, **options)
    return (world.actual if world is not None else None, *rest)
