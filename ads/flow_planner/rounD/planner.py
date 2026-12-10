"""Official Diffusion Planner inputs and causal curved-road execution adapter."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from shapely.geometry import LineString

from ads.common.control import lookahead_index, nuplan_center_path
from ads.common.observations import to_local
from ads.common.randomness import PolicyRandomContext
from ads.common.nuplan.features import HISTORY_STEPS, SAMPLE_INTERVAL, rear_offset, sample_history, vector_features
from hierarchical_world_model.rounD.world import DT, World, leader_for, merge_gap, tangent
from process_dataset.rounD.config import K, SEED
from process_dataset.shared.geometry import wrap

EMPTY_GEOMETRY = SimpleNamespace(centerlines=[], lane_widths=[])
DECISION_FRAMES = 5


@lru_cache(maxsize=2)
def map_polylines(graph):
    """Lanelet2 samples in the exact 20-point native vector layout."""
    import shapely

    vectors = []
    for lane in graph.lanes.values():
        shapes = [LineString(geometry) for geometry in (lane.center, lane.left_points, lane.right_points)]
        fractions = np.linspace(0, 1, 21)
        center, left, right = [shapely.get_coordinates(shapely.line_interpolate_point(p, fractions, normalized=True))
                               for p in shapes]
        if not np.isfinite(center).all():
            raise ValueError(f"Empty Lanelet2 centerline {lane.identifier}")
        vectors.append((lane.identifier, lane.speed_limit, center, left[:-1], right[:-1]))
    return vectors


def map_features(scene, world, ego):
    graph = world.scene.graph
    static = map_polylines(graph)
    here = ego[:2]
    nearest = sorted(static, key=lambda a: np.min(np.sum((a[2] - here) ** 2, axis=-1)))
    lanes = np.zeros((70, 20, 12), np.float32)
    limits = np.zeros((70, 1), np.float32)
    mask = np.zeros((70, 1), bool)
    enc = {}
    for i, (key, limit, center, left, right) in enumerate(nearest[:70]):
        local = to_local(center, ego)
        origin = local[:-1]
        light = np.broadcast_to([0., 0., 0., 1.], (20, 4))
        value = np.column_stack((origin, np.diff(local, axis=0), to_local(left, ego) - origin,
                                 to_local(right, ego) - origin, light))
        lanes[i], limits[i, 0], mask[i, 0] = value, limit, True
        enc[key] = (value, limit)
    route_lanes = np.zeros((25, 20, 12), np.float32)
    route_limit = np.zeros((25, 1), np.float32)
    route_mask = np.zeros((25, 1), bool)
    route = world.scene.paths[0]
    pos = route.to_frenet(np.r_[scene.states[0, :2], scene.heading])[0]
    remaining = route.lane_ids[route.lane_end >= pos - 5]
    slot = 0
    for key in remaining:
        if key in enc and slot < 25:
            value, limit = enc[key]
            route_lanes[slot], route_limit[slot, 0], route_mask[slot, 0] = value, limit, True
            slot += 1
    return {"lanes": lanes, "lanes_speed_limit": limits, "lanes_has_speed_limit": mask,
            "route_lanes": route_lanes, "route_lanes_speed_limit": route_limit,
            "route_lanes_has_speed_limit": route_mask}


def build_observation(world):
    trace = world.valid_trace()
    n = world.count
    prior = world.historical
    poses = prior[:, :, :3]
    historical = np.zeros((len(prior[0]) + 1, K + 1, 6), np.float32)
    historical[:-1, :n, :2] = poses.transpose(1, 0, 2)[..., :2]
    historical[:-1, :n, 2:4] = prior.transpose(1, 0, 2)[..., 3:5]
    historical[:-1, :n, 4:6] = (prior[:, :, 5, None] * tangent(poses[:, :, 2])).transpose(1, 0, 2)
    valid = np.zeros(historical.shape[:2], bool)
    valid[:, :n] = world.present[0]
    motion = np.zeros((len(trace), K + 1, 6), np.float32)
    motion[:, :n, :2] = trace[..., :2]
    direction = tangent(trace[..., 2])
    motion[:, :n, 2:4] = trace[..., 3, None] * direction
    motion[:, :n, 4:6] = trace[..., 4, None] * direction
    heading = float(trace[-1, 0, 2])
    # Native SE(2) transforms infer yaw from velocity; retain the measured
    # heading as the coordinate basis when the ego is standing still.
    if trace[-1, 0, 3] < .001:
        motion[-1, 0, 2:4] = .001 * tangent(heading)
    dims = np.zeros((K + 1, 2), np.float32)
    dims[:n] = world.size
    y_rate = float(wrap(trace[-1, 0, 2] - (trace[-2, 0, 2] if len(trace) > 1 else prior[0, -1, 2])) / DT)
    current_valid = np.zeros(K + 1, bool)
    current_valid[:n] = world.present[world.frame]
    scene = SimpleNamespace(states=motion[-1], dimensions=dims, valid=current_valid, heading=heading,
                            steering=float(trace[-1, 0, 5]), yaw_rate=y_rate, geometry=EMPTY_GEOMETRY)
    result, hist_valid = sample_history(motion, world.frame, initial_history=historical, initial_history_valid=valid)
    query = world.frame + np.arange(1 - HISTORY_STEPS, 1) * SAMPLE_INTERVAL / DT
    left = np.clip(np.floor(query + 1e-7).astype(int), 0, world.frame)
    right = np.clip(np.ceil(query - 1e-7).astype(int), 0, world.frame)
    hist_valid[:, :n] &= world.present[left] & world.present[right]
    result[~hist_valid] = 0.
    features, slots, ego = vector_features(scene, result, hist_valid)
    features.update(map_features(scene, world, ego))
    return {"features": features, "slots": slots, "state": scene.states[0].copy(),
            "heading": heading, "offset": rear_offset(scene.dimensions),
            "position": scene.states[0, :2].copy()}


class PlannerTracker:
    def __init__(self, poses, observation, frame):
        self.path = nuplan_center_path(poses, observation["state"], observation["offset"])
        self.speeds = np.linalg.norm(np.diff(self.path, axis=0), axis=-1) / .1
        self.frame = frame

    def command(self, world):
        state = world.trace[world.frame, 0]
        index = min(int(((world.frame - self.frame) * DT + 1e-8) / .1), 79)
        speed = state[3]
        acceleration = float(np.clip(1.5 * (self.speeds[index] - speed), -8, 4))
        local_state = np.r_[state[:2], tangent(state[2]) * max(speed, .001)]
        local = to_local(self.path, local_state)
        target = local[lookahead_index(self.path, local_state)]
        curvature = 2 * target[1] / max(float(target @ target), 1.)
        beta_sine = np.clip(curvature * world.size[0, 0] / 2, -.75, .75)
        steering = float(np.arctan(2 * np.tan(np.arcsin(beta_sine))))
        return acceleration, steering


def protective_acceleration(world, proposed):
    """Apply a causal longitudinal bound while preserving the planner's steering."""
    present = world.present[world.frame].copy()
    present[0] = False
    current = world.trace[world.frame]
    ego, path, size = current[0], world.scene.paths[0], world.size[0]
    others, dimensions = current[present], world.size[present]
    leader, gap = leader_for(path, ego, others, dimensions, size)
    closing = ego[3] - leader
    front_cap = np.inf
    if np.isfinite(gap) and (gap < 1.1 + .45 * ego[3] or closing > .05 and gap / closing < 3.0):
        clear = max(.12, gap - .8)
        safe_speed = leader + min(clear * .65, np.sqrt(5 * clear))
        decelerate = max(closing, 0.) ** 2 / (2 * clear)
        front_cap = min(1.65 * (safe_speed - ego[3]), -.85 * decelerate) if closing > .05 else 1.65 * (safe_speed - ego[3])
    paths = [world.scene.paths[i] for i in np.flatnonzero(present)]
    distance, arrival, actor = merge_gap(path, ego, paths, others, frozenset(world.scene.graph.circulating))
    merge_cap = np.inf
    if actor >= 0 and distance < 22:
        remaining = distance - size[0] / 2 - .65
        eta = max(0., remaining) / max(ego[3], 1.7)
        movement = max(others[actor, 3], 1.3)
        occupied = min(1.7, (dimensions[actor, 0] + 2.8) / movement)
        min_gap = np.clip(world.assets.npc.accepted_gap, 1.0, 2.4)
        if arrival - .65 * min_gap < eta < arrival + occupied + .45 * min_gap:
            target = np.sqrt(2 * min(2.7, world.assets.npc.comfortable_brake) * max(0., remaining - .45))
            merge_cap = min(0., 2.6 * (target - ego[3]), -(ego[3] ** 2) / (2 * max(.4, remaining))
                            if remaining < max(.7, .5 * ego[3]) else 0.)
            if remaining <= .55 and ego[3] < .4:
                merge_cap = min(merge_cap, -ego[3] / DT)
    limited = min(proposed, front_cap, merge_cap)
    if limited < proposed - 1e-6:
        if front_cap <= merge_cap:
            world.front_protection_frames += 1
        else:
            world.merge_protection_frames += 1
    return limited


def rollout_policy(entries, assets, policy, *, limits=None, capture_observations=False,
                   world_factory=World, observer=build_observation, tracker_factory=PlannerTracker):
    """A batched official solver with one locked policy stream per physical rollout."""
    entries = list(entries)
    worlds = [world_factory(scene, ref, assets) for _, scene, ref in entries]
    contexts = [PolicyRandomContext("diffusion_planner", row.get("policy_seed", SEED),
                                   row.get("policy_mode", "search"), row.get("policy_random_id", row["instance_id"]))
                for row, _, _ in entries]
    trackers = [None] * len(entries)
    for world in worlds:
        world.conflict_protection_frames = 0
    limits = limits if limits is not None else [149] * len(entries)
    saved = [[] for _ in worlds]
    active = list(range(len(entries)))
    while active:
        decision_frame = worlds[active[0]].frame
        if decision_frame % DECISION_FRAMES == 0:
            observations = [observer(worlds[i]) for i in active]
            pair = [(contexts[i], decision_frame // DECISION_FRAMES) for i in active]
            with torch.inference_mode():
                native = policy.native_sample(observations, pair).cpu().numpy()
            values = np.concatenate((native[..., :2], np.arctan2(native[..., 3:4], native[..., 2:3])), axis=-1)
            for i, observation, trajectory in zip(active, observations, values):
                trackers[i] = tracker_factory(trajectory, observation, decision_frame)
                if capture_observations:
                    saved[i].append((decision_frame, observation))
        next_active = []
        for i in active:
            world = worlds[i]
            acceleration, steering = trackers[i].command(world)
            still = world.step((acceleration, steering), external=True)
            if still and world.frame < limits[i]:
                next_active.append(i)
        active = next_active
    return worlds, saved
