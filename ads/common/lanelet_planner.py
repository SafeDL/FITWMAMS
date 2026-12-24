"""Official planner features and native tracker on multi-topology Lanelet2 worlds."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import shapely
import torch

from ads.common.instances import file_hash
from ads.common.nuplan.assets import PUBLISHED, official_path
from ads.common.nuplan.features import (
    HISTORY_STEPS,
    SAMPLE_INTERVAL,
    rear_offset,
    vector_features,
)
from ads.common.observations import to_local
from ads.common.randomness import PolicyRandomContext
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.flow_planner.policy import FlowPlannerCandidate, verify_sources
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker, native_api
from ads.flow_planner.rounD.planner import PlannerTracker
from hierarchical_world_model.exid_ind.curved_world import DT, CurvedWorld, tangent
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import read_lanelet2, wrap
from process_dataset.shared.recording_split import SEED

ARMS = ("diffusion_planner", "flow_planner")
DECISION_FRAMES = 5
EMPTY = SimpleNamespace(centerlines=[], lane_widths=[])


@lru_cache(maxsize=16)
def map_samples(spec, graph):
    nodes, _, _ = read_lanelet2(spec.path, origin=spec.origin)
    outputs = []
    for identifier, lane in graph.lanes.items():
        left = np.stack([nodes[int(i)] for i in lane.left])
        right = np.stack([nodes[int(i)] for i in lane.right])
        centerline, left_line, right_line = map(shapely.LineString, (lane.center, left, right))
        segments = int(np.ceil(centerline.length / 20.)) if spec.revised_geometry and centerline.length > 25. else 1
        edges = np.linspace(0., 1., segments + 1)
        for segment in range(segments):
            fractions = np.linspace(edges[segment], edges[segment + 1], 20)
            vectors = [shapely.get_coordinates(shapely.line_interpolate_point(
                line, fractions, normalized=True)) for line in (centerline, left_line, right_line)]
            outputs.append((identifier, lane.speed_limit, *vectors, segment))
    return outputs


def map_features(scene, anchor, center_pose):
    encode, prune, *_ = native_api()
    static = map_samples(scene.graph.spec, scene.graph)
    ordered = sorted(static, key=lambda lane: np.square(lane[2] - anchor[:2]).sum(axis=1).min())[:70]
    count = len(ordered)
    polylines = [np.zeros((70, 20, 2), np.float64) for _ in range(3)]
    for i, geometry in enumerate(polylines):
        geometry[:count] = to_local(np.stack([lane[2 + i] for lane in ordered]), anchor)
    valid = np.zeros((70, 20), bool)
    valid[:count] = True
    signals = np.zeros((70, 20, 4), np.float32)
    signals[:count, :, 3] = 1.
    features = encode(*polylines, valid, signals)
    limits, has_limit = np.zeros((70, 1), np.float32), np.zeros((70, 1), bool)
    for index, lane in enumerate(ordered):
        if lane[1] is not None:
            limits[index, 0] = lane[1]
            has_limit[index, 0] = True
    identifiers = [line[0] for line in ordered]
    route = scene.paths[0]
    progress = route.to_frenet(center_pose)[0]
    remaining = route.lane_ids[route.lane_end >= progress - 10.]
    connected = prune(remaining.tolist(), set(identifiers))
    if scene.graph.spec.revised_geometry:
        connected_ids = set(connected)
        candidates = [i for i, row in enumerate(ordered) if row[0] in connected_ids]
        by_lane = {}
        if candidates:
            centers = np.stack([ordered[i][2][-2:] for i in candidates])
            delta = centers[:, 1] - centers[:, 0]
            poses = np.column_stack((centers[:, 1], np.arctan2(delta[:, 1], delta[:, 0])))
            for i, ahead in zip(candidates, route.to_frenet(poses)[:, 0] >= progress - 10., strict=True):
                if not ahead:
                    continue
                row = ordered[i]
                by_lane.setdefault(row[0], []).append((row[-1], i))
        indices = [i for identifier in dict.fromkeys(connected)
                   for _, i in sorted(by_lane.get(identifier, ()))]
        indices = indices[:25]
    else:
        lookup = {identifier: index for index, identifier in enumerate(identifiers)}
        indices = [lookup[identifier] for identifier in dict.fromkeys(connected)][:25]
    route_data = np.zeros((25, 20, 12), np.float32)
    route_speed, route_has = np.zeros((25, 1), np.float32), np.zeros((25, 1), bool)
    route_data[:len(indices)] = features[indices]
    route_speed[:len(indices)] = limits[indices]
    route_has[:len(indices)] = has_limit[indices]
    return {"lanes": features, "lanes_speed_limit": limits, "lanes_has_speed_limit": has_limit,
            "route_lanes": route_data, "route_lanes_speed_limit": route_speed, "route_lanes_has_speed_limit": route_has}


def seed_history(scene):
    duration = np.arange(-50, 0) * DT
    history, masks = [], []
    for i, path in enumerate(scene.paths):
        speed = scene.c0[i, 3]
        progress = scene.initial_s()[i] + speed * duration
        pose = path.from_frenet(progress, scene.c0[i, 1], scene.c0[i, 2] * np.exp(duration))
        history.append(np.column_stack((pose[:, :2], speed * tangent(pose[:, 2]), np.zeros((len(pose), 2)))))
        masks.append((scene.activity[i, 0] == 0) & scene.graph.on_road(pose, scene.size[i]))
    return np.stack(history, axis=1), np.stack(masks, axis=1)


def native_observation(world, history, *, map_encoder=map_features):
    f, scene = world.frame, world.scene
    prefix, before = history
    trace = world.trace[:f + 1]
    direction = tangent(trace[..., 2])
    speed = trace[..., 3, None] * direction
    # Preserve heading as the coordinate basis at an exact stop.
    near_zero = trace[..., 3] < .001
    speed[near_zero] = .001 * direction[near_zero]
    motion = np.concatenate((trace[..., :2], speed, trace[..., 4, None] * direction), axis=-1)
    frames = np.concatenate((prefix, motion))
    observed = np.concatenate((before, world.present[:f + 1]))
    clock = f + np.arange(1 - HISTORY_STEPS, 1) * SAMPLE_INTERVAL / DT + len(prefix)
    left = np.floor(clock + 1e-7).astype(int).clip(0, len(frames) - 1)
    right = np.ceil(clock - 1e-7).astype(int).clip(0, len(frames) - 1)
    weight = np.clip(clock - left, 0., 1.)
    valid = observed[left] & observed[right] & (clock[:, None] >= 0)
    short = frames[left] + weight[:, None, None] * (frames[right] - frames[left])
    short[~valid] = 0.
    heading = float(trace[-1, 0, 2])
    yaw_rate = float(wrap(heading - trace[-2, 0, 2]) / DT) if len(trace) > 1 else 0.
    context = SimpleNamespace(states=motion[-1], dimensions=scene.size, valid=world.present[f],
                              heading=heading, steering=trace[-1, 0, 5], yaw_rate=yaw_rate, geometry=EMPTY)
    features, slots, anchor = vector_features(context, short, valid)
    features.update(map_encoder(scene, anchor, trace[-1, 0, :3]))
    features["ego_dimensions"] = scene.size[0].copy()
    if near_zero[-1, 0]:
        features["ego_current_state"][4:6] = 0.
    return {"features": features, "slots": slots, "state": motion[-1, 0].copy(), "heading": heading,
            "offset": rear_offset(scene.size), "position": trace[-1, 0, :2].copy()}


def published_policy(arm, device, *, native_lqr=False):
    if arm == "flow_planner":
        evidence = verify_sources()
        return FlowPlannerCandidate(device), NativeTracker, evidence
    if arm != "diffusion_planner":
        raise ValueError(f"No planner named {arm}")
    path = official_path(arm)
    evidence = {name: file_hash(path.parent / name) for name in PUBLISHED[arm]["files"]}
    if any(evidence[name] != identity for name, (_, identity) in PUBLISHED[arm]["files"].items()):
        raise ValueError("Diffusion Planner assets differ from the official checkpoint")
    return DiffusionPlannerPolicy.load(path, device=device), NativeTracker if native_lqr else PlannerTracker, evidence


def rollout(entries, assets, policy, tracker_factory, *, seed=SEED, mode="development", capture=None, limits=None):
    worlds = [CurvedWorld(scene, reference, assets) for _, scene, reference, _ in entries]
    histories = [history if history is not None else seed_history(scene) for _, scene, _, history in entries]
    contexts = [PolicyRandomContext(policy.algorithm, seed, mode, meta.get("policy_random_id", meta["instance_id"]))
                for meta, *_ in entries]
    limits = [FRAMES - 1] * len(worlds) if limits is None else limits
    if len(limits) != len(worlds) or any(not 0 <= f < FRAMES for f in limits):
        raise ValueError("Invalid physical advance limits")
    active = [i for i, bound in enumerate(limits) if bound]
    trackers = {}
    while active:
        f = worlds[active[0]].frame
        if f % DECISION_FRAMES == 0:
            observed = [native_observation(worlds[i], histories[i]) for i in active]
            decisions = [(contexts[i], f // DECISION_FRAMES) for i in active]
            with torch.inference_mode():
                prediction = policy.native_sample(observed, decisions).cpu().numpy()
            plans = np.concatenate((prediction[..., :2], np.arctan2(prediction[..., 3:4], prediction[..., 2:3])), axis=-1)
            if not np.isfinite(plans).all():
                raise ValueError("Official planner returned nonfinite trajectory")
            for i, obs, plan in zip(active, observed, plans, strict=True):
                trackers[i] = tracker_factory(plan, obs, f)
                if capture:
                    capture(i, f, obs, plan, worlds[i])
        pending = []
        for i in active:
            world = worlds[i]
            if world.first_violation is None:
                passed = world.step(trackers[i].command(world), external=True)
                if passed and not world.complete and world.frame < limits[i]:
                    pending.append(i)
        active = pending
    return worlds
