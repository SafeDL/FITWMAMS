"""Causal dual-direction witnesses and native closed-loop re-execution."""

from dataclasses import dataclass

import numpy as np

from ads.common.lanelet_planner import DECISION_FRAMES, native_observation, seed_history
from ads.common.nuplan.features import rear_offset
from ads.common.observations import to_local
from hierarchical_world_model.exid_ind.curved_world import (
    FORECAST,
    CurvedWorld,
    tangent,
)
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import wrap
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

PLAN_TIMES = np.arange(1, 81) * .10


@dataclass(frozen=True)
class Response:
    kind: str
    preferred: float
    offset: float = 0.


RESPONSE_FAMILIES = {
    "yield": (Response("yield", -3.), Response("yield", -5.), Response("yield", -1.4),
              Response("yield", -2.5, -.6), Response("yield", -2.5, .6)),
    "clear": (Response("clear", 1.6), Response("clear", 0.), Response("clear", 3.),
              Response("clear", 1.5, -.6), Response("clear", 1.5, .6)),
}


def visible_successors(graph, pose, speed, accel, *, branch_limit=4):
    """Enumerate causal branches from current position, heading and signed speed."""
    _, near = graph.point_index.query(pose[:2], k=16)
    angle = abs(wrap(graph.point_heading[near] - pose[2]))
    local = graph.point_index.data[near] - pose[:2]
    owner = graph.point_owner[near]
    order = np.argsort(np.sum(local**2, axis=1) + 14. * angle**2, kind="stable")
    lanes = list(dict.fromkeys(int(graph.ids[owner[i]]) for i in order if angle[i] < .85))[:2]
    horizon = np.minimum(FORECAST, speed / -accel) if accel < -1e-5 else FORECAST
    advance = speed * horizon + .5 * accel * horizon**2
    branches = []
    for lane in lanes:
        prefixes = [(lane,)]
        while prefixes and len(branches) < branch_limit:
            key = prefixes.pop(0)
            route = graph.route(key)
            s, d, heading = route.to_frenet(pose)
            successors = [i for i in graph.graph.successors(key[-1]) if i not in key]
            if s + advance[-1] + 1. < route.s[-1] or len(key) == 4 or not successors:
                value = route.from_frenet(s + advance, d * np.exp(-advance / 11.), heading * np.exp(-advance / 10.))
                value[0] = pose
                branches.append(value)
            else:
                prefixes.extend(tuple((*key, i)) for i in successors)
    if not branches:
        line = pose[:2] + advance[:, None] * tangent(pose[2])
        branches.append(np.column_stack((line, np.full(len(line), pose[2]))))
    return np.stack(branches)


def progression(path, state, times, accel, offset, max_speed):
    s, d, heading = path.to_frenet(state[:3])
    time = np.minimum(times, 1.40)
    v = np.clip(state[3] + np.atleast_1d(accel)[:, None] * time, 0., max_speed)
    dt = np.diff(np.r_[0., times])
    steps = np.column_stack((np.full(len(v), state[3]), v))
    distance = np.cumsum((steps[:, 1:] + steps[:, :-1]) * dt / 2, axis=1)
    return path.from_frenet(s + distance, offset + (d - offset) * np.exp(-distance / 17.),
                            heading * np.exp(-distance / 13.))


def command_plan(world, observation, response):
    graph = world.scene.graph
    f = world.frame
    actual = world.trace[f]
    ego, path = actual[0], world.scene.paths[0]
    c = world.control
    path_cap = np.sqrt(2.65 / max(.0003, abs(float(path.curvature(path.to_frenet(ego[:3])[0] + max(2., ego[3] * .6))))))
    max_speed = min(world.speed_limit, max(ego[3], path_cap))
    candidates = np.unique(np.clip([response.preferred, response.preferred - 1.2, response.preferred + 1.2, -1., 0.],
                                   -c.brake_limit, c.accel_limit))
    preview = progression(path, ego, FORECAST[1:], candidates, response.offset, max_speed)
    road = graph.on_road(preview, world.size[0]).all(axis=1)
    score = .35 * abs(candidates - response.preferred) + 25 * (~road)
    current = np.flatnonzero(world.present[f, 1:]) + 1
    for i in current:
        actor = actual[i]
        if np.linalg.norm(actor[:2] - ego[:2]) > world.assets.interaction_distance:
            continue
        branches = visible_successors(graph, actor[:3], actor[3], np.clip(actor[4], -5., 3.))
        margins = oriented_box_gap(preview[:, None], world.size[0], branches[None, :, 1:], world.size[i])
        worst = margins.min(axis=1)
        score += 3. * np.maximum(0., .8 - worst).sum(axis=-1) + 8. * (worst <= 0.).sum(axis=-1)
    acceleration = candidates[np.argmin(score)]
    pose = progression(path, ego, PLAN_TIMES, acceleration, response.offset, max_speed)[0]
    positions = pose[:, :2] - observation["offset"] * tangent(pose[:, 2])
    anchor = np.r_[observation["position"] - observation["offset"] * tangent(observation["heading"]), tangent(observation["heading"])]
    return np.column_stack((to_local(positions, anchor), wrap(pose[:, 2] - observation["heading"])))


def safe_background(world):
    return not world.offroad[1:].any() and not any(i > 0 for i, _ in world.collision_pairs)


def execute(entry, assets, tracker_class, prefix, response, *, capture=False):
    _, scene, reference, history = entry
    history = history if history is not None else seed_history(scene)
    world = CurvedWorld(scene, reference, assets)
    tracker, labels = None, []
    while not world.complete and world.first_violation is None and safe_background(world):
        f = world.frame
        if f < len(prefix):
            action = prefix[f]
        else:
            if tracker is None or f % DECISION_FRAMES == 0:
                observed = native_observation(world, history)
                plan = command_plan(world, observed, response)
                tracker = tracker_class(plan, observed, f)
                if capture:
                    labels.append((f, observed, plan))
            action = tracker.command(world)
        world.step(action, external=True)
    return world, labels


def verified_world(world):
    return world.complete and world.first_violation is None and safe_background(world)


def validate_duplicate(preceding, start, first, replay):
    if (not np.array_equal(preceding.trace[:start + 1], replay.trace[:start + 1])
            or not np.array_equal(preceding.present[:start + 1], replay.present[:start + 1])
            or not np.array_equal(first.trace, replay.trace)
            or not np.array_equal(first.present, replay.present)
            or not np.array_equal(first.commands, replay.commands)):
        raise ValueError("The native witness did not re-execute exactly on the reached prefix")


def execution_labels(world, captured):
    """Anchor labels to the reproduced trajectory in each causal input frame."""
    clocks = np.arange(world.frame + 1) * .04
    trace = world.trace[:world.frame + 1, 0]
    rear = trace[:, :2] - rear_offset(world.size) * tangent(trace[:, 2])
    angles = np.unwrap(trace[:, 2])
    labels = []
    for frame, observed, plan in captured:
        seconds = clocks[frame] + PLAN_TIMES
        valid = seconds <= clocks[-1] + 1e-8
        target_xy = np.column_stack([np.interp(seconds, clocks, rear[:, i]) for i in (0, 1)])
        ahead = np.interp(seconds, clocks, angles)
        offset = observed["offset"]
        heading = observed["heading"]
        anchor = np.r_[observed["position"] - offset * tangent(heading), tangent(heading)]
        target = np.column_stack((to_local(target_xy, anchor), wrap(ahead - heading)))
        horizon = int(min(world.frame - frame, 15))
        if horizon:
            labels.append({"frame": frame, "observation": observed, "native_plan": plan if plan is not None else target,
                           "target": target,
                           "valid": valid, "commands": world.commands[frame:frame + horizon, 0].copy(),
                           "states": world.trace[frame:frame + horizon + 1, 0].copy()})
    return labels


def solve(entry, assets, tracker_class, failed, budget, *, first_family, start_frames=None):
    """Charge every rerun to the same physical budget as the enclosing search."""
    if failed.first_violation is None or not safe_background(failed):
        return {"qualified": False, "reason": "failure_without_clean_background", "physical_steps": 0}
    terminal = failed.first_violation
    if not start_frames:
        starts = [max(0, (terminal - gap) // DECISION_FRAMES * DECISION_FRAMES) for gap in (12, 25, 45, 70)]
        start_frames = sorted(set(starts), reverse=True)
    families = (first_family, "clear" if first_family == "yield" else "yield")
    spent, attempts = 0, []
    for start in start_frames:
        prefix = failed.commands[:start, 0]
        variants = [response for options in zip(*(RESPONSE_FAMILIES[family] for family in families)) for response in options]
        for response in variants:
            max_cost = 2 * (FRAMES - 1)
            if budget - spent < max_cost:
                return {"qualified": False, "reason": "budget_exhausted", "physical_steps": spent, "attempts": attempts}
            trial, _ = execute(entry, assets, tracker_class, prefix, response)
            spent += trial.frame
            attempt = {"start": start, "family": response.kind, "acceleration": response.preferred,
                       "offset": response.offset, "execution_steps": trial.frame, "replay_steps": 0}
            attempts.append(attempt)
            if not verified_world(trial):
                continue
            check, labels = execute(entry, assets, tracker_class, prefix, response, capture=True)
            spent += check.frame
            attempt["replay_steps"] = check.frame
            if verified_world(check):
                validate_duplicate(failed, start, trial, check)
                return {"qualified": True, "physical_steps": spent, "start": start, "family": response.kind,
                        "attempts": attempts, "world": check, "labels": execution_labels(check, labels)}
    return {"qualified": False, "reason": "no_safe_native_replay", "physical_steps": spent, "attempts": attempts}
