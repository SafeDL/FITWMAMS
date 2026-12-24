"""Shared recorded-window evaluation and native CaRL actuation."""

import json

import numpy as np
import shapely

from ads.common.cross_domain_gate_a import assess_world, pack_recorded_reference
from ads.common.lanelet_native import (
    CONTROL_US,
    PHYSICS_US,
    WorldInput,
    due,
    logged_past,
)
from ads.common.new_ads_cases import TASKS, observed_constraint
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    FRAMES,
    Control,
    CurvedWorld,
    tangent,
)
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, relocated_source_digest

ACCEL_TAU = .2
STEER_TAU = .05


def evidence(row, world, choices, digest):
    result, frames = assess(row, world, choices, revised=True)
    for i, decision in enumerate(choices):
        first = decision["frame"]
        last = choices[i + 1]["frame"] if i + 1 < len(choices) else world.frame
        decision["executed_accelerations_mps2"] = world.commands[first:last, 0, 0].tolist()
        decision["executed_steering_rad"] = world.commands[first:last, 0, 1].tolist()
    trace = world.trace[:world.frame + 1, 0, :3]
    route = world.scene.paths[0]
    frenet = route.to_frenet(trace)
    nominal = route.from_frenet(frenet[:, 0])
    center_ok = world.scene.graph.on_road(nominal, world.size[0])
    for frame, values, pose, ok in zip(frames, frenet, nominal, center_ok, strict=True):
        frame.update(lateral_to_route_m=float(values[1]), heading_error_rad=float(values[2]),
                     route_x_m=float(pose[0]), route_y_m=float(pose[1]), route_heading_rad=float(pose[2]),
                     route_centered_footprint_on_drivable=bool(ok))
    return json.loads(json.dumps({"deployment_sha256": digest, "outcome": result, "decisions": choices, "frames": frames},
                                 allow_nan=False, default=lambda value: value.item()))


def world_assets(observations):
    observations.require_log_replay_gate()
    world = observations.run / "world_assets"
    spec = json.loads((world / "frozen.json").read_text())
    response = world / "causal_response_frozen.json"
    if spec["status"] != "pass" or spec["causal_response_sha256"] != sha256(response):
        raise ValueError("Invalid frozen world")
    runtime = PROJECT_ROOT / "hierarchical_world_model/exid_ind"
    if any(sha256(runtime / name) != relocated_source_digest(runtime / name, spec["source_sha256"][name],
                                                           dataset=observations.dataset)
           for name in ("curved_world.py", "curved_support.py")):
        raise ValueError("World execution differs from freeze")
    response = json.loads(response.read_text())
    return load_train_assets(observations.run, response["thresholds"], Control(**response["control"]))


def start_case(observations, row, assets):
    record = row["recording_id"]
    slot = row["slot_index"]
    scene, states, coordinates = observations.scene(record, slot)
    reference = pack_recorded_reference(scene, states, coordinates)
    with np.load(observations.run / "slots/recordings" / f"{record:02d}.npz") as payload:
        actors = payload["actors"][slot, :len(scene.route_keys)]
    past = logged_past(observations.dataset, record, row["frame"], actors)
    return WorldInput(CurvedWorld(scene, reference, assets), past)


def physical_command(world, target):
    state = world.trace[world.frame, 0]
    acceleration = state[4] + DT / (DT + ACCEL_TAU) * (target.acceleration - state[4])
    rate = DT / (DT + STEER_TAU) * target.rate
    steering = state[5] + DT * rate
    return acceleration, steering


def advance(adapter, inputs):
    world = inputs.world
    choices = []
    while not world.complete and world.first_violation is None:
        frame = world.frame
        if due(frame):
            observed = inputs.build(history=adapter.history)
            target = adapter.decide(observed)
            decision = observed.iteration.index
            choices.append({"frame": frame, "decision": decision,
                            "decision_delay_s": (frame * PHYSICS_US - decision * CONTROL_US) / 1e6,
                            "requested_acceleration": target.acceleration, "requested_steering_rate": target.rate,
                            "actor": target.actor, "official_fallback": target.error,
                            "fallback_site": getattr(target, "failure_site", ""),
                            "rear_visible": any(
                                np.dot(world.trace[frame, slot, :2] - world.trace[frame, 0, :2],
                                       tangent(world.trace[frame, 0, 2])) < 0.
                                for slot in getattr(target, "visible_slots", [])
                            )})
        world.step(physical_command(world, target), external=True)
    return choices


def ramp_corridor(task, scene, pose, legal_exit):
    graph, route = scene.graph, scene.paths[0]
    lanes = [graph.lanes[int(key)] for key in route.lane_ids]
    target_role = "through" if task == "merge" else "offramp"
    if task == "merge":
        start = next(i for i, lane in enumerate(lanes) if lane.role in {"onramp", "interchange"})
        corridor = [lane for lane in lanes[start:] if lane.role in {"onramp", "interchange", "through"}]
        target = [lane for lane in corridor if lane.role == target_role]
    else:
        ramp = next(i for i, lane in enumerate(lanes) if lane.role in {"interchange", "offramp"})
        target = [lane for lane in lanes[ramp:] if lane.role == target_role]
        corridor = [*lanes[:ramp], *(lane for lane in lanes[ramp:] if lane.role in {"interchange", "offramp"})]
        corridor = [lane for lane in corridor if lane.role in {"through", "interchange", "offramp"}]
    if not target:
        raise ValueError(f"Sealed {task} route has no {target_role} target")
    xy = shapely.points(pose[:, :2])
    within = np.zeros(len(pose), dtype=bool)
    target_distance = []
    reached = False
    target_ids = {lane.identifier for lane in target}
    for lane in corridor:
        aligned = np.abs(lane.path.to_frenet(pose)[:, 2]) <= np.pi / 3
        on_lane = shapely.covers(lane.polygon, xy) & aligned
        within |= on_lane
        if lane.identifier in target_ids:
            distance = shapely.LineString(lane.center).distance(xy[-1])
            target_distance.append(float(distance))
            reached |= bool(on_lane[-1] and distance <= 2.)
    cleared_target = legal_exit and lanes[-1].identifier in target_ids
    within[-1] |= cleared_target
    return within, bool(reached or cleared_target), min(target_distance), sorted(target_ids)


def assess(row, world, choices, *, revised=False):
    verdict = assess_world(row, world)
    trace = world.trace[:world.frame + 1]
    current = trace[:, 0]
    path = world.scene.paths[0]
    frenet = path.to_frenet(current[:, :3])
    path_speed = current[:, 3] * np.cos(frenet[:, 2])
    follow = (abs(frenet[:, 1]) <= 2.) & ((abs(frenet[:, 2]) <= np.pi / 3) | (current[:, 3] < .4))
    follow[-1] |= world.exit_frames[0] >= 0
    observed = np.zeros(len(trace), bool)
    if len(world.size) > 1:
        observed = observed_constraint(trace[..., :3].transpose(1, 0, 2), trace[..., 3].T,
                                       world.present[:len(trace)].T, world.size, crossing=world.assets.dataset == "inD")
    stopped = current[:, 3] < .4
    unconstrained = stopped & ~observed
    terminal_stop = len(current) >= 20 and int(unconstrained[-20:].sum()) >= 20
    waiting = np.flatnonzero(stopped & observed)
    resumed = bool(len(waiting) and (current[waiting[-1] + 1:, 3] > 1.).any())
    fallbacks = [item for item in choices if item["official_fallback"]]
    success = (world.complete and verdict["world_valid_prefix"] and not verdict["violation"]
               and follow.mean() >= .95 and follow[-1] and not terminal_stop and not fallbacks)
    result = {**verdict, "safe_route_success": bool(success), "legal_exit": bool(world.exit_frames[0] >= 0),
              "reached_window_end": world.frame == FRAMES - 1,
              "ended_before_window_without_legal_exit": bool(world.frame < FRAMES - 1 and world.exit_frames[0] < 0),
              "route_follow_fraction": float(follow.mean()), "terminal_route_lateral_m": float(frenet[-1, 1]),
              "route_terminal_speed_mps": float(path_speed[-1]),
              "stopped_constrained_frames": len(waiting), "resumed_after_visible_wait": resumed,
              "stopped_unconstrained_frames": int(unconstrained.sum()),
              "causal_constraint_frames": int(observed.sum()), "terminal_unconstrained_stop": bool(terminal_stop),
              "official_fallbacks": len(fallbacks), "candidate_missing_fallbacks": sum(
                  "empty sequence" in entry["official_fallback"] or "zero-size" in entry["official_fallback"]
                  for entry in fallbacks),
              "rear_visible_decisions": sum(item["rear_visible"] for item in choices)}
    if revised:
        result["old_strict_route_fraction"] = float(follow.mean())
        result["old_strict_route_terminal"] = bool(follow[-1])
        result["old_strict_safe_route_success"] = bool(success)
        if world.assets.dataset == "exiD" and row["task"] in {"merge", "exit"}:
            within, reached, distance, targets = ramp_corridor(row["task"], world.scene, current[:, :3],
                                                               result["legal_exit"])
            result.update(ramp_corridor_fraction=float(within.mean()), terminal_target_lane=reached,
                          terminal_target_center_distance_m=distance, target_lane_ids=targets,
                          route_follow_fraction=float(within.mean()),
                          safe_route_success=bool(world.complete and verdict["world_valid_prefix"]
                                                  and not verdict["violation"] and within.mean() >= .95
                                                  and reached and not fallbacks))
        result["candidate_missing_fallbacks"] = sum(item["fallback_site"].startswith("spline_planner.py:151:")
                                                    for item in fallbacks)
    for decision in choices:
        f, end = decision["frame"], min(world.frame, decision["frame"] + 3)
        if f < end:
            end = min(end, next((k for k in range(f + 1, end) if due(k)), end))
        decision["front_constrained"] = bool(observed[f])
        decision["executed_accelerations_mps2"] = world.commands[f:end, 0, 0].tolist()
        decision["executed_steering_rad"] = world.commands[f:end, 0, 1].tolist()
    frames = []
    for i, state in enumerate(current):
        frames.append({"frame": i, "time_s": i * DT, "x_m": state[0], "y_m": state[1],
                       "heading_rad": state[2], "speed_mps": state[3], "acceleration_mps2": state[4],
                       "steering_rad": state[5], "progress_m": frenet[i, 0] - frenet[0, 0],
                       "front_constrained": bool(observed[i]), "first_contact": i == int(world.first_contact_frame[0]),
                       "first_offroad": i == int(world.first_offroad_frame[0]), "first_legal_exit": i == int(world.exit_frames[0])})
    return result, frames


def score(cohort, outcomes, *, revised=False):
    dataset = cohort["dataset"]
    summary = {}
    for task in TASKS[dataset]:
        rows = [r for r in outcomes if r["task"] == task]
        success = sum(r["safe_route_success"] for r in rows)
        limits = cohort["train_reference"][task]["p10_p90"]
        measure = "progress_m" if dataset == "inD" else "mean_speed_mps"
        measurable = [r[measure] for r in rows if not r["recorded_constrained"] and
                      not r["ended_before_window_without_legal_exit"] and r["world_valid_prefix"]
                      and not r["official_fallbacks"] and
                      (not revised or dataset != "inD" or not r["causal_constraint_frames"])]
        metric = float(np.median(measurable)) if measurable else None
        required = dataset == "inD" or task == "free_mainline"
        enough = bool(rows) and (not required or (len(limits) == 2 and metric is not None))
        pass_rate = (len(rows) == 32 and success >= 16) if revised else bool(rows) and success * 2 >= len(rows)
        range_pass = not required or (len(limits) == 2 and metric is not None and limits[0] <= metric <= limits[1])
        summary[task] = {"val_windows": len(rows), "safe_route_success": success,
                         "safe_route_success_rate": success / len(rows) if rows else None,
                         "collision_windows": sum(r["collision"] for r in rows),
                         "offroad_windows": sum(r["offroad"] for r in rows),
                         "background_invalid_windows": sum(not r["world_valid_prefix"] for r in rows),
                         "early_terminated": sum(r["ended_before_window_without_legal_exit"] for r in rows),
                         "legal_exits": sum(r["legal_exit"] for r in rows),
                         "windows_with_fallback": sum(bool(r["official_fallbacks"]) for r in rows),
                         "official_fallbacks": sum(r["official_fallbacks"] for r in rows),
                         "candidate_missing_fallbacks": sum(r["candidate_missing_fallbacks"] for r in rows),
                         "terminal_unconstrained_stops": sum(r["terminal_unconstrained_stop"] for r in rows),
                         "visible_wait_windows": sum(r["stopped_constrained_frames"] >= 5 for r in rows),
                         "resumed_after_visible_wait": sum(r["stopped_constrained_frames"] >= 5 and
                                                           r["resumed_after_visible_wait"] for r in rows),
                         "unconstrained_metric": {"name": measure, "required": required, "observed_windows": len(measurable),
                                                  "median": metric, "train_p10_p90": limits, "passed": range_pass},
                         "pass_rate": pass_rate, "evidence_sufficient": enough, "passed": enough and pass_rate and range_pass}
        if revised:
            task_score = summary[task]
            task_score["old_strict_safe_route_success"] = sum(r["old_strict_safe_route_success"] for r in rows)
            task_score["passed"] &= not bool(task_score["official_fallbacks"])
    return summary
