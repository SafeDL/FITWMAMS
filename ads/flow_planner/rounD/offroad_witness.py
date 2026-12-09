"""Verify road-safe responses from an actually executed rounD decision prefix."""

from copy import copy
from functools import partial
from pathlib import Path

import numpy as np
import shapely

from ads.common.instances import file_hash
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.observed_witness import (
    GAP_PACE,
    GAP_YIELD,
    CausalResponseWorld,
    execute,
    labels_in_context,
    command,
    projected_acceleration,
    route_plan,
    safe,
    solve,
    strategies,
)
from ads.flow_planner.rounD.planner import DECISION_FRAMES
from ads.flow_planner.rounD.rollout import clean_before, save_rollout, write_labels
from process_dataset.rounD.config import N
from process_dataset.src.geometry import corners


def reached_decisions(scene, trace, present):
    """Step back to the start of the observed narrowing, or the last clear decision."""
    terminal = len(trace) - 1
    steps = np.arange(0, terminal - DECISION_FRAMES, DECISION_FRAMES)
    if len(steps) < 2:
        return []
    footprints = shapely.polygons(corners(trace[steps, 0, :3], scene.size[0]))
    margins = shapely.distance(footprints, scene.graph.drivable.boundary)
    starts = []
    for i in range(1, len(steps) - 2):
        if margins[i] > margins[i + 1] > margins[i + 2] and margins[i] - margins[i + 2] >= 0.10:
            starts.append(int(steps[i]))
            break
    # The first presence change can precede the onset of sustained narrowing.
    arrivals = np.flatnonzero(np.any(present[1:, 1:] != present[:-1, 1:], axis=1)) + 1
    for change in arrivals:
        decision = int((change - 1) // DECISION_FRAMES * DECISION_FRAMES)
        if decision in steps and decision > 0:
            starts.append(decision)
            break
    # Cover early and later reached states if the initial perturbation is already present.
    starts.extend([int(steps[1]), int(steps[len(steps) // 2])])
    return list(dict.fromkeys(starts))


def matching_prefix(world, trace, commands, present, start):
    return (
        np.array_equal(world.trace[: start + 1], trace[: start + 1])
        and np.array_equal(world.present[: start + 1], present[: start + 1])
        and np.array_equal(world.commands[:start], commands[:start])
    )


def bounded(world):
    commands = world.commands[: world.frame]
    control = world.assets.control
    return (
        np.isfinite(commands).all()
        and (commands[..., 0] >= -control.brake_limit).all()
        and (commands[..., 0] <= control.accel_limit).all()
        and (np.abs(commands[..., 1]) <= control.steering_limit).all()
    )


def checked_observer(world):
    """Perturb hidden routes and absent states; check observable features and response plans."""
    actual = observe(world)
    shadow = copy(world)
    shadow.scene = copy(world.scene)
    shadow.scene.paths = [world.scene.paths[0], *([None] * (world.count - 1))]
    shadow.scene.routes = (world.scene.routes[0],) + ((),) * (world.count - 1)
    shadow.trace = world.trace[: world.frame + 1].copy()
    shadow.trace[~world.present[: world.frame + 1]] = 1000.0
    comparison = observe(shadow)
    for key, value in actual["features"].items():
        if not np.array_equal(value, comparison["features"][key]):
            raise ValueError(f"Hidden state changed the witness feature {key}")
    real, perturbed = CausalResponseWorld(world), CausalResponseWorld(shadow)
    for response in (*strategies("offroad"), GAP_PACE, GAP_YIELD):

        def plan(view, observation):
            acceleration = (
                projected_acceleration(view, response)
                if response in (GAP_PACE, GAP_YIELD)
                else command(view, response)[0]
            )
            return route_plan(view, observation, acceleration)

        if not np.array_equal(plan(real, actual), plan(perturbed, comparison)):
            raise ValueError(f"Hidden state changed the {response.name} plan")
    return actual


def verify_response(
    case,
    trajectory,
    destination,
    *,
    budget,
    compare_responses,
    permitted_starts=None,
    generated_history=False,
):
    """Include every trial and replay in the calling pool's physical-step budget."""
    item, scene, reference = load_entry(case)
    path = Path(trajectory)
    with np.load(path, allow_pickle=False) as evidence:
        trace, commands, present = (evidence[key] for key in ("trace", "commands", "present"))
        terminal = int(evidence["first_violation"])
    tight = terminal == -1 and len(trace) == N and permitted_starts is not None
    if not tight and (terminal != len(trace) - 1 or scene.graph.on_road(trace[-1, 0, :3], scene.size[0])):
        raise ValueError(f"Expected a physical ego departure for {case['instance_id']}")
    assets = world_setup()[0]
    factory = partial(make_world, history=None if generated_history else item["history"])
    record = dict(
        instance_id=case["instance_id"],
        root_id=case["root_id"],
        source=case["source"],
        trace_sha256=file_hash(path),
        terminal_frame=terminal,
        trials=[],
        witness_steps=0,
        verified=False,
    )
    starts = reached_decisions(scene, trace, present) if permitted_starts is None else permitted_starts
    checked_frames = set()

    def observer(world):
        if compare_responses and world.frame not in checked_frames:
            result = checked_observer(world)
            checked_frames.add(world.frame)
            return result
        return observe(world)

    for start in starts:
        cap = min(12 * 2 * (N - 1), budget - record["witness_steps"])
        if cap < 2 * (N - 1):
            break
        world, labels, spent, trials, winner, _ = solve(
            scene,
            reference,
            assets,
            [start],
            "offroad",
            factory=factory,
            observer=observer,
            trace=trace,
            commands=commands,
            present=present,
            per_start=cap,
            projected=True,
        )
        record["trials"].extend(trials)
        record["witness_steps"] += spent
        if world is None:
            continue
        if not matching_prefix(world, trace, commands, present, start):
            raise ValueError("Verified response changed a prefix actuator or observation")
        if len(labels) < 2 or labels[0][0] != start or labels[1][0] != start + DECISION_FRAMES:
            continue
        choices = [(world.summary()["progress_m"], winner, world, labels)]
        if compare_responses:

            def visible_factory(*args):
                return CausalResponseWorld(factory(*args))

            def visible_observer(current):
                return observer(current.actual)

            visited = {row["response"] for row in trials}
            for alternative in (*strategies("offroad"), GAP_PACE, GAP_YIELD):
                if alternative.name in visited:
                    continue
                if budget - record["witness_steps"] < 2 * (N - 1):
                    break
                trial, _ = execute(
                    scene,
                    reference,
                    assets,
                    alternative,
                    commands[:start, 0],
                    visible_factory,
                    visible_observer,
                )
                row = dict(
                    start=start, response=alternative.name, trial_steps=trial.frame, verification_steps=0
                )
                record["trials"].append(row)
                record["witness_steps"] += trial.frame
                if not safe(trial):
                    continue
                check, captures = execute(
                    scene,
                    reference,
                    assets,
                    alternative,
                    commands[:start, 0],
                    visible_factory,
                    visible_observer,
                    capture=True,
                )
                row["verification_steps"] = check.frame
                record["witness_steps"] += check.frame
                if not (
                    matching_prefix(check, trace, commands, present, start)
                    and np.array_equal(trial.valid_trace(), check.valid_trace())
                    and np.array_equal(trial.present, check.present)
                    and np.array_equal(trial.commands, check.commands)
                    and safe(check)
                ):
                    raise ValueError("Alternative response was not repeatable")
                verified_labels = [
                    (f, obs, *labels_in_context(check.valid_trace(), f, obs)) for f, obs in captures
                ]
                choices.append((check.summary()["progress_m"], alternative, check.actual, verified_labels))
        feasible = [choice for choice in choices if bounded(choice[2]) and clean_before(choice[2])]
        if not feasible:
            continue
        moving = [c for c in feasible if not np.all(c[2].valid_trace()[-25:, 0, 3] < 0.1)]
        progress, response, selected, labels = max(moving or feasible, key=lambda c: c[0])
        record["safe_options"] = [
            {"response": c[1].name, "family": c[1].family, "progress_m": float(c[0])} for c in feasible
        ]
        if compare_responses:
            record["hidden_input_checks"] = len(checked_frames)
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        witness = destination / (case["instance_id"] + ".npz")
        label_file = witness.with_suffix(".labels.npz")
        save_rollout(witness, selected)
        if compare_responses:
            write_labels(label_file, labels, case)
            record.update(labels=str(label_file), labels_sha256=file_hash(label_file))
        record.update(
            verified=True,
            start=start,
            response=response.name,
            family=response.family,
            progress_m=float(progress),
            witness=str(witness),
            witness_sha256=file_hash(witness),
            decisions=[int(r[0]) for r in labels],
            prefix_exact=True,
            full_horizon=selected.frame,
        )
        break
    if record["witness_steps"] > budget:
        raise ValueError("Witness search exceeded its allocated physical steps")
    return record
