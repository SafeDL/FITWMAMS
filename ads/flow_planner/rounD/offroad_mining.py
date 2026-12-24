"""rounD off-road replay, causal witness verification, development diagnosis, and interaction mining."""

import argparse
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import pandas as pd
import shapely
import torch
from threadpoolctl import threadpool_limits

from ads.common.instances import file_hash, json_hash
from ads.common.randomness import PolicyRandomContext, named_stream
from ads.common.reporting import write_json
from ads.failure_search.terminal_operator_allocation import OperatorAllocation
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.conditional_repair import (
    KEEP,
    OFFICIAL,
    REPAIRED,
    load_policy,
)
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, ROOT
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_evaluate import (
    BATCH,
    GROUPS,
    MODE,
    PROTOCOL,
    execution,
    run_batch,
)
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS
from ads.flow_planner.rounD.observed_witness import (
    GAP_PACE,
    GAP_YIELD,
    CausalResponseWorld,
    command,
    labels_in_context,
    projected_acceleration,
    route_plan,
    safe,
    solve,
    strategies,
)
from ads.flow_planner.rounD.observed_witness import (
    execute as witness_execute,
)
from ads.flow_planner.rounD.offroad_audit import (
    BLOCK,
    COHORTS,
    EXPERIMENT,
    MECHANISM_SIZE,
    STORE,
    new_registry,
    reserve,
)
from ads.flow_planner.rounD.offroad_diagnosis import diagnose_arm
from ads.flow_planner.rounD.planner import DECISION_FRAMES, rollout_policy
from ads.flow_planner.rounD.rollout import (
    clean_before,
    rollout_arrays,
    save_rollout,
    write_labels,
)
from ads.flow_planner.rounD.root_pool import scene_file
from ads.flow_planner.rounD.search_roots import previews
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED, N
from process_dataset.shared.geometry import corners
from tools.artifact_paths import read_artifact_json

# --- offroad_replay.py: Capture 10 Hz plans and verify frozen paired rollouts in their native batch context. ---

OUTPUT = INDEPENDENT.parent / "offroad_repair"
STORAGE = INDEPENDENT.parent / "offroad_repair/execution/historical_plans"


class RecordingTracker(NativeTracker):
    """Record the native tracker inputs on their first physical step."""

    def command(self, world):
        if world.frame == self.frame:
            if not hasattr(world, "offroad_plans"):
                world.offroad_plans = []
            obs = self.observation
            world.offroad_plans.append((self.frame, self.poses.copy(), obs["state"].copy(),
                                        obs["heading"], obs["offset"]))
        return super().command(world)


def plan_arrays(world):
    keys = ("decision_frames", "local_poses", "observation_state", "observation_heading", "offset")
    return dict(zip(keys, map(np.asarray, zip(*world.offroad_plans)), strict=True))


def verify_rollout(world, case, outcome):
    path = ROOT / outcome["trace"]
    if file_hash(path) != outcome["trace_sha256"] or case["sha256"] != outcome["scene_sha256"]:
        raise ValueError(f"Archived trajectory or scene changed for {path}")
    current = {
        "trace": world.valid_trace(), "commands": world.commands[:world.frame],
        "present": world.present[:world.frame + 1],
        "takeovers": np.array([[r["frame"], r["slot"], r["support"]] for r in world.takeovers]),
        "occupancy_release": world.occupancy_release,
        "first_violation": -1 if world.first_violation is None else world.first_violation,
    }
    with np.load(path) as archive:
        for key, value in current.items():
            if not np.array_equal(value, archive[key]):
                raise ValueError(f"{path}: replay differs from the sealed {key}")
    summary = world.summary()
    for key in ("terminal_frame", "offroad", "collision", "background_collision",
                "background_offroad", "takeovers", "finite", "conflict_frame", "deviated_frame"):
        if summary[key] != outcome[key]:
            raise ValueError(f"{path}: {key} differs")
    if clean_before(world) != outcome["world_valid_prefix"]:
        raise ValueError(f"{path}: background validity differs")


@lru_cache(maxsize=2)
def policy_for(arm):
    return load_policy(arm, "cuda")


def recorded_batch(entries, selected, arm, policy):
    """Keep archived batch peers at their observed execution prefix, and step focal worlds with native LQR."""
    worlds = [make_world(scene, ref, world_setup()[0]) for _, scene, ref in entries]
    peers = []
    first_command = {}
    max_frame = max(row["terminal_frame"] for row in selected.values())
    for (item, _, _), world in zip(entries, worlds, strict=True):
        identity = item["instance_id"]
        path = INDEPENDENT / "traces" / arm / "recorded" / f"{identity}.npz"
        with np.load(path) as sealed:
            final = len(sealed["trace"]) - 1
            if identity not in selected:
                world.trace[:final + 1] = sealed["trace"]
                world.present[:final + 1] = sealed["present"]
            peers.append(final)
            first_command[identity] = sealed["commands"][0, 0].copy()
    active = range(len(worlds))
    measured_at_zero = {}
    for frame in range(0, max_frame, DECISION_FRAMES):
        active = [i for i in active if peers[i] > frame]
        context = [(PolicyRandomContext("flow_planner", SEED, MODE, entries[i][0]["instance_id"]),
                    frame // DECISION_FRAMES) for i in active]
        for i in active:
            if entries[i][0]["instance_id"] not in selected:
                worlds[i].frame = frame

        def sample(observations):
            with torch.inference_mode():
                raw = policy.native_sample(observations, context).cpu().numpy()
            return np.concatenate((raw[..., :2], np.arctan2(raw[..., 3:4], raw[..., 2:3])), axis=-1)

        if frame == 0:
            control = [make_world(scene, reference, world_setup()[0], history=row["history"])
                       for row, scene, reference in entries]
            measured = [observe(control[i]) for i in active]
            for i, trajectory, obs in zip(active, sample(measured), measured, strict=True):
                identity = entries[i][0]["instance_id"]
                if identity in selected:
                    tracker = NativeTracker(trajectory, obs, 0)
                    # Compare actual limited commands, as stored in the sealed traces.
                    control[i].step(tracker.command(control[i]), external=True)
                    measured_at_zero[identity] = control[i].commands[0, 0] - first_command[identity]
        observations = [observe(worlds[i]) for i in active]
        for i, trajectory, obs in zip(active, sample(observations), observations, strict=True):
            if entries[i][0]["instance_id"] in selected:
                world = worlds[i]
                tracker = RecordingTracker(trajectory, obs, frame)
                for _ in range(min(DECISION_FRAMES, peers[i] - frame)):
                    world.step(tracker.command(world), external=True)
    return worlds, measured_at_zero


def replay_batch(task):
    arm, group, start, cases, selected = task
    entries = [load_entry(case) for case in cases]
    histories = {id(scene): item["history"] for item, scene, _ in entries}
    for item, _, _ in entries:
        item.update(policy_mode=MODE, policy_seed=SEED, policy_random_id=item["instance_id"])

    def make(scene, reference, model):
        return make_world(scene, reference, model, history=histories[id(scene)])

    horizon = max(outcome["terminal_frame"] for outcome in selected.values())
    measured_at_zero = {}
    if group == "recorded":
        with threadpool_limits(32, user_api="blas"):
            worlds, measured_at_zero = recorded_batch(entries, selected, arm, policy_for(arm))
    else:
        with threadpool_limits(1, user_api="blas"):
            worlds, _ = rollout_policy(entries, world_setup()[0], policy_for(arm), limits=[horizon] * len(entries),
                                       world_factory=make, observer=observe, tracker_factory=RecordingTracker)
    rows = []
    for i, (world, case) in enumerate(zip(worlds, cases, strict=True)):
        identity = case["instance_id"]
        if identity not in selected:
            continue
        outcome = selected[identity]
        verify_rollout(world, case, outcome)
        path = STORAGE / arm / group / f"{identity}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **plan_arrays(world))
        temporary.replace(path)
        rows.append(dict(instance_id=identity, cohort=group, arm=arm, batch_start=start, batch_slot=i,
                         terminal_frame=world.frame, decisions=len(world.offroad_plans),
                         archived_trace_sha256=outcome["trace_sha256"], scene_sha256=case["sha256"],
                         plans=str(path), plans_sha256=file_hash(path), exact_state_command_mask_endpoint=True))
        if group == "recorded":
            rows[-1].update(measured_history_first_acceleration_delta=measured_at_zero[identity][0],
                            measured_history_first_steering_delta=measured_at_zero[identity][1])
    return rows


def jobs():
    cases = execution()
    result = read_artifact_json(INDEPENDENT / "independent_result.json")
    transitions = INDEPENDENT / "paired_transitions.csv"
    if file_hash(transitions) != result["evidence_sha256"][transitions.name]:
        raise ValueError("Paired transition table differs from release")
    table = pd.read_csv(transitions)
    target = table.query("reference == @OFFICIAL & candidate == @REPAIRED & before == 'safe' & after == 'offroad'")
    if target.groupby("cohort").size().to_dict() != {"tail": 49, "natural": 38, "recorded": 22}:
        raise ValueError("Historical diagnostic cohort differs from registration")
    for group in GROUPS:
        identities = set(target.loc[target.cohort == group, "instance_id"])
        for arm in (REPAIRED, OFFICIAL):
            path = INDEPENDENT / f"{arm}_{group}.csv"
            receipt = read_artifact_json(INDEPENDENT / f"{arm}_receipt.json")
            if (receipt["execution_sha256"] != file_hash(PROTOCOL)
                    or receipt["outcomes_sha256"][group] != file_hash(path)):
                raise ValueError(f"Frozen outcomes changed: {path}")
            outcomes = pd.read_csv(path).set_index("instance_id")
            for start in range(0, len(cases[group]), BATCH):
                batch = cases[group][start:start + BATCH]
                selected = {c["instance_id"]: outcomes.loc[c["instance_id"]].to_dict()
                            for c in batch if c["instance_id"] in identities}
                if selected:
                    yield arm, group, start, batch, selected


def verify_release_entry():
    """Replay intact batches through the released evaluator, including all batch peers."""
    panel = read_artifact_json(INDEPENDENT / "sealed_panels.json")
    evidence = {}
    with TemporaryDirectory() as temporary:
        for group, cases in (("tail", panel["cohorts"]["tail"]), ("recorded", panel["recorded"])):
            cases = cases[:BATCH]
            table = pd.read_csv(INDEPENDENT / f"{REPAIRED}_{group}.csv").set_index("instance_id")
            output = run_batch(cases, policy_for(REPAIRED), Path(temporary))
            for row in output:
                archived = table.loc[row["instance_id"]]
                with np.load(ROOT / archived.trace) as before, np.load(row["trace"]) as current:
                    if any(not np.array_equal(before[k], current[k]) for k in before.files):
                        raise ValueError(f"Release replay differs for {row['instance_id']}")
                if row["terminal_frame"] != archived.terminal_frame or row["policy_stream"] != archived.policy_stream:
                    raise ValueError(f"Terminal or policy stream differs for {row['instance_id']}")
            evidence[group] = {"first_batch_count": len(output), "ids": [r["instance_id"] for r in output]}
    write_json(OUTPUT / "release_replay_check.json", {
        "arm": REPAIRED, "checked": "all archived NPZ arrays plus terminal frame and stream", "cohorts": evidence,
    })


def run_replay():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "historical_replay.csv"
    tasks = list(jobs())
    expected = {(arm, group, key) for arm, group, _, _, selected in tasks for key in selected}
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    complete = {(r["arm"], r["cohort"], r["instance_id"]) for r in rows
                if r["exact_state_command_mask_endpoint"] and file_hash(Path(r["plans"])) == r["plans_sha256"]}
    if len(rows) != len(complete):
        raise ValueError("Historical capture manifest has duplicate or stale evidence")
    tasks = [t for t in tasks if not all((t[0], t[1], key) in complete for key in t[4])]
    for recorded in (False, True):
        group_tasks = [task for task in tasks if (task[1] == "recorded") == recorded]
        if not group_tasks:
            continue
        with ProcessPoolExecutor(1 if recorded else 4, mp_context=multiprocessing.get_context("spawn")) as pool:
            for result in pool.map(replay_batch, group_tasks):
                rows.extend(r for r in result if (r["arm"], r["cohort"], r["instance_id"]) not in complete)
                temporary = path.with_suffix(".tmp.csv")
                pd.DataFrame(rows).to_csv(temporary, index=False)
                temporary.replace(path)
                print(f"Verified historical captures: {len(rows)}/218", flush=True)
    identities = {(r["arm"], r["cohort"], r["instance_id"]) for r in rows}
    if len(rows) != 218 or identities != expected:
        raise ValueError("Historical capture incomplete")
    recorded = pd.DataFrame(rows).query("cohort == 'recorded'")
    delta = recorded[["measured_history_first_acceleration_delta", "measured_history_first_steering_delta"]].abs()
    if len(recorded) != 44 or delta.isna().any().any():
        raise ValueError("Missing recording history control")
    write_json(OUTPUT / "historical_replay_protocol.json", {
        "source_execution_sha256": file_hash(PROTOCOL), "seed": SEED, "batch_size": BATCH,
        "manifest_sha256": file_hash(path), "mode": MODE, "verified_arm_rollouts": len(identities),
        "verified_fields": ["all_agents_state", "all_agents_commands", "presence", "takeovers",
                            "occupancy_release", "first_violation", "terminal_frame", "offroad", "collision",
                            "background_collision", "background_offroad", "finite", "deviated_frame",
                            "conflict_frame", "world_valid_prefix"],
        "numeric_comparison": "array_equal over the entire physical prefix",
        "original_batch_peers": "generated: live physics; recorded: original sealed peer prefixes with live focal physics",
        "generated_blas_threads": 1, "recorded_blas_threads": 32,
        "recorded_history_in_exact_replay": "generated_history(scene)",
        "recorded_manifest_description": read_artifact_json(PROTOCOL)["recorded_source"],
        "recorded_original_execution": {
            "cohort_windows": 2338, "selection": "B", "directly_replayed_windows": 22,
            "directly_replayed_arms": [OFFICIAL, REPAIRED], "reuse_applies_to": [OFFICIAL, KEEP, REPAIRED],
            "source_protocol_description": "Stage 3.4 fixed regression for the identical frozen weights (reused)",
            "frozen_recorded_table_sha256": {arm: file_hash(INDEPENDENT / f"{arm}_recorded.csv")
                                             for arm in (OFFICIAL, KEEP, REPAIRED)},
            "git_objects": {
                "independent_result.json": {
                    "blob": "f03a3fcd714b1f09ebc8e716edfca05076386861",
                    "sha256": "29f49c12525a73c2f3011a027836ea026ffc787207ef2d2fdd7a99dafb5a43d1",
                    "fields": "pair_counts.recorded, execution_sha256, evidence_sha256, recorded_source, route"},
                "execution_protocol.json": {
                    "blob": "84e517fe89ba9d6eb0481af17baa4d47321b7523",
                    "sha256": "e5acd40897e3cc0e3737bc7c3eebad7b14edfc966ea6ed98c5ce5dfbe0f73d32",
                    "fields": "route, recorded_source, sources_sha256, weights_sha256"},
                "ads/flow_planner/rounD/enhancement_evaluate.py": {
                    "blob": "afbfc9bd3318d1ab00e7cc1cf7d43fbebb5d3acf",
                    "sha256": "cef2b44fcb9add5432e0bb7b62e8bb11f71689b73fcd817c84998f526706b080",
                    "call_site": "run/recorded_v3: route B copies all three recorded tables"},
                "ads/flow_planner/rounD/independent_evaluate.py": {
                    "blob": "b3bd7b78eca93afa26afefbb74a61a3f019faf4e",
                    "sha256": "a528ae9a46b2cc3211b0a79b1780beb508ce3f6900bbda14ed052604f9c54bc4",
                    "call_site": "run_batch passes loaded items to common.run_ads"},
                "ads/flow_planner/rounD/phase_e_initial.py": {
                    "blob": "a9b43148d8224ad6627b0de097aaa3ed00d0394f",
                    "sha256": "476097af09527fb8a42976d69b359d4369553760194435ef7dc2be36d8d8cba9",
                    "call_site": "run_ads passes make_world as factory without a history argument"},
            },
        },
        "recorded_measured_history_control": {
            "inputs": "The batch uses the same initial physical states, policy, decision streams, actuator and BLAS setting, and loads measured pre-window histories for all cases.",
            "tested_arm_rollouts": len(recorded), "changed_first_command": int(delta.ne(0).any(axis=1).sum()),
            "maximum_absolute_acceleration_difference_mps2": float(delta.iloc[:, 0].max()),
            "maximum_absolute_steering_difference_rad": float(delta.iloc[:, 1].max())},
    })


# --- offroad_witness.py: Verify road-safe responses from an actually executed rounD decision prefix. ---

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
                trial, _ = witness_execute(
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
                check, captures = witness_execute(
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


# --- offroad_development.py: Run the released policy on isolated mechanism-diagnosis roots before any training. ---

DEVELOPMENT = EXPERIMENT / "development"


def execute(cases, policy, *, official=False):
    entries = [load_entry(case) for case in cases]
    for item, _, _ in entries:
        item.update(policy_mode="development", policy_seed=SEED, policy_random_id=item["instance_id"])
    worlds, _ = rollout_policy(
        entries,
        world_setup()[0],
        policy,
        world_factory=make_world,
        observer=observe,
        tracker_factory=RecordingTracker,
    )
    outcomes = []
    for case, world in zip(cases, worlds, strict=True):
        summary = world.summary()
        if not summary["finite"]:
            raise FloatingPointError(case["instance_id"])
        identity = case["instance_id"]
        row = dict(
            case,
            **summary,
            world_valid_prefix=clean_before(world),
            policy_stream=PolicyRandomContext(policy.algorithm, SEED, "development", identity).identity,
        )
        if official or summary["offroad"]:
            folder = STORE / "development" / "failures" / identity
            if official:
                folder = folder / "official"
            folder.mkdir(exist_ok=True, parents=True)
            trace, plans = folder / "trace.npz", folder / "plans.npz"
            save_rollout(trace, world)
            np.savez_compressed(plans, **plan_arrays(world))
            row.update(
                trace=str(trace),
                trace_sha256=file_hash(trace),
                plans=str(plans),
                plans_sha256=file_hash(plans),
            )
        outcomes.append(row)
    return outcomes


def run_development():
    policy = load_policy(REPAIRED, "cuda")
    failures = []
    for offset in range(0, MECHANISM_SIZE, BLOCK):
        for source in COHORTS:
            stem = f"roots-{offset:05d}.json"
            ledger = DEVELOPMENT / "admission" / source / stem
            while not ledger.exists():
                sleep(2)
            path = DEVELOPMENT / "execution" / source / stem
            if path.exists():
                block = read_artifact_json(path)
                if block["admission_sha256"] != file_hash(ledger):
                    raise ValueError(f"Admission changed since development rollout: {ledger}")
                rows = block["outcomes"]
            else:
                rows = execute(read_artifact_json(ledger)["cases"], policy)
                write_json(path, dict(admission_sha256=file_hash(ledger), outcomes=rows))
            failures.extend(row for row in rows if row["offroad"])
            write_json(DEVELOPMENT / "failures.json", failures)
            print(source, offset, "offroad total", len(failures), flush=True)


def diagnose():
    output = []
    for row in read_artifact_json(DEVELOPMENT / "failures.json"):
        _, scene, _ = load_entry(row)
        trace, plans = Path(row["trace"]), Path(row["plans"])
        if file_hash(trace) != row["trace_sha256"] or file_hash(plans) != row["plans_sha256"]:
            raise ValueError(f"Development capture changed for {row['instance_id']}")
        with np.load(trace) as archive, np.load(plans) as capture:
            frames, summary = diagnose_arm(
                scene,
                archive,
                dict(capture),
                clean_prefix=row["world_valid_prefix"],
                conflict_frame=row["conflict_frame"] if row["conflict_frame"] is not None else -1,
                deviated_frame=row["deviated_frame"] if row["deviated_frame"] is not None else -1,
            )
        frames.to_csv(trace.with_name("frame_measures.csv"), index=False)
        output.append(
            dict(
                instance_id=row["instance_id"],
                source=row["source"],
                collision=row["collision"],
                clean_full=not row["background_collision"] and not row["background_offroad"],
                frame_measures=str(trace.with_name("frame_measures.csv")),
                **summary,
            )
        )
    pd.DataFrame(output).to_csv(DEVELOPMENT / "attribution.csv", index=False)


def official_comparison():
    cases = read_artifact_json(DEVELOPMENT / "failures.json")
    records = []
    cache = DEVELOPMENT / "official_comparison.json"
    previous = read_artifact_json(cache) if cache.is_file() else []
    known = {r["instance_id"]: r for r in previous}
    pending = [r for r in cases if r["instance_id"] not in known]
    if pending:
        policy = load_policy(OFFICIAL, "cuda")
        for start in range(0, len(pending), BLOCK):
            selected = [
                {
                    k: row[k]
                    for k in (
                        "instance_id",
                        "source",
                        "root_id",
                        "sha256",
                        "path",
                        "physical_key",
                        "reference_identity",
                        "exogenous_reference_id",
                    )
                }
                for row in pending[start : start + BLOCK]
            ]
            known.update({r["instance_id"]: r for r in execute(selected, policy, official=True)})
    for case in cases:
        record = known[case["instance_id"]]
        if record["policy_stream"] != case["policy_stream"] or record["sha256"] != case["sha256"]:
            raise ValueError("Paired development arms disagree on scene or decision stream")
        records.append(record)
    write_json(cache, records)


def seal_mechanism_gate():
    attribution = pd.read_csv(DEVELOPMENT / "attribution.csv")
    suffix = pd.read_csv(DEVELOPMENT / "same_prefix_outcomes.csv")
    official = pd.DataFrame(read_artifact_json(DEVELOPMENT / "official_comparison.json"))
    official["official_endpoint"] = np.select(
        [official.offroad & official.collision, official.offroad, official.collision],
        ["offroad_and_collision", "offroad", "collision"],
        default="safe",
    )
    result = attribution.merge(
        suffix[["instance_id", "verified", "start", "full_horizon", "prefix_exact"]],
        on="instance_id",
        validate="one_to_one",
    )
    result = result.merge(
        official[["instance_id", "official_endpoint"]], on="instance_id", validate="one_to_one"
    )
    if len(result) != len(read_artifact_json(DEVELOPMENT / "failures.json")):
        raise ValueError("Attribution, paired comparison or suffix proof missing")
    # One row per generated root. Successful full-horizon matching prefixes must start after zero.
    if (
        not result.loc[result.verified, "start"].gt(0).all()
        or not result.loc[result.verified, "full_horizon"].eq(149).all()
        or not result.loc[result.verified, "prefix_exact"].eq(True).all()
    ):
        raise ValueError("Invalid nonzero reached-state proof")
    output = {}
    for key, group in result.groupby("mechanism"):
        hit = group[group.verified & group.admissible_geometry & group.clean_full & group.clean_prefix]
        output[key] = {
            "roots": len(group),
            "official_endpoints": dict(Counter(group.official_endpoint)),
            "verified_suffixes": len(hit),
            "verified_terminal_lanes": sorted(map(int, hit.lane_id.unique())),
            "verified_official_safe": int(hit.official_endpoint.eq("safe").sum()),
            "passes": len(hit) >= 10 and hit.lane_id.nunique() >= 2,
        }
    current = [
        r for path in DEVELOPMENT.glob("execution/*/*.json") for r in read_artifact_json(path)["outcomes"]
    ]
    counts = dict(Counter(r["source"] for r in current))
    if (
        counts != dict.fromkeys(COHORTS, MECHANISM_SIZE)
        or len({r["root_id"] for r in current}) != 2 * MECHANISM_SIZE
    ):
        raise ValueError("Development execution is incomplete or contains duplicate roots")
    write_json(
        DEVELOPMENT / "mechanism_gate.json",
        {
            "cases": counts,
            "current_offroad": dict(Counter(r["source"] for r in current if r["offroad"])),
            "mechanisms": output,
            "diagnostic_scope": "development, generated roots; conditional on current offroad",
            "inputs": {
                name: file_hash(DEVELOPMENT / name)
                for name in (
                    "allocation.json",
                    "failures.json",
                    "official_comparison.json",
                    "attribution.csv",
                    "same_prefix_outcomes.csv",
                    "admission_audit.json",
                )
            },
        },
    )


# --- offroad_mining.py: Mine clean, narrowed-road interactions and verify paired training decisions under a physical budget. ---

DEST = EXPERIMENT / "mining"
EXTERNAL = STORE / "mining"
BUDGET = 450_000
BATCH_DRAWS = 24
STEPS = 149
WITNESS_CAP = 12 * 2 * STEPS
CELLS = tuple(f"{s}_{t}" for s in ("tail", "natural") for t in ("entry", "circulation"))


def mining_protocol():
    return {
        "seed": SEED,
        "budget_physical_steps": BUDGET,
        "draw_batch": BATCH_DRAWS,
        "charged": [
            "background_admission",
            "actual_policy_execution",
            "every_witness_trial_and_verification",
        ],
        "operator": "cost-normalized OperatorAllocation over source/entry or circulating, 20% unconditional",
        "objective": "distinct verified directional roots usable in historical source/branch pairs",
        "frozen_streams": "named_stream(SEED, offroad_mining, completed_batches)",
        "qualifying_training_context": "clean actual planning intrusion, or safe actual clearance <=0.50m and "
        "simultaneous active plan clearance <=0.25m; active plan fully outside also eligible",
        "start_rule": "nonzero decision before sustained narrowing (two consecutive declining decision endpoints "
        "and total >=0.10m) or before first visible conflict. Require tight event within next 1s. Two actions remain.",
        "witness": "one complete 12-response search per selected start, paired full-horizon verification, highest safe moving progress",
        "early_stop": "20 different, supported directional roots with matched source/branch and first decision "
        "signed physical acceleration change, at least one observed no-conflict context; otherwise exhaust budget",
        "decision_stream": "training, 20260926, scene instance_id",
        "mechanism_pool": str(EXPERIMENT / "development/attribution.csv"),
    }


def candidate(world, archive, plans):
    ego = archive["trace"][:, 0]
    gap = shapely.distance(
        shapely.polygons(corners(ego[:, :3], world.size[0])), world.scene.graph.drivable.boundary
    )
    if world.summary()["collision"] or gap.min() > 0.5 or not clean_before(world):
        return None
    frames, summary = diagnose_arm(
        world.scene,
        archive,
        plans,
        conflict_frame=world.first_conflict_frame,
        deviated_frame=world.deviated_frame,
    )
    failed = world.summary()["offroad"]
    if failed and summary["mechanism"] != "planning_intrusion":
        return None
    both = (
        (frames.clearance_m <= 0.5) & ((frames.plan_clearance_m <= 0.25) | ~frames.plan_on_road)
    ).to_numpy()
    if failed:
        both[summary["first_execution_breach_frame"]] = True
    cycle = np.arange(0, len(frames), 5)
    starts = []
    for i, start in enumerate(cycle[1:-2], 1):
        if not both[start + 1 : start + 26].any():
            continue
        a, b, c = gap[cycle[i : i + 3]]
        if a > b > c and a - c >= 0.10:
            starts.append(int(start))
            break
    conflict = world.first_conflict_frame
    if conflict is not None and conflict > 5:
        start = 5 * ((conflict - 1) // 5)
        if start + 10 < len(frames) and both[start + 1 : start + 26].any():
            starts.append(start)
    if not starts:
        return None
    start = min(starts)
    frame = frames.iloc[start]
    return dict(
        start=start,
        kind="planning_intrusion" if failed else "boundary_tight",
        lane_id=int(frame.lane_id),
        maneuver=frame.maneuver,
        context=frame.context,
        min_clearance_m=float(gap.min()),
        target_lane_context=frame.target_lane_context,
        confirmed_plan_outside=bool((~frames.plan_on_road.iloc[start + 1 : start + 26]).any()),
    )


def witness(job):
    case, row, allowance = job
    result = verify_response(
        case,
        row["trace"],
        EXTERNAL / "witnesses",
        budget=allowance,
        compare_responses=True,
        permitted_starts=[row["candidate"]["start"]],
    )
    if result["verified"]:
        start = result["start"]
        with np.load(row["trace"]) as baseline, np.load(result["witness"]) as intervention:
            accel_before = baseline["commands"][start : start + 5, 0, 0]
            accel_after = intervention["commands"][start : start + 5, 0, 0]
            delta = float(np.mean(accel_after - accel_before))
        result["first_action_acceleration_change_mps2"] = delta
        result["direction_supported"] = bool(
            (result["family"] == "yield" and delta < 0.0) or (result["family"] == "pace" and delta > 0.0)
        )
        result["source_branch_match"] = bool(
            result["direction_supported"] and (case["source"] == "tail" or result["family"] == "yield")
        )
    return result


def mine_batch(index, room, allocator, flows, model, policy, control, decoder, pool, registry):
    rng = np.random.default_rng(named_stream(SEED, "offroad_mining", index))
    probabilities = allocator.probabilities("terminal")
    cell = str(rng.choice(list(probabilities), p=list(probabilities.values())))
    source = ("tail" if rng.random() < 0.5 else "natural") if cell == "joint" else cell.split("_")[0]
    topology = None if cell == "joint" else 1 if cell.endswith("entry") else 2
    # Reserve enough room for all potential admissions and full learned-policy executions.
    if room == 0:
        return None
    n = min(BATCH_DRAWS, max(1, room // (2 * STEPS)))
    folder = EXTERNAL / "scenes" / source
    folder.mkdir(parents=True, exist_ok=True)
    draws = flows[source].draw(n, rng, topology=topology)
    rows, inputs, cases = [], [], []
    for number, (raw, scene) in enumerate(draws):
        ref_id = f"offroad_repair/mining/{source}/{index}/{number}"
        key = physical_key(scene if scene is not None else raw)
        identity = json_hash(["offroad_repair", "mining", source, key, ref_id])
        row = dict(
            root_id=identity,
            physical_key=key,
            reference_identity=ref_id,
            selected=False,
            reason="initial_projection",
            physical_steps=0,
            ads_steps=0,
            witness_steps=0,
        )
        if any(row[k] in registry[t] for t, k in IDENTITY_FIELDS.items()):
            row["reason"] = "duplicate_identity"
        elif scene is not None:
            inputs.append((row, scene))
        reserve(registry, row)
        rows.append(row)
    checks = previews(
        [(row["reference_identity"], scene) for row, scene in inputs],
        model,
        pool,
        control,
        decoder,
        [min(room, STEPS)] * len(inputs),
    )
    decision_rows = []
    for (row, scene), (reference, checked) in zip(inputs, checks, strict=True):
        row.update(reason=";".join(checked["reasons"]), physical_steps=checked["physical_steps"])
        if checked["qualified"]:
            item = {key: row[key] for key in IDENTITY_FIELDS.values()}
            item.update(
                instance_id=row["root_id"], source=source, exogenous_reference_id=row["reference_identity"]
            )
            cases.append(scene_file(item, scene, reference, folder))
            row["selected"] = True
            decision_rows.append(row)
    entries = [load_entry(c) for c in cases]
    for item, _, _ in entries:
        item.update(policy_mode="training", policy_seed=SEED, policy_random_id=item["instance_id"])
    ads_allowance = min(STEPS, (room - sum(r["physical_steps"] for r in rows)) // max(1, len(entries)))
    if not ads_allowance and entries:
        # This final admitted scene remains reserved even when no policy execution fits.
        for row in decision_rows:
            row["policy_budget_censored"] = True
        entries, decision_rows = [], []
    worlds, _ = rollout_policy(
        entries,
        world_setup()[0],
        policy,
        world_factory=make_world,
        observer=observe,
        limits=[ads_allowance] * len(entries),
        tracker_factory=RecordingTracker,
    )
    jobs = []
    for (case, _, _), row, world in zip(entries, decision_rows, worlds, strict=True):
        stats = world.summary()
        if not stats["finite"]:
            raise ValueError(f"Nonfinite training rollout: {case['instance_id']}")
        row.update(ads_steps=world.frame, actual=stats, clean_prefix=clean_before(world))
        if world.frame < STEPS and world.first_violation is None:
            row["policy_budget_censored"] = True
            continue
        archive = rollout_arrays(world)
        plans = plan_arrays(world)
        details = candidate(world, archive, plans)
        if details:
            folder = EXTERNAL / "trajectories" / case["instance_id"]
            folder.mkdir(exist_ok=True, parents=True)
            trace = folder / "trace.npz"
            np.savez_compressed(trace, **archive)
            path = folder / "plans.npz"
            np.savez_compressed(path, **plans)
            row.update(
                trace=str(trace),
                trace_sha256=file_hash(trace),
                plans=str(path),
                plans_sha256=file_hash(path),
                candidate=details,
            )
            jobs.append((case, row))
    spent = sum(r["physical_steps"] + r["ads_steps"] for r in rows)
    # Spend the last complete witness allowances on departures before boundary-tight roots.
    jobs.sort(key=lambda pair: pair[1]["candidate"]["kind"] != "planning_intrusion")
    while jobs and room - spent >= WITNESS_CAP:
        num = min(len(jobs), (room - spent) // WITNESS_CAP)
        selected, jobs = jobs[:num], jobs[num:]
        payload = [(case, row, WITNESS_CAP) for case, row in selected]
        for (_, row), result in zip(selected, pool.map(witness, payload), strict=True):
            row.update(witness=result, witness_steps=result["witness_steps"])
            spent += result["witness_steps"]
    if spent > room:
        raise RuntimeError("Exceeded physical collection budget")
    usable = sum(r.get("witness", {}).get("source_branch_match", False) for r in rows)
    allocator.record("terminal", cell, utility=min(2, usable), complete_cost_s=0.04 * max(1, spent))
    return dict(
        index=index,
        source=source,
        cell=cell,
        mixture=probabilities,
        attempts=rows,
        cases=cases,
        spent=spent,
        matchable=usable,
        allocator=allocator.state(),
    )


def audit_collection(spent, eligible):
    from ads.flow_planner.rounD.offroad_audit import separation

    charges = Counter()
    strata = Counter()
    groups = Counter()
    labels, censored = [], []
    compared = 0
    trials = 0
    blocks = sorted((DEST / "admission").glob("*/*.json"))
    for path in blocks:
        block = read_artifact_json(path)
        for row in block["attempts"]:
            charges.update({k: row[k] for k in ("physical_steps", "ads_steps", "witness_steps")})
            strata[f"{block['source']}/draws"] += 1
            strata[f"{block['source']}/admitted"] += int(row["selected"])
            if "candidate" not in row:
                continue
            candidate = row["candidate"]
            groups[
                f"{block['source']}/{candidate['kind']}/{candidate['context']}/{candidate['lane_id']}"
            ] += 1
            if "witness" not in row:
                censored.append(row["root_id"])
                continue
            w = row["witness"]
            compared += 1
            trials += len(w["trials"])
            if sum(t["trial_steps"] + t["verification_steps"] for t in w["trials"]) != row["witness_steps"]:
                raise ValueError(f"Incomplete witness cost: {row['root_id']}")
            if len({(t["response"], t["start"]) for t in w["trials"]}) != 12:
                raise ValueError(f"Incomplete response menu: {row['root_id']}")
            if not w["verified"]:
                continue
            for key in ("witness", "labels"):
                if file_hash(Path(w[key])) != w[key + "_sha256"]:
                    raise ValueError(f"Verified training proof changed: {row['root_id']}")
            if (
                not w["prefix_exact"]
                or w["full_horizon"] != STEPS
                or w["start"] <= 0
                or w["hidden_input_checks"] < 2
            ):
                raise ValueError(
                    "Training witness did not verify prefix, horizon and observational invariance"
                )
            if w["decisions"][:2] != [w["start"], w["start"] + 5]:
                raise ValueError("Incomplete pair of reached decisions")
            labels.append(
                dict(
                    source=block["source"],
                    family=w["family"],
                    match=w["source_branch_match"],
                    instance_id=w["instance_id"],
                    start=w["start"],
                    response=w["response"],
                    context=candidate["context"],
                    kind=candidate["kind"],
                )
            )
    if spent != sum(charges.values()) or eligible != sum(r["match"] for r in labels):
        raise ValueError("Collection summary differs from the physical-step and root ledgers")
    return dict(
        costs=dict(charges),
        cohort_counts=dict(strata),
        identified_candidates=sum(groups.values()),
        compared_candidates=compared,
        witness_trials=trials,
        budget_censored_candidates=censored,
        candidate_context_lane_counts=dict(groups),
        verified_roots=labels,
        separate_identities=separation(),
    )


def run():
    allocation = DEST / "allocation.json"
    config = mining_protocol()
    if allocation.exists() and read_artifact_json(allocation) != config:
        raise ValueError("Mining protocol changed")
    write_json(allocation, config)
    allocator = OperatorAllocation(CELLS, reference_cost_s=360.0, batch_size=1)
    registry = new_registry()
    control, _, _, decoder = configuration()
    spent, eligible, clear = 0, 0, False
    paths = sorted((DEST / "admission").glob("*/*.json"), key=lambda p: p.name)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(int, range(8)))
        model, policy = References("cuda"), load_policy(REPAIRED, "cuda")
        flows = {s: ScenarioSampler(s, graph(), "cuda") for s in ("tail", "natural")}
        for index in range(100000):
            if index < len(paths):
                block = read_artifact_json(paths[index])
                if block["index"] != index:
                    raise ValueError("Non-contiguous mining ledger")
                allocator = OperatorAllocation.from_state(block["allocator"])
            else:
                block = mine_batch(
                    index, BUDGET - spent, allocator, flows, model, policy, control, decoder, pool, registry
                )
                if block is None:
                    break
                write_json(DEST / "admission" / block["source"] / f"roots-{index:05d}.json", block)
            spent += block["spent"]
            eligible += block["matchable"]
            clear |= any(
                r.get("witness", {}).get("source_branch_match", False)
                and r["candidate"]["context"] == "no_relevant_neighbor"
                for r in block["attempts"]
            )
            print("mining", index, spent, "steps", eligible, "directional roots", flush=True)
            if eligible >= 20 and clear:
                break
    write_json(
        DEST / "collection.json",
        dict(
            physical_steps=spent,
            unused_budget=BUDGET - spent,
            source_branch_supported_roots=eligible,
            includes_clear_road=clear,
            **audit_collection(spent, eligible),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("replay")
    sub.add_parser("verify-release")
    sub.add_parser("development")
    sub.add_parser("diagnose")
    sub.add_parser("official")
    sub.add_parser("seal-gate")
    sub.add_parser("mining")
    args = parser.parse_args()
    if args.command == "replay":
        run_replay()
    elif args.command == "verify-release":
        verify_release_entry()
    elif args.command == "development":
        run_development()
    elif args.command == "diagnose":
        diagnose()
    elif args.command == "official":
        official_comparison()
    elif args.command == "seal-gate":
        seal_mechanism_gate()
    elif args.command == "mining":
        run()
