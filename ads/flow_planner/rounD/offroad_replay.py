"""Capture 10 Hz plans and verify frozen paired rollouts in their native batch context."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.flow_planner.rounD.conditional_repair import KEEP, OFFICIAL, REPAIRED, load_policy
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, ROOT
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_evaluate import BATCH, GROUPS, MODE, PROTOCOL, execution, run_batch
from ads.flow_planner.rounD.planner import DECISION_FRAMES, rollout_policy
from ads.flow_planner.rounD.rollout import clean_before
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json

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


def main():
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


if __name__ == "__main__":
    main()
    verify_release_entry()
