"""Execute and verify paired rollouts using the frozen pure-weight policies."""

import argparse
import csv
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import cluster_difference_ci, paired_binary_difference_ci
from ads.flow_planner.rounD.conditional_repair import KEEP, OFFICIAL, REPAIRED, load_policy, release
from ads.flow_planner.rounD.experiment_paths import ROOT
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_panel import ALLOCATION, ARM_NAMES, DEST, PANEL, verify as verify_panel
from ads.flow_planner.rounD.planner import rollout_policy
from ads.flow_planner.rounD.rollout import clean_before, save_rollout
from ads.flow_planner.rounD.witness_gate import failure_geometry
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json, resolve_artifact_path

GROUPS = ("tail", "natural", "recorded")
BATCH = 24
MODE = "final_test"
IDENTITY = ["instance_id", "physical_key", "scene_sha256", "external_id", "policy_stream", "recording_id"]
PROTOCOL = DEST / "execution_protocol.json"
RESULT = DEST / "independent_result.json"
ENDPOINTS = ("violation", "collision", "offroad", "front", "rear", "side")


def archived_evidence(name):
    original = DEST / "measured_history" / "route_history_control" / name
    return original if original.is_file() else DEST / name


def paired_outcomes(before, after, source, reference, candidate, *, estimate_intervals=True):
    rows = []
    if not before[IDENTITY].equals(after[IDENTITY]):
        raise ValueError("Independent arms differ by scene, reference or decision random stream")
    for endpoint in (*ENDPOINTS, "progress_m", "both_safe_progress_m"):
        binary = endpoint in ENDPOINTS
        chosen = ~before.violation & ~after.violation if endpoint == "both_safe_progress_m" else slice(None)
        column = "progress_m" if endpoint == "both_safe_progress_m" else endpoint
        a, b = before.loc[chosen, column].to_numpy(float), after.loc[chosen, column].to_numpy(float)
        if not len(a):
            rows.append({"cohort": source, "reference": reference, "candidate": candidate, "endpoint": endpoint, "pairs": 0})
            continue
        delta = b - a
        clusters = before.loc[chosen, "recording_id"] if source == "recorded" else before.loc[chosen].index
        interval = [None, None]
        if estimate_intervals:
            interval = (paired_binary_difference_ci(delta) if binary and source != "recorded"
                        else cluster_difference_ci(delta, clusters, seed=SEED)[0])
        row = {"cohort": source, "reference": reference, "candidate": candidate, "endpoint": endpoint,
               "pairs": len(delta), "before": a.mean(), "after": b.mean(), "difference": delta.mean(),
               "paired95_lower": interval[0], "paired95_upper": interval[1],
               "valid_background_prefixes_in_both": int((before.loc[chosen, "world_valid_prefix"]
                                                         & after.loc[chosen, "world_valid_prefix"]).sum())}
        if binary:
            row.update(before_count=int(a.sum()), after_count=int(b.sum()), eliminated=int((delta < 0).sum()),
                       added=int((delta > 0).sum()))
        rows.append(row)
    return rows


def outcome_class(frame):
    return np.select((frame.collision & frame.offroad, frame.collision, frame.offroad),
                            (frame.contact_family.fillna("collision") + "_and_offroad",
                             frame.contact_family.fillna("collision"), "offroad"), default="safe")


def execution():
    cases = verify_panel()
    config = read_artifact_json(PROTOCOL)
    allocation = read_artifact_json(ALLOCATION)
    identities, _ = release()
    if (config["weights_sha256"] != identities or allocation["weights_sha256"] != identities
            or config["mode"] != MODE or config["seed"] != SEED or config["batch_size"] != BATCH
            or config["arms"] != list(ARM_NAMES) or config["road_conflict_forecast"] is not None
            or config["panel_sha256"] != file_hash(PANEL) or config["allocation_sha256"] != file_hash(ALLOCATION)):
        raise ValueError("Independent execution differs from the released panel or policy")
    return cases


def verify_rows(rows, cases, arm, group):
    if len(rows) != len(cases):
        raise ValueError(f"Incomplete {arm} / {group} execution")
    for row, case in zip(rows, cases, strict=True):
        identity = case["instance_id"]
        reference = case.get("exogenous_reference_id", identity)
        stream = PolicyRandomContext("flow_planner", SEED, MODE, identity).identity
        trace = resolve_artifact_path(row["trace"], base=ROOT)
        expected_path = DEST / "traces" / arm / group / f"{identity}.npz"
        if (row["instance_id"] != identity or row["scene_sha256"] != case["sha256"]
                or row["physical_key"] != case["physical_key"] or row["external_id"] != reference
                or row["policy_stream"] != stream or trace != expected_path):
            raise ValueError(f"Independent identity changed: {arm} / {group} / {identity}")
        if file_hash(trace) != row["trace_sha256"]:
            raise ValueError(f"Independent trajectory changed: {trace}")


def tables(cases):
    result = read_artifact_json(RESULT)
    protocol_hash = file_hash(PROTOCOL)
    if (result["execution_sha256"] != protocol_hash or result["arms"] != list(ARM_NAMES)
            or result["pair_counts"] != {group: len(rows) for group, rows in cases.items()}):
        raise ValueError("Independent results use another execution protocol")
    for name, digest in result["evidence_sha256"].items():
        if file_hash(archived_evidence(name)) != digest:
            raise ValueError(f"Independent evidence changed: {name}")
    data = {}
    for arm in ARM_NAMES:
        receipt = read_artifact_json(DEST / f"{arm}_receipt.json")
        if receipt["execution_sha256"] != protocol_hash or set(receipt["outcomes_sha256"]) != set(GROUPS):
            raise ValueError(f"Independent receipt changed for {arm}")
        for group in GROUPS:
            path = DEST / f"{arm}_{group}.csv"
            if file_hash(path) != receipt["outcomes_sha256"][group]:
                raise ValueError(f"Independent endpoint table changed: {path}")
            frame = pd.read_csv(path)
            verify_rows(frame.to_dict("records"), cases[group], arm, group)
            if (not frame.finite.all() or not frame.violation.equals(frame.collision | frame.offroad)
                    or not np.array_equal(frame[["front", "side", "rear"]].sum(axis=1), frame.collision.astype(int))
                    or (group == "recorded" and frame.recording_id.tolist() != [r["recording_id"] for r in cases[group]])):
                raise ValueError(f"Contradictory terminal outcomes: {path}")
            data[arm, group] = frame
    for group in GROUPS:
        if any(not data[OFFICIAL, group][IDENTITY].equals(data[arm, group][IDENTITY]) for arm in (KEEP, REPAIRED)):
            raise ValueError(f"Policies executed different scenes or random streams in {group}")
    return data


def run_batch(cases, policy, folder, *, measured_history=False):
    entries = [load_entry(case) for case in cases]
    for item, _, _ in entries:
        item.update(policy_mode=MODE, policy_seed=SEED, policy_random_id=item["instance_id"])

    recorded = any(item["source"] == "recorded" for item, _, _ in entries)
    factory = make_world
    if measured_history:
        histories = {id(scene): item["history"] for item, scene, _ in entries}
        if any(item["source"] != "recorded" or item["history"] is None for item, _, _ in entries):
            raise ValueError("Measured regression requires recorded pre-window history for every case")

        def factory(scene, reference, assets):
            return make_world(scene, reference, assets, history=histories[id(scene)])

    with threadpool_limits(32 if recorded and not measured_history else 1, user_api="blas"):
        worlds, _ = rollout_policy(entries, world_setup()[0], policy, world_factory=factory,
                                   observer=observe, tracker_factory=NativeTracker)
    outcomes = []
    for case, world in zip(cases, worlds, strict=True):
        row = world.summary()
        identity = case["instance_id"]
        if not row["finite"]:
            raise FloatingPointError(f"Nonfinite independent window: {identity}")
        family = (failure_geometry(world.scene, world.trace, world.present, world.frame, True)[0]
                  if row["collision"] else None)
        path = folder / f"{identity}.npz"
        temporary = path.with_suffix(".tmp.npz")
        save_rollout(temporary, world)
        temporary.replace(path)
        row.update(instance_id=identity, physical_key=case["physical_key"], scene_sha256=case["sha256"],
                   external_id=case.get("exogenous_reference_id", identity), recording_id=case.get("recording_id"),
                   policy_stream=PolicyRandomContext(policy.algorithm, SEED, MODE, identity).identity,
                   trace=str(path), trace_sha256=file_hash(path), world_valid_prefix=clean_before(world),
                   violation=row["collision"] or row["offroad"], contact_family=family,
                   **{tag: tag == family for tag in ("front", "rear", "side")})
        outcomes.append(row)
    return outcomes


def execute(arm, output, device, *, measured_history=False):
    cases = execution()
    output.mkdir(parents=True, exist_ok=measured_history)
    policy = load_policy(arm, device)
    groups = ("recorded",) if measured_history else GROUPS
    with (output / ".execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in groups:
            folder = output / "traces" / arm / group
            folder.mkdir(parents=True, exist_ok=measured_history)
            endpoints = output / f"{arm}_{group}.csv"
            completed = 0
            prior = []
            if measured_history and endpoints.is_file():
                with endpoints.open(newline="") as stream:
                    prior = list(csv.DictReader(stream))
                if len(prior) > len(cases[group]):
                    raise ValueError("Recorded checkpoint exceeds sealed cohort")
                completed = len(prior) if len(prior) == len(cases[group]) else len(prior) // BATCH * BATCH
                prior = prior[:completed]
                for row, case in zip(prior, cases[group][:completed], strict=True):
                    trace = folder / f"{case['instance_id']}.npz"
                    if (row["instance_id"] != case["instance_id"] or row["scene_sha256"] != case["sha256"]
                            or resolve_artifact_path(row["trace"], base=ROOT) != trace or file_hash(trace) != row["trace_sha256"]):
                        raise ValueError(f"Measured checkpoint differs from sealed input {case['instance_id']}")
            if completed == len(cases[group]):
                continue
            _write_batches(endpoints, cases[group], policy, folder, prior, measured_history, arm)


def _write_batches(endpoints, cases, policy, folder, prior, measured_history, arm):
    pending = endpoints.with_suffix(".pending")
    with pending.open("w", newline="") as stream:
        if prior:
            writer = csv.DictWriter(stream, fieldnames=list(prior[0]))
            writer.writeheader()
            writer.writerows(prior)
    pending.replace(endpoints)
    with endpoints.open("a", newline="") as stream:
        if prior:
            writer = csv.DictWriter(stream, fieldnames=list(prior[0]))
        else:
            writer = None
        for start in range(len(prior), len(cases), BATCH):
            rows = run_batch(cases[start:start + BATCH], policy, folder, measured_history=measured_history)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            if measured_history and ((start // BATCH) % 8 == 0 or start + BATCH >= len(cases)):
                print(f"{arm}: {start + len(rows)}/{len(cases)} measured windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARM_NAMES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--recorded-measured", action="store_true")
    args = parser.parse_args()
    if (args.arm is None) != (args.output is None):
        parser.error("--arm and --output are required together to execute new rollouts")
    if args.arm:
        execute(args.arm, args.output, args.device, measured_history=args.recorded_measured)
    else:
        data = tables(execution())
        print({f"{arm} / {group}": len(frame) for (arm, group), frame in data.items()})
