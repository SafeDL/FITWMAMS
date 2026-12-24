"""Collect verified corrections from the learner's reached training states."""

import fcntl
import json
from collections import Counter

import numpy as np
import torch

from ads.common.control import NuplanTrajectoryController
from ads.common.instances import GeneratedInstance, file_hash, json_hash
from ads.common.nuplan.teacher import demonstration
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import load_policy, load_world
from ads.diffusion_planner.label_tracking import LabelTracker
from ads.diffusion_planner.reached_states import correct
from ads.diffusion_planner.repair_action_diagnostics import RESULTS as ACTION_RESULTS
from ads.diffusion_planner.repair_cohorts import (
    OUTPUT,
    read,
    reference,
    save_once,
    verify,
)
from ads.diffusion_planner.repair_reached_action_diagnostics import front_context
from ads.diffusion_planner.repair_student_replay import REPLAY_WORK
from ads.failure_search.paired_materials import check_purpose
from ads.failure_search.paired_supervision import (
    SupervisionRules,
    anchor_keys,
    save_tensors,
)

COUNT = 64
CALL_CAP = 128
REPORT = ACTION_RESULTS / "following_preservation"
WORK = REPLAY_WORK / "following_preservation"
RESULTS = REPORT / "reached_training"
OUTPUT_WORK = WORK / "reached_training"
TRACKING_REPORT = ACTION_RESULTS / "tracking_execution_retention"
TRACKING_WORK = REPLAY_WORK / "tracking_execution_retention"


def training_inputs(contract):
    split = read(verify(contract["split"]))
    keep_spec = read(verify(split["keep_source"]))
    selected = read(verify(split["keep_indices"]))
    protected = set(keep_spec["protected_roots"]) | set(split["connected_roots"]["roots_to_component"])
    rows = [keep_spec["keep"][i] for i in selected]
    rows = sorted(rows, key=lambda row: json_hash([contract["seed"], row["record"]["instance_hash"]]))
    jobs = []
    roots = set()
    for row in rows:
        baseline = row["record"]
        if (baseline["source_kind"] != "tail_generated" or baseline["policy_random_mode"] != "search"
                or baseline["safety_failure"] or baseline["stalled"]):
            continue
        instance = GeneratedInstance.load(row["instance_path"])
        if instance.root_sample_id in roots:
            continue
        check_purpose(instance, protected)
        context = PolicyRandomContext("diffusion_planner", contract["seed"], "search", instance.instance_hash)
        if (instance.instance_hash != baseline["instance_hash"]
                or baseline["policy_stream_id"] != context.identity):
            raise ValueError("Successful training scene or planning stream changed")
        current = instance.event.initial_states
        speeds = float(np.linalg.norm(current[0, 2:4]))
        causal = front_context(instance.event, current)
        headway, ttc = causal["gap_m"], causal["ttc_s"]
        if headway is None or not 5. <= headway <= 20. or speeds < 23. or (ttc is not None and ttc <= 6.):
            continue
        path = reference(row["instance_path"])
        if path["sha256"] != row["instance_sha256"]:
            raise ValueError("Successful training instance bytes changed")
        roots.add(instance.root_sample_id)
        jobs.append(dict(instance_id=instance.instance_hash, root=instance.root_sample_id, instance=path,
                         baseline=baseline, initial_speed_mps=speeds, **causal))
        if len(jobs) == COUNT:
            break
    if len(jobs) != COUNT:
        raise ValueError("Insufficient eligible existing training curves")
    return jobs, sorted(protected)


def main():
    torch.set_num_threads(1)
    evidence_path = REPORT / "reached_action_regressions.json"
    evidence = read(evidence_path)
    if evidence["summary"]["following_reached_weaker_braking_in_context"] <= evidence["summary"]["initial_weaker_braking_in_context"]:
        raise ValueError("Expected the measured loss of braking on reached states")
    previous = read(verify(evidence["gate"]))
    if previous["gate_passed"]:
        raise ValueError("The previous student already passed closed-loop development")
    previous_protocol = read(verify(previous["protocol"]))
    model = previous_protocol["candidate"]
    training = read(verify(previous_protocol["training"]))
    settings = read(verify(previous_protocol["inputs"]))["settings"]
    original_protocol = read(OUTPUT / "training_protocol.json")
    sealed = read(verify(original_protocol["final"]))
    sampler, factory, evt, assets = load_world(settings)
    del sampler
    if assets != sealed["world_assets"]["tail_generated"]:
        raise ValueError("Use the world from the preceding paired development run")
    jobs, protected = training_inputs(training)
    spec_path = RESULTS / "protocol.json"
    save_once(spec_path, dict(previous=reference(evidence_path), policy=model, jobs=jobs,
                              protected_roots=protected, world=assets,
                              selection=dict(count=COUNT, min_initial_mps=23., initial_front_gap_m=[5., 20.],
                                             initial_ttc_absent_or_above_s=6., one_per_root=True),
                              per_failure_solver_call_cap=CALL_CAP, implementation=reference(__file__)))
    policy = load_policy("diffusion_planner", verify(model), device=settings["runtime"]["device"])
    status = Counter()
    entries = []
    for job in jobs:
        instance = GeneratedInstance.load(verify(job["instance"]))
        directory = OUTPUT_WORK / instance.instance_hash
        result = correct(instance, policy, factory, evt, directory, policy_sha256=model["sha256"],
                         protocol_sha256=file_hash(spec_path), protected_roots=protected, cap=CALL_CAP)
        status[result["status"]] += 1
        if result["learner_execution"]["policy_stream_id"] != job["baseline"]["policy_stream_id"]:
            raise ValueError("Training counterpart uses a different planning stream")
        if result["qualified_new_suffix"]:
            entries.append(dict(instance_path=str(verify(job["instance"])), instance_sha256=job["instance"]["sha256"],
                                report_path=str(directory / "report.json"),
                                report_sha256=file_hash(directory / "report.json")))
        print(f"Reached training states {sum(status.values())}/{COUNT}, safe suffixes {len(entries)}", flush=True)
    save_once(RESULTS / "materials.json", dict(
        protocol=reference(spec_path), status=status, entries=entries, independent_policy_executions=0))


def _suffix_evidence(directory, report, name):
    return verify(dict(path=str(directory / name), sha256=report["evidence"][name]))


def reconstruct_suffix_labels(instance, original_report):
    report = read(original_report)
    if not report["qualified_new_suffix"] or report["instance_id"] != instance.instance_hash:
        raise ValueError("Expected a verified suffix on this training instance")
    directory = original_report.parent
    journal = _suffix_evidence(directory, report, "calls.jsonl")
    settled = [row for row in map(json.loads, journal.read_text().splitlines())
               if row["event"] == "settled"]
    witness, tracking = settled[-2:]
    if (witness["kind"], tracking["kind"]) != ("witness", "tracking"):
        raise ValueError("Successful suffix is missing the final witness and tracking calls")
    witness_path, tracking_path = [
        _suffix_evidence(directory, report, f"call_{row['index']:03d}.npz") for row in (witness, tracking)
    ]
    for call in (witness, tracking):
        meta = read(_suffix_evidence(directory, report, f"call_{call['index']:03d}.json"))
        if not meta["qualification"]["qualified"]:
            raise ValueError("Executed suffix did not pass traffic qualification")
    with np.load(witness_path, allow_pickle=False) as data:
        original = data["states"]
    with np.load(tracking_path, allow_pickle=False) as data:
        states, controls = data["states"], data["controls"]
    start = report["query_frame"]
    np.testing.assert_array_equal(states[:start + 1], original[:start + 1])
    teacher = LabelTracker(instance, original)
    tracker = NuplanTrajectoryController(instance.event)
    samples = demonstration(instance, states, "diffusion_planner", frames=range(start, len(states) - 3, 5))
    for sample in samples:
        frame = sample["frame_id"]
        plan = teacher.predict(sample["observation"])[0]
        tracker.current_ego = states[frame, 0].copy()
        tracker.update_target(plan)
        commands = np.stack([tracker.control(state[0]) for state in states[frame:min(frame + 5, len(controls))]])
        np.testing.assert_allclose(commands, controls[frame:frame + len(commands)], atol=2e-5, rtol=2e-5)
        valid = sample["future_valid"][0] & (frame + 2.5 * np.arange(1, 81) <= len(original) - 1)
        sample["future_valid"][0] = valid
        sample["target"][0] = np.where(valid[:, None], plan, 0.)
    contract_path = _suffix_evidence(directory, report, "contract.json")
    dependencies = [original_report, journal, witness_path, tracking_path, contract_path]
    return samples, controls, report, read(contract_path)["supervision_rules"], dependencies


def build_tracking_labels():
    original = reference(RESULTS / "materials.json")
    collection = read(verify(original))
    if collection["independent_policy_executions"] or not collection["entries"]:
        raise ValueError("Expected a training-only suffix bank")
    entries, stats, roots = [], Counter(), set()
    for item in collection["entries"]:
        instance = GeneratedInstance.load(verify(dict(path=item["instance_path"], sha256=item["instance_sha256"])))
        report_path = verify(dict(path=item["report_path"], sha256=item["report_sha256"]))
        samples, controls, old, rules, dependencies = reconstruct_suffix_labels(instance, report_path)
        directory = TRACKING_WORK / "training_labels" / instance.instance_hash
        directory.mkdir(parents=True, exist_ok=True)
        contract_path = directory / "contract.json"
        save_once(contract_path, dict(supervision_rules=rules, source=reference(report_path),
                                      implementation=reference(__file__)))
        target, tensors_path = directory / "report.json", directory / "supervision.npz"
        tensors = read(target)["tensors"] if target.exists() else save_tensors(tensors_path, samples)
        verify(tensors)
        refs = [reference(path) for path in (*dependencies, contract_path)]
        save_once(target, dict(
            instance_id=instance.instance_hash, instance_id_for_sampling=old["instance_id_for_sampling"],
            root_id=instance.root_sample_id, query_frame=old["query_frame"],
            critical_through_frame=old["critical_through_frame"], qualified_new_suffix=True,
            tensors=tensors, anchor_exact=[anchor_keys(sample, SupervisionRules(**rules))[0] for sample in samples],
            evidence={ref["path"]: ref["sha256"] for ref in refs},
            executed_first_step_braking=sum(float(controls[s["frame_id"], 0]) <= -2. for s in samples),
        ))
        entries.append({**item, "report_path": str(target), "report_sha256": reference(target)["sha256"]})
        stats["anchors"] += len(samples)
        stats["braking_anchors"] += sum(float(controls[s["frame_id"], 0]) <= -2. for s in samples)
        roots.add(instance.root_sample_id)
    save_once(TRACKING_REPORT / "training_labels.json", dict(
        original=original, original_collection=collection["protocol"], entries=entries,
        roots=len(roots), statistics=stats, independent_policy_executions=0, implementation=reference(__file__)))
    print(dict(stats, roots=len(roots)), flush=True)


if __name__ == "__main__":
    OUTPUT_WORK.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_WORK / "collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
    build_tracking_labels()
