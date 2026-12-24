"""Verify stored traces and labels, group related samples and freeze the three repair banks."""

import math
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ads.common.instances import GeneratedInstance, array_hash, file_hash, json_hash
from ads.common.nuplan.features import rear_offset
from ads.common.physical_identity import physical_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.common.witness import valid_search_execution
from ads.diffusion_planner.repair_cohorts import (
    ARCHIVE,
    HISTORY,
    OUTPUT,
    PRIOR,
    WORK,
    historical_usage,
    read,
    reference,
    save_once,
)
from ads.failure_search.paired_audit import checked_trace
from ads.failure_search.repair_comparison_search import SEED
from hierarchical_world_model.src.qualification import execution_qualification
from tools.artifact_paths import resolve_artifact_path

MATERIALS = OUTPUT / "materials"
SOURCES = {"conservative": PRIOR / "full_budget_materials",
           "recent": ARCHIVE / "diffusion_planner/materials/allocated"}


def traffic_context(event, state):
    """Only visible vehicles. Missing context never establishes an empty road."""
    ego = state[0]
    neighbors = state[1:][event.valid[1:]]
    geom = event.geometry
    lane = geom.nearest_lane(ego[:2])
    same = np.array([geom.nearest_lane(n[:2]) == lane for n in neighbors], bool)
    dx = neighbors[:, 0] - ego[0]
    front, rear = same & (dx > 0), same & (dx < 0)
    tags = []
    if front.any():
        tags.append("following")
        if np.any(neighbors[front, 4] < -1.5):
            tags.append("front_braking")
    if rear.any() and np.any(np.abs(dx[rear]) < 15):
        tags.append("close_rear")
    if front.any() and rear.any():
        tags.append("front_and_rear")
    lateral = neighbors[:, 1] - ego[1]
    if np.any(~same & (np.abs(dx) < 30) & (lateral * neighbors[:, 3] < 0)
              & (np.abs(neighbors[:, 3]) > .3)):
        tags.append("visible_cut_in_motion")
    if abs(ego[3]) > .3:
        tags.append("ego_lateral_motion")
    return tags or ["unknown_context"]


def action_group(controls):
    accel = controls[:25, 0]
    if len(accel) != 25 or not np.isfinite(accel).all():
        raise ValueError("Missing first-second tracking controls")
    lo, hi = (accel < -1.5).any(), (accel > 1.5).any()
    return ("mixed" if hi else "deceleration") if lo else ("acceleration" if hi else "mild")


def usable_execution(states, controls):
    return (np.isfinite(states).all() and np.isfinite(controls).all()
            and len(controls) == len(states) - 1
            and np.all((controls[:, 0] >= -8.00001) & (controls[:, 0] <= 4.00001))
            and np.all(abs(controls[:, 1]) <= .60001))


def evidence(job):
    source, role, row = job
    instance = GeneratedInstance.load(row["instance_path"])
    if (instance.instance_hash != row["instance_id"] or instance.root_sample_id != row["root_id"]
            or instance.purpose not in {"search", "repair"}
            or file_hash(row["instance_path"]) != row["instance_sha256"]):
        raise ValueError("Correction input identity changed")
    valid = True
    if source != "early":
        stem = Path(row["source_attempt"])
        original, states, controls, diagnostics = checked_trace(stem, "original", instance)
        record = original["record"]
        row["original"] = {"path": original["path"], "sha256": original["sha256"]}
        valid = (record["collision"] and record["numerical_valid"] and record["environment_valid"]
                 and valid_search_execution(instance, states, diagnostics, True))
        if physical_hash(instance, states, controls) != row["failure_physical_hash"]:
            raise ValueError("Archived collision trace identity differs")
    else:
        record = row["record"]
    if record["policy_stream_id"] != PolicyRandomContext("diffusion_planner", SEED, "search", instance.instance_hash).identity:
        raise ValueError("Archived planner stream differs")
    row.update(parent=instance.parent_id, source=source, role=role, stream=record["policy_stream_id"],
               rear_offset_m=rear_offset(instance.event.vehicle_dimensions),
               exogenous_sha256=array_hash(instance.event.exogenous_state.as_dict(), {}))
    for name in ("witness", "tracking", "tensors"):
        ref = row[name]
        if file_hash(ref["path"]) != ref["sha256"]:
            raise ValueError(f"Archived {name} bytes changed")
        ref["path"] = str(resolve_artifact_path(ref["path"]))
    row["instance_path"] = str(resolve_artifact_path(row["instance_path"]))
    traces = {}
    for name in ("witness", "tracking"):
        with np.load(row[name]["path"]) as data:
            states, controls = data["states"], data["controls"]
            diagnostics = [{key: data["diagnostic_" + key] for key in ("crashed", "offroad")}]
            valid &= execution_qualification(instance.event, states, diagnostics)["qualified"]
            valid &= usable_execution(states, controls)
            if not np.array_equal(states[0], instance.event.initial_states):
                raise ValueError("Safe demonstration initial state changed")
            if name == "witness" and physical_hash(instance, states, controls) != row["safe_physical_hash"]:
                raise ValueError("Witness physical identity changed")
            traces[name] = states, controls
    row["qualified"] = bool(valid)
    if not valid:
        row["reason"] = "current_full_window_or_precontact_check_failed"
        return row
    witness, _ = traces["witness"]
    _, tracking = traces["tracking"]
    row["action"] = action_group(tracking)
    row["context"] = traffic_context(instance.event, witness[0])
    frames = np.asarray(row["frame_ids"])
    with np.load(row["tensors"]["path"]) as data:
        if not np.array_equal(frames, data["frame_id"]):
            raise ValueError("Anchor frame IDs changed")
        current = np.linalg.norm(data["X/ego_current_state"][:, 4:6], axis=1)
        np.testing.assert_allclose(current, np.linalg.norm(witness[frames, 0, 2:4], axis=1), atol=1e-4)
        target, mask = data["Y"][:, 0, :10], data["mask"][:, 0, :10].astype(bool)
    axis = np.stack((np.cos(target[:, :, 2]), np.sin(target[:, :, 2])), axis=-1)
    centers = target[:, :, :2] + row["rear_offset_m"] * (axis - np.array([1., 0.]))
    speed = 10 * np.linalg.norm(np.diff(centers, axis=1, prepend=np.zeros((len(frames), 1, 2))), axis=-1)
    valid_segments = mask.copy()
    valid_segments[:, 1:] &= mask[:, :-1]
    road = instance.event.geometry
    geometry = []
    for frame in frames:
        ego = witness[frame, 0]
        lane = road.nearest_lane(ego[:2])
        geometry.append(dict(lane=int(lane), context=traffic_context(instance.event, witness[frame])))
    row["decision_evidence"] = [
        dict(frame=int(f), observed_speed_mps=float(current[j]), road=geometry[j],
             segment_speeds_mps=[float(v) if m else None for v, m in zip(speed[j], valid_segments[j])],
             tracking_control=tracking[f].tolist()) for j, f in enumerate(frames)]
    return row


def audit_archives():
    plans = read(ARCHIVE / "repair_protocol.json")
    prod = read(PRIOR / "full_budget_search/protocol.json")
    latest = read(ARCHIVE / "search_protocol.json")
    worlds = read(ARCHIVE / "cohorts/sealed.json")["world_assets"]["tail_generated"]
    if prod["policy_sha256"] != plans["official"]["diffusion_planner"]["sha256"]:
        raise ValueError("Conservative search used a different official policy")
    jobs = []
    for source, directory in SOURCES.items():
        for role in ("training", "validation"):
            bank = read(directory / f"{role}.json")
            differing = {k for k, v in bank["assets"].items() if worlds[k] != v}
            if source == "recent":
                if differing or latest["world"] != worlds:
                    raise ValueError("Recent search world differs")
            elif (differing - {"world_selection", "world_implementation"}
                  or bank["assets"]["world_implementation"] != prod["world_compatibility"]["historical_implementation_sha256"]
                  or worlds["world_selection"] != prod["world_compatibility"]["selection"]["current_sha256"]):
                raise ValueError("Conservative search world lacks compatibility evidence")
            jobs.extend((source, role, row) for row in bank["entries"])
    process_jobs(jobs, "archive_audit")


def process_jobs(jobs, tag):
    index = []
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, row in enumerate(pool.map(evidence, jobs, chunksize=4), 1):
            path = WORK / "materials/verified" / row["source"] / (row["instance_id"] + ".json")
            write_json(path, row)
            index.append(str(path))
            if i % 400 == 0:
                print(f"{tag} {i}/{len(jobs)}", flush=True)
    write_json(MATERIALS / f"{tag}.json", index)


def connected_components(rows):
    parent = {r["root_id"]: r["root_id"] for r in rows}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    owners = {}
    for r in rows:
        tokens = [("instance", r["instance_id"]), ("failure", r["failure_physical_hash"]),
                  ("safe", r["safe_physical_hash"]), ("sequence", r["sequence_exact"])]
        if r["parent"]:
            tokens.append(("instance", r["parent"]))
        tokens.extend(("anchor", a) for a in r["anchor_exact"])
        for token in tokens:
            a, b = find(r["root_id"]), find(owners.setdefault(token, r["root_id"]))
            parent[max(a, b)] = min(a, b)
    return {root: find(root) for root in parent}


def assemble():
    early_index = read(MATERIALS / "early_qualification.json")
    early = [r for path in early_index["entries"] if (r := read(path))["qualified"]]
    process_jobs([("early", "pending", r) for r in early], "early_audit")
    _, protected = historical_usage()
    keep_report = read(PRIOR / "full_budget_materials/successful_keep.json")
    protected.update("root:" + key for key in keep_report["protected_roots"])
    sealed = read(OUTPUT / "cohorts/sealed.json")
    fresh = {key: set() for key in ("instance_id", "root", "exogenous_sha256")}
    for ref in sealed["purpose_manifests"]["final_test"].values():
        for row in read(ref["path"]):
            for key in fresh:
                fresh[key].add(row[key])
    paths = [*read(MATERIALS / "early_audit.json"), *read(MATERIALS / "archive_audit.json")]
    rows = [dict(read(path), evidence_path=path) for path in paths]
    all_roots = {r["root_id"] for r in rows} | {r["root_sample_id"] for r in read(HISTORY / "experts/report.json")["reports"]}
    groups = connected_components(rows)
    roles, roots, excluded = defaultdict(set), defaultdict(set), set()
    for r in rows:
        g = groups[r["root_id"]]
        roots[g].add(r["root_id"])
        if r["qualified"] and r["role"] != "pending":
            roles[g].add(r["role"])
        if (r["root_id"] in fresh["root"] or r["instance_id"] in fresh["instance_id"]
                or r["parent"] in fresh["instance_id"] or r["exogenous_sha256"] in fresh["exogenous_sha256"]):
            raise ValueError("Final and correction identities intersect")
        if ("root:" + r["root_id"] in protected or "instance:" + r["instance_id"] in protected
                or (r["parent"] and "instance:" + r["parent"] in protected)):
            excluded.add(g)
    early_groups = {groups[r["root_id"]] for r in rows if r["qualified"] and r["source"] == "early"}
    order = sorted(early_groups - excluded, key=lambda g: json_hash([SEED, sorted(roots[g])]))
    for i, group in enumerate(order):
        roles[group].add("validation" if i < math.ceil(len(order) / 5) else "training")
    stats, admissions = {}, {}
    panels, exclusions = {}, {}
    for source in ("early", "conservative", "recent"):
        assigned, reasons = defaultdict(list), Counter()
        exclusions[source] = {}
        rows_source = [r for r in rows if r["source"] == source]
        for r in rows_source:
            group = groups[r["root_id"]]
            if not r["qualified"]:
                reasons[r["reason"]] += 1
                exclusions[source][r["instance_id"]] = r["reason"]
            elif group in excluded or len(roles[group]) != 1:
                reasons["protected_or_conflicting_component"] += 1
                exclusions[source][r["instance_id"]] = "protected_or_conflicting_component"
            else:
                assigned[next(iter(roles[group]))].append(r)
        panel = {r["instance_id"]: reference(r["evidence_path"]) for r in assigned["validation"]}
        panels[source] = list(panel.values())
        for role in ("training", "validation"):
            seen_failure, seen_sequence = set(), set()
            accepted = []
            for r in assigned[role]:
                if r["failure_physical_hash"] in seen_failure or r["sequence_exact"] in seen_sequence:
                    reasons["duplicate_" + role] += 1
                    exclusions[source][r["instance_id"]] = "duplicate_" + role + "_supervision"
                    continue
                seen_failure.add(r["failure_physical_hash"])
                seen_sequence.add(r["sequence_exact"])
                accepted.append(r)
            strata = defaultdict(list)
            for r in accepted:
                strata[(r.get("repetition", "archived"), r["action"], tuple(r["context"]))].append(r)
            stats[source + "/" + role] = dict(roots=len({r["root_id"] for r in accepted}), instances=len(accepted),
                coverage=[dict(repeat=key[0], action=key[1], context=list(key[2]), sequences=len(items),
                               roots=len({r["root_id"] for r in items})) for key, items in strata.items()])
            path = MATERIALS / source / f"{role}.json"
            save_once(path, [reference(r["evidence_path"]) for r in accepted])
            admissions[source + "/" + role] = reference(path)
        stats[source + "/exclusions"] = dict(reasons)
    save_once(MATERIALS / "dangerous_panels.json", panels)
    save_once(MATERIALS / "exclusions.json", exclusions)
    keep = []
    for index, r in enumerate(keep_report["keep"]):
        root, identity = r["record"]["root_sample_id"], r["record"]["instance_hash"]
        if root in fresh["root"] or identity in fresh["instance_id"]:
            raise ValueError("Final and keep identities intersect")
        if root not in all_roots and "root:" + root not in protected and "instance:" + identity not in protected:
            keep.append(index)
    save_once(MATERIALS / "keep_indices.json", keep)
    save_once(MATERIALS / "split.json", dict(banks=admissions, summary=stats,
              keep_indices=reference(MATERIALS / "keep_indices.json"), keep_source=reference(
                  PRIOR / "full_budget_materials/successful_keep.json"),
              keep_after=len(keep), keep_before=len(keep_report["keep"]), early_qualification=early_index["outcomes"],
              early_ordered_groups=order, connected_roots=dict(roots_to_component=groups),
              qualification_before_dedup=True))


def inspect_keep_entry(entry):
    rec = entry["record"]
    instance = GeneratedInstance.load(entry["instance_path"])
    if (rec["instance_hash"] != instance.instance_hash or instance.root_sample_id != rec["root_sample_id"]
            or file_hash(entry["instance_path"]) != entry["instance_sha256"]
            or file_hash(entry["trajectory"]) != entry["trajectory_sha256"]
            or not entry["traffic_qualification"]["qualified"] or rec["safety_failure"] or rec["stalled"]
            or instance.purpose in {"final_test", "development"}
            or (instance.source_kind == "empirical_natural" and instance.source_metadata["source_split"] not in {"train", "val"})):
        raise ValueError("Successful keep evidence changed")
    with np.load(resolve_artifact_path(entry["trajectory"])) as data:
        states = data["states"]
        speed = np.linalg.norm(states[:len(states) - 3:5, 0, 2:4].astype(np.float64), axis=1)
        if not np.isfinite(speed).all() or not len(speed):
            raise ValueError("Invalid observed speeds in keep trace")
        return dict(n=len(speed), total=float(speed.sum()), squares=float(speed @ speed),
                    instance=instance.instance_hash, parent=instance.parent_id, root=instance.root_sample_id,
                    exogenous=array_hash(instance.event.exogenous_state.as_dict(), {}),
                    context=traffic_context(instance.event, states[0]), domain=instance.source_kind)


def inventory_keep():
    ref = read(ARCHIVE / "repair_protocol.json")["keep"]
    bank = read(ref["path"])
    if file_hash(ref["path"]) != ref["sha256"] or any(
            row["policy_sha256"] != bank["policy_sha256"] for row in bank["keep"]):
        raise ValueError("Keep provenance changed")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(inspect_keep_entry, bank["keep"], chunksize=16))
    save_once(MATERIALS / "keep_inventory.json", dict(source=ref, rows=rows))


def fit_keep_speed():
    rows = read(MATERIALS / "keep_inventory.json")["rows"]
    indices = read(MATERIALS / "keep_indices.json")
    selected = [rows[i] for i in indices]
    n = sum(r["n"] for r in selected)
    mean = math.fsum(r["total"] for r in selected) / n
    std = math.sqrt(math.fsum(r["squares"] for r in selected) / n - mean ** 2)

    def coverage(group):
        return dict(roots=len({r["root"] for r in group}), instances=len(group),
                    contexts=dict(Counter(tag for r in group for tag in r["context"])),
                    domains=dict(Counter(r["domain"] for r in group)))

    final = read(OUTPUT / "cohorts/sealed.json")["purpose_manifests"]["final_test"]
    identities = [r for ref in final.values() for r in read(ref["path"])]
    exo = {r["exogenous_sha256"] for r in identities}
    ids = {r["instance_id"] for r in identities}
    if any(r["exogenous"] in exo or r["parent"] in ids for r in rows):
        raise ValueError("Keep and final inputs share exogenous realization or parent")
    save_once(MATERIALS / "keep_speed.json", dict(mean=mean, std=std, observations=n,
              before=coverage(rows), after=coverage(selected), selection=reference(MATERIALS / "keep_indices.json")))


if __name__ == "__main__":
    audit_archives()
    if (MATERIALS / "early_qualification.json").exists() and (OUTPUT / "cohorts/sealed.json").exists():
        assemble()
        inventory_keep()
        fit_keep_speed()
