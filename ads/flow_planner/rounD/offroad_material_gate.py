"""Verify the frozen evidence for stopping at the training-root coverage gate."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.flow_planner.rounD.experiment_paths import OUTPUT, TRAINING
from ads.flow_planner.rounD.offroad_admission_audit import separation
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.planner import DECISION_FRAMES
from tools.artifact_paths import read_artifact_json

EXPERIMENT = OUTPUT / "offroad_repair"
MINING = EXPERIMENT / "mining"


def original_pair_counts():
    archive = TRAINING / "joint_sequence_refit/training_batches.npz"
    protocol = read_artifact_json(archive.with_name("training_protocol.json"))
    if file_hash(archive) != protocol["batches_sha256"]:
        raise ValueError("Frozen original batch schedule changed")
    with np.load(archive) as arrays:
        raw = json.loads(arrays["schedule"].tobytes())
    counts = Counter()
    for batch in raw["updates"]:
        rows = [raw["rows"][i] for i in batch["correction"]]
        for row, owner in zip(rows, batch["owners"], strict=True):
            if "begin_frame" not in row or row["frame_id"] != row["begin_frame"] or row["branch"] != owner:
                continue
            partners = sum(
                other["instance_id"] == row["instance_id"]
                and other.get("begin_frame") == row["begin_frame"]
                and other.get("recipe") == row.get("recipe")
                and other.get("branch") == owner
                and other["frame_id"] == row["frame_id"] + DECISION_FRAMES
                and other_owner == owner
                for other, other_owner in zip(rows, batch["owners"], strict=True)
            )
            if partners == 1:
                counts[f"{row['source']}_{owner}"] += 1
    return dict(counts)


def verify_pair(case, row, slots):
    w = row["witness"]
    load_entry(case)
    if (
        w["source"] != case["source"]
        or w["root_id"] != case["root_id"]
        or w["instance_id"] != case["instance_id"]
        or w["trace_sha256"] != row["trace_sha256"]
    ):
        raise ValueError("Witness and source identities differ")
    for field in ("witness", "labels"):
        if file_hash(Path(w[field])) != w[field + "_sha256"]:
            raise ValueError(f"Changed {field} evidence for {w['root_id']}")
    start = w["start"]
    second = start + DECISION_FRAMES
    with np.load(w["labels"]) as labels, np.load(w["witness"]) as safe, np.load(row["trace"]) as failed:
        if (
            start <= 0
            or not np.array_equal(labels["frames"][:2], [start, second])
            or not labels["valid"][:2, 1].all()
            or len(safe["commands"]) < second + DECISION_FRAMES
            or str(labels["identity"]) != case["instance_id"]
        ):
            raise ValueError("Incomplete two-decision witness")
        for field in ("trace", "present", "commands"):
            end = start if field == "commands" else start + 1
            if not np.array_equal(safe[field][:end], failed[field][:end]):
                raise ValueError(f"Witness changed the executed {field} prefix")
        change = float(np.mean(safe["commands"][start:second, 0, 0] - failed["commands"][start:second, 0, 0]))
    owner = {"yield": 1, "pace": 2}.get(w["family"])
    direction = (owner == 1 and change < 0) or (owner == 2 and change > 0)
    matched = direction and slots.get(f"{w['source']}_{owner}", 0) > 0
    if (
        change != w["first_action_acceleration_change_mps2"]
        or direction != w["direction_supported"]
        or matched != w["source_branch_match"]
    ):
        raise ValueError("Observed direction or batch assignment differs from the frozen witness")


def audit():
    final = read_artifact_json(MINING / "collection.json")
    allocation = read_artifact_json(MINING / "allocation.json")
    totals = Counter()
    candidates, certified = [], set()
    slots = original_pair_counts()
    for block in sorted((MINING / "admission").glob("*/*.json")):
        data = read_artifact_json(block, relocate=True)
        cases = {r["root_id"]: r for r in data["cases"]}
        cost = 0
        for row in data["attempts"]:
            for key in ("physical_steps", "ads_steps", "witness_steps"):
                totals[key] += row[key]
                cost += row[key]
            if row["selected"] and row["ads_steps"] != row["actual"]["terminal_frame"]:
                raise ValueError("Charged policy rollout differs from physical endpoint")
            if "candidate" not in row:
                continue
            w = row.get("witness", {})
            trials = w.get("trials", [])
            if sum(t["trial_steps"] + t["verification_steps"] for t in trials) != row["witness_steps"]:
                raise ValueError("Trial and verification charges differ from the mining ledger")
            report = dict(
                source=data["source"],
                root_id=row["root_id"],
                **row["candidate"],
                hidden_input_check_frames=w.get("hidden_input_checks", 0),
                verified=w.get("verified", False),
                family=w.get("family"),
                source_branch_match=w.get("source_branch_match", False),
                direction_supported=w.get("direction_supported", False),
                progress_m=w.get("progress_m"),
                trials=len(trials),
                witness_steps=row["witness_steps"],
            )
            candidates.append(report)
            if w.get("verified"):
                for field in ("trace", "plans"):
                    if file_hash(Path(row[field])) != row[field + "_sha256"]:
                        raise ValueError("Mining inputs changed")
                if not (
                    w["prefix_exact"]
                    and w["full_horizon"] == 149
                    and w["hidden_input_checks"] >= 2
                    and w["decisions"][:2] == [w["start"], w["start"] + 5]
                ):
                    raise ValueError("Paired safe suffix lacks certification")
                verify_pair(cases[row["root_id"]], row, slots)
                if w["source_branch_match"]:
                    certified.add(w["root_id"])
        if cost != data["spent"]:
            raise ValueError(f"Unbalanced mining block {block}")
    if (
        sum(totals.values()) != final["physical_steps"]
        or final["physical_steps"] + final["unused_budget"] != allocation["budget_physical_steps"]
        or len(certified) != final["source_branch_supported_roots"]
    ):
        raise ValueError("Training cost or distinct-root count does not reconcile")
    if len(certified) >= 20:
        raise ValueError("Evidence does not support the frozen decision to stop before training")
    isolation = separation()
    if isolation != final["separate_identities"]:
        raise ValueError("Root, physical or exogenous allocations differ from the collection receipt")
    table = MINING / "candidate_witnesses.csv"
    calculated = pd.DataFrame(candidates).fillna(np.nan)
    pd.testing.assert_frame_equal(calculated, pd.read_csv(table), check_dtype=False)
    results = dict(
        decision="stop_at_material_gate",
        physical_cost=dict(totals),
        unused_steps=final["unused_budget"],
        distinct_candidate_roots=len(candidates),
        verified_safe_roots=sum(r["verified"] for r in candidates),
        eligible_roots=len(certified),
        required_distinct_roots=20,
        matched_positions=0,
        old_sequence_slots=slots,
        matched_sequences=[],
        per_root_sequences={},
        allocated_identities=isolation["new_distinct"],
        inputs={
            p.name: file_hash(p)
            for p in (
                table,
                MINING / "allocation.json",
                MINING / "collection.json",
                EXPERIMENT / "development/mechanism_gate.json",
            )
        },
    )
    if results != read_artifact_json(MINING / "material_gate.json"):
        raise ValueError("Recomputed training coverage differs from the frozen material gate")
    return results


if __name__ == "__main__":
    result = audit()
    print(result["decision"], result["eligible_roots"], result["physical_cost"])
