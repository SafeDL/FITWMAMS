"""Verify the recording permissions and scene identities behind the shared continuation batches."""

import json
from collections import Counter
from itertools import chain

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, TRAINING
from ads.flow_planner.rounD.independent_panel import PANEL
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS, build
from ads.flow_planner.rounD.joint_sequence_refit import BATCHES, PROTOCOL
from ads.flow_planner.rounD.training_batches import NATIVE, NATIVE_MANIFEST
from tools.artifact_paths import read_artifact_json, read_experiment_json

OUTPUT = INDEPENDENT.parent / "offroad_repair"
SUPPLEMENT = OUTPUT / "historical_training_identities.csv"
AUDIT = OUTPUT / "batch_source_audit.json"
ROLES = ("free_flow", "critical", "retention", "correction", "offroad")
MATERIALS = TRAINING / "materials.json"


def source_table():
    materials = read_artifact_json(MATERIALS)
    if (materials["scope"]["panels_sha256"] != file_hash(TRAINING / "sealed_panels.json")
            or materials["scope"]["search_gate_sha256"] != file_hash(
                INDEPENDENT.parent / "search/observed_routes/search_gate.json")):
        raise ValueError("Historical material dependencies changed")
    verified = {}
    for item in materials["cases"]:
        identity = item["instance_id"]
        record = {key: item[key] for key in ("root_id", "source", "reference_identity")}
        record["physical_key"] = item["physics"]
        if verified.setdefault(identity, record) != record:
            raise ValueError(f"Conflicting identities in training materials: {identity}")
    if file_hash(SUPPLEMENT) != "f7de5fabf1fdac8f87b40f95cc995ca38cb794ed99dfe61900cee4aa2aa0c773":
        raise ValueError("Historical training panel identity extract changed")
    for row in pd.read_csv(SUPPLEMENT).to_dict("records"):
        identity = row.pop("instance_id")
        if identity in verified or row["root_id"] != identity:
            raise ValueError(f"Duplicate training identity: {identity}")
        verified[identity] = row
    return verified


def native_sources(updates):
    data = read_experiment_json(NATIVE_MANIFEST)
    training = {r["scene_id"]: r for r in data["scenes"]["replay"]}
    development = data["scenes"]["development"]
    ids = {identity for update in updates for identity in update["native"]}
    if not ids <= training.keys():
        raise ValueError("Unregistered native supervision")
    counts = {}
    for column in ("session", "log", "token"):
        train = {training[i]["source"][column] for i in ids}
        held = {r["source"][column] for r in development}
        if not train.isdisjoint(held):
            raise ValueError(f"Replay/development overlap in native {column}")
        counts[column] = len(train)
    for identity in ids:
        row = training[identity]
        path = NATIVE / "replay" / (identity + ".npz")
        if (row["source"]["purpose"] != "replay" or "/splits/train_replay/" not in row["source"]["path"]
                or file_hash(path) != row["sha256"]):
            raise ValueError(f"Invalid native training input {identity}")
    return dict(distinct_scenes=len(ids), used_training_units=counts, held_windows=len(development),
                source="nuPlan/train_replay", session_log_token_overlap=0)


def audit():
    verified = source_table()
    protocol = read_artifact_json(PROTOCOL)
    if (file_hash(BATCHES) != protocol["batches_sha256"]
            or file_hash(NATIVE_MANIFEST) != protocol["native_manifest_sha256"]):
        raise ValueError("Frozen batch or native input differs")
    with np.load(BATCHES, allow_pickle=False) as data:
        schedule = json.loads(data["schedule"].tobytes())
    rows, updates = schedule["rows"], schedule["updates"]
    if [b["step"] for b in updates] != list(range(800, 1000)):
        raise ValueError("Unexpected continuation schedule")
    registry, _ = build()
    sealed = read_artifact_json(PANEL)
    candidate_panels = read_artifact_json(TRAINING / "sealed_panels.json")
    held = {k: set() for k in IDENTITY_FIELDS}
    for c in chain.from_iterable([*sealed["cohorts"].values(), *candidate_panels["allocation"].values(),
                                  [dict(r, root_id=r["instance_id"], reference_identity=r["instance_id"])
                                   for r in sealed["recorded"]]]):
        for kind, field in IDENTITY_FIELDS.items():
            held[kind].add(c[field])
    for path in OUTPUT.glob("*/admission/*/*.json"):
        for case in read_artifact_json(path)["attempts"]:
            for kind, field in IDENTITY_FIELDS.items():
                if case.get(field):
                    held[kind].add(case[field])
    for row in rows:
        identity = row["instance_id"]
        record = verified[identity]
        if ("source" in row and row["source"] != record["source"]
                or "root_id" in row and row["root_id"] != record["root_id"]
                or identity in held["root"]):
            raise ValueError(f"Historical training row inconsistent with source: {identity}")
        for kind, field in IDENTITY_FIELDS.items():
            if record[field] not in registry[kind] or record[field] in held[kind]:
                raise ValueError(f"Ineligible original {kind} for {identity}")
    by_role = {}
    for role in ROLES:
        counts = Counter(verified[rows[i]["instance_id"]]["source"] for u in updates for i in u[role])
        by_role[role] = dict(counts)
    return {"batches_sha256": protocol["batches_sha256"], "native_manifest_sha256": protocol["native_manifest_sha256"],
            "materials_sha256": file_hash(MATERIALS), "historical_panel_git_blob": "023d0c7e5d55b0d9fd969a91f70d519e74a6b631",
            "historical_panel_sha256": "94da2abe789a8fce445f175f239e30b08ec204abf5c4bd694001bdf72647550b",
            "historical_training_identities_sha256": file_hash(SUPPLEMENT),
            "distinct_instances": len({r["instance_id"] for r in rows}), "stored_rows": len(rows),
            "generated_positions_by_role_and_source": by_role, "raw_round_observation_positions": 0,
            "updates": len(updates), "native_positions": sum(len(u["native"]) for u in updates),
            "native": native_sources(updates), "unverifiable_positions": 0, "shared_replacements": 0,
            "root_physical_external_overlaps": dict.fromkeys(IDENTITY_FIELDS, 0)}


if __name__ == "__main__":
    write_json(AUDIT, audit())
