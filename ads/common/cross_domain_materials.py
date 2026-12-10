"""Seal mutually isolated domain correction, retention and development materials."""

import argparse
from collections import Counter, defaultdict, deque
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common import policy_directory
from ads.common.cross_domain_admission import exogenous_digest, root_digest
from ads.common.cross_domain_search import features, save_labels
from ads.common.lanelet_planner import published_policy, rollout
from ads.common.lanelet_witness import execution_labels, verified_world
from ads.flow_planner.rounD.training_batches import NATIVE_MANIFEST
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import Control
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD


def load_panel(observations, panel, kind):
    panel = resolve_artifact_path(panel, base=PROJECT_ROOT)
    receipt = json.loads((panel / f"{kind}.json").read_text())
    instances, traces = panel / f"{kind}_instances.json", panel / f"{kind}_references.npz"
    if (not receipt["passed"] or receipt["dataset"] != observations.dataset or receipt["ego_policy_executions"] != 0
            or receipt["instances_sha256"] != sha256(instances) or receipt["references_sha256"] != sha256(traces)):
        raise ValueError(f"Invalid or executed {kind} qualification at {panel}")
    items = json.loads(instances.read_text())
    with np.load(traces, allow_pickle=False) as frames:
        data = frames["references"]
    for record, ref in zip(items, data, strict=True):
        ref_seed = record["reference_seed"]
        raw = record["scene"]
        topo = raw["topology"]
        scene = restore_scene(observations.graph_for_topology(topo), raw)
        metadata = {**record, "instance_id": record["exogenous_sha256"],
                    "root_sha256": root_digest(raw), "exogenous_sha256": exogenous_digest(ref_seed),
                    "site_id": scene.graph.spec.site, "variant": scene.graph.spec.variant,
                    "source": kind, "eligible": True}
        yield metadata, scene, ref[:len(scene.route_keys)], None


def identities(entries):
    rows = [{key: meta[key] for key in ("instance_id", "root_sha256", "exogenous_sha256", "source")}
            for meta, *_ in entries]
    for key in ("root_sha256", "exogenous_sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"A generated panel repeats {key}")
    return rows


def seal_file(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def disjoint(first, second):
    for key in ("root_sha256", "exogenous_sha256"):
        if {entry[key] for entry in first}.intersection(entry[key] for entry in second):
            raise ValueError(f"Retained panels repeat {key}")


def search_materials(search):
    gate = search / "stage_3_2_gate.json"
    receipt = json.loads(gate.read_text())
    if receipt["status"] != "pass":
        raise ValueError("Search has not passed matched-budget admission")
    material, history, seen = [], [], set()
    for name, expected in receipt["evidence_sha256"].items():
        path = resolve_artifact_path(name, base=PROJECT_ROOT)
        if sha256(path) != expected:
            raise ValueError(f"Search evidence changed at {path}")
        if path.suffix != ".csv":
            continue
        rows = pd.read_csv(path)
        history.extend(rows[["root_sha256", "exogenous_sha256"]].dropna().to_dict("records"))
        for outcome in rows.loc[rows.qualified].itertuples(index=False):
            if outcome.outcome_sha256 in seen:
                continue
            seen.add(outcome.outcome_sha256)
            where = resolve_artifact_path(outcome.material, base=PROJECT_ROOT)
            source = where / "labels.npz"
            item = {"instance_id": outcome.instance_id, "root_sha256": outcome.root_sha256,
                    "exogenous_sha256": outcome.exogenous_sha256, "group": outcome.witness_family,
                    "site_id": int(outcome.site_id), "closed_loop_verified": True, "path": str(source),
                    "sha256": sha256(source), "outcome_sha256": outcome.outcome_sha256, "maneuver": outcome.maneuver}
            if "repair_bucket" in rows:
                expected = "offroad" if outcome.offroad and not outcome.collision else outcome.witness_family
                if outcome.repair_bucket != expected:
                    raise ValueError("A qualified failure's correction bucket disagrees with the observed endpoint")
                item.update(group=expected, witness_family=outcome.witness_family)
            material.append(item)
    return material, history


def cap_corrections(cases, capacity=1000, *, balance_offroad=False):
    if balance_offroad:
        collision = [row for row in cases if row["group"] != "offroad"]
        offroad = [row for row in cases if row["group"] == "offroad"]
        quota = min(capacity // 5, len(collision) // 4, len(offroad))
        return [*cap_corrections(collision, capacity - quota), *cap_corrections(offroad, quota)]
    if len(cases) <= capacity:
        return cases
    groups = defaultdict(deque)
    for case in sorted(cases, key=lambda row: row["outcome_sha256"]):
        groups[case["site_id"], case["group"], case["maneuver"]].append(case)
    pending = deque(groups[key] for key in sorted(groups))
    selected = []
    while len(selected) < capacity:
        samples = pending.popleft()
        selected.append(samples.popleft())
        if samples:
            pending.append(samples)
    return selected


def qualification_history(run):
    """Reserve prior generated roots even when no ADS used the qualified case."""
    tables, digests = [], {}
    directories = (run / "qualification", run.parent / "traffic_world/qualification", run.parent / "traffic_world_relational/qualification")
    for directory in dict.fromkeys(directories):
        for path in sorted(directory.glob("*/*_instances.json")):
            receipt = path.with_name(path.name.removesuffix("_instances.json") + ".json")
            if not receipt.is_file():
                continue
            digest = sha256(path)
            if json.loads(receipt.read_text())["instances_sha256"] != digest:
                raise ValueError(f"Past qualification identities changed at {path}")
            for row in json.loads(path.read_text()):
                tables.append({"root_sha256": root_digest(row["scene"]),
                               "exogenous_sha256": exogenous_digest(row["reference_seed"])})
            digests[str(path)] = digest
    return tables, digests


def prepare(dataset, run, development_panel, keep_panel, gate_panel, device):
    observations = Observations(dataset, run)
    revised = observations.split.get("revised_geometry", False)
    output = policy_directory(run) / "repair"
    output.mkdir(parents=True, exist_ok=True)
    policy_run = output.parent
    deployment_path = policy_run / "gate_a/deployment.json"
    official = json.loads(deployment_path.read_text())
    if official["status"] != "pass":
        raise ValueError("A frozen official planner is required")
    development = list(chain.from_iterable(load_panel(observations, development_panel, group) for group in ("tail", "natural")))
    keep = list(load_panel(observations, keep_panel, "natural"))
    gate = list(chain.from_iterable(load_panel(observations, gate_panel, group) for group in ("tail", "natural")))
    correction, generated_history = search_materials(policy_run / "search")
    original_corrections = len(correction)
    correction = cap_corrections(correction, balance_offroad=revised)
    earlier_qualification, qualification_hashes = qualification_history(run)
    if revised:
        archive = run.parent / "policy_repair/repair/historical_exclusions.json"
        earlier_qualification.extend(json.loads(archive.read_text())["identities"])
        qualification_hashes[str(archive)] = sha256(archive)
    dev_rows, keep_rows, gate_rows = (identities(p) for p in (development, keep, gate))
    disjoint(dev_rows, generated_history + keep_rows + gate_rows)
    disjoint(keep_rows, generated_history + gate_rows)
    if any(sum(row["source"] == kind for row in dev_rows) < 256 for kind in ("tail", "natural")):
        raise ValueError("Development needs at least 256 fresh cases per generated layer")
    dev_path = output / "development.json"
    seal_file(dev_path, {"dataset": dataset, "identities": dev_rows, "qualification": str(development_panel),
                         "preseal_policy_executions": 0})
    response = json.loads((run / "world_assets/causal_response_frozen.json").read_text())
    assets = load_train_assets(run, response["thresholds"], Control(**response["control"]))
    policy, tracker, _ = published_policy(official["algorithm"], device,
                                         native_lqr=official.get("tracker") == "NativeTracker")
    enrolled = output / "keep"
    enrolled.mkdir(exist_ok=False)
    retained = []
    for start in range(0, len(keep), 24):
        entries = keep[start:start + 24]
        capture = [[] for _ in entries]
        def log(index, frame, data, plan, _):
            capture[index].append((frame, data, plan))
        worlds = rollout(entries, assets, policy, tracker, mode="training", capture=log)
        for entry, world, sampled in zip(entries, worlds, capture, strict=True):
            if not verified_world(world):
                continue
            vals = execution_labels(world, sampled)
            case = entry[0]
            path = enrolled / f"{case['instance_id']}.npz"
            save_labels(path, vals)
            characterization = features(case, world)
            retained.append({key: case[key] for key in ("instance_id", "root_sha256", "exogenous_sha256")}
                            | {"group": "keep", "closed_loop_verified": True, "path": str(path), "sha256": sha256(path),
                               "maneuver": characterization["maneuver"]})
        print(f"{dataset} official natural keep {start + len(entries)}/{len(keep)}", flush=True)
    material = correction + retained
    mixed = Counter(row["group"] for row in material)
    if not {"keep", "yield", "clear"}.issubset(mixed) or not set(mixed).issubset({"keep", "yield", "clear", "offroad"}):
        raise ValueError("Frozen correction and natural keep coverage is incomplete")
    seal_file(output / "materials.json", {"dataset": dataset, "cases": material, "counts": dict(mixed),
              "verified_correction_pool": original_corrections, "selected_corrections": len(correction),
              "training_material_already_verified": True, "road_conflict_forecast": None,
              "development_manifest_sha256": sha256(dev_path), "native_manifest_sha256": sha256(NATIVE_MANIFEST),
              "deployment_sha256": sha256(deployment_path), "search_sha256": sha256(policy_run / "search/stage_3_2_gate.json")})
    seal_file(output / "historical_exclusions.json", {"dataset": dataset,
              "earlier_qualification_sha256": qualification_hashes,
              "identities": [{k: r[k] for k in ("root_sha256", "exogenous_sha256")}
                             for r in (*generated_history, *dev_rows, *keep_rows, *gate_rows, *earlier_qualification)]})


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--device", default="cuda")
    for name in ("development-panel", "keep-panel", "gate-panel"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    prepare(dataset, domain_run(dataset, args.run), args.development_panel, args.keep_panel, args.gate_panel, args.device)
