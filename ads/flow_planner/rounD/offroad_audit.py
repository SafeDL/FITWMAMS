"""rounD off-road panel, admission separation, batch source, material gate, and suffix audits."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ads.common.instances import file_hash, json_hash
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT, OUTPUT, ROOT, TRAINING
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_panel import ALLOCATION, PANEL, verify_world
from ads.flow_planner.rounD.independent_reservations import build, IDENTITY_FIELDS
from ads.flow_planner.rounD.joint_sequence_refit import BATCHES, PROTOCOL
from ads.flow_planner.rounD.planner import DECISION_FRAMES
from ads.flow_planner.rounD.root_pool import decode, draw_latents, scene_file
from ads.flow_planner.rounD.search_roots import previews
from ads.flow_planner.rounD.training_batches import NATIVE, NATIVE_MANIFEST
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json, read_experiment_json


# --- offroad_panel.py: Generate fresh, ADS-independent rounD instances and reserve all sampled identities. ---

EXPERIMENT = OUTPUT / "offroad_repair"
STORE = INDEPENDENT.parent / "offroad_repair/execution"
COHORTS = ("tail", "natural")
DRAW_SIZE = 48
BLOCK = 24
MECHANISM_SIZE = 512


def reserve(registry, row):
    for kind, field in IDENTITY_FIELDS.items():
        if row.get(field):
            registry[kind].add(row[field])


def historical_registry():
    registry, _ = build()
    panel = read_artifact_json(PANEL)
    for name in panel["blocks_sha256"]:
        block = INDEPENDENT / "admission" / Path(name).parent.name / Path(name).name
        if file_hash(block) != panel["blocks_sha256"][name]:
            raise ValueError(f"Historical admission block changed: {block}")
        ledger = block.with_suffix(".csv")
        if file_hash(ledger) != read_artifact_json(block)["sha256"]:
            raise ValueError(f"Historical admission ledger changed: {ledger}")
        with ledger.open(newline="") as file:
            for row in csv.DictReader(file):
                reserve(registry, row)
    for case in panel["recorded"]:
        reserve(registry, dict(case, root_id=case["instance_id"], reference_identity=case["instance_id"]))
    return registry


def new_registry():
    registry = historical_registry()
    for path in sorted(EXPERIMENT.glob("*/admission/*/*.json")):
        for row in read_artifact_json(path)["attempts"]:
            reserve(registry, row)
    return registry


def admission_block(phase, source, offset, count, sampler, model, pool, control, decoder, registry):
    folder = EXPERIMENT / phase / "admission" / source
    ledger = folder / f"roots-{offset:05d}.json"
    if ledger.exists():
        old = read_artifact_json(ledger)
        if len(old["cases"]) != count or old["seed"] != named_stream(
            SEED, "offroad_repair", phase, source, offset
        ):
            raise ValueError(f"Unexpected existing root block: {ledger}")
        return old["cases"]
    seed = named_stream(SEED, "offroad_repair", phase, source, offset)
    rng = np.random.default_rng(seed)
    scenes_dir = STORE / phase / "scenes" / source
    scenes_dir.mkdir(exist_ok=True, parents=True)
    cases, attempts = [], []
    while len(cases) < count:
        draws = sampler.draw(DRAW_SIZE, rng)
        jobs, rows = [], []
        for i, (raw, scene) in enumerate(draws, len(attempts)):
            ref_id = f"offroad_repair/{phase}/{source}/{offset}/{i}"
            key = physical_key(raw if scene is None else scene)
            root = json_hash(["offroad_repair", phase, source, key, ref_id])
            row = dict(
                root_id=root,
                physical_key=key,
                reference_identity=ref_id,
                draw=i,
                selected=False,
                reason="initial_projection",
                physical_steps=0,
            )
            if any(row[field] in registry[kind] for kind, field in IDENTITY_FIELDS.items()):
                row["reason"] = "duplicate_identity"
            elif scene is not None:
                jobs.append((row, scene))
            rows.append(row)
            reserve(registry, row)
        checks = previews([(r["reference_identity"], s) for r, s in jobs], model, pool, control, decoder)
        for (row, scene), (reference, checked) in zip(jobs, checks, strict=True):
            row.update(physical_steps=checked["physical_steps"], reason=";".join(checked["reasons"]))
            if checked["qualified"] and len(cases) < count:
                item = {field: row[field] for field in IDENTITY_FIELDS.values()}
                item.update(
                    source=source,
                    instance_id=row["root_id"],
                    exogenous_reference_id=row["reference_identity"],
                )
                cases.append(scene_file(item, scene, reference, scenes_dir))
                row["selected"] = True
            elif checked["qualified"]:
                row["reason"] = "block_full"
        attempts.extend(rows)
    write_json(ledger, dict(seed=seed, cases=cases, attempts=attempts))
    print(phase, source, offset, len(cases), "admitted from", len(attempts), flush=True)
    return cases


def generate(phase, size, workers=10):
    verify_world(read_artifact_json(ALLOCATION))
    registry = new_registry()
    config = {
        "phase": phase,
        "seed": SEED,
        "cohorts": list(COHORTS),
        "size_per_cohort": size,
        "stream": "named_stream(SEED, offroad_repair, phase, cohort, block_start)",
        "draw_size": DRAW_SIZE,
        "admitted_per_block": BLOCK,
        "uses_ads_in_admission": False,
        "source_protocol_sha256": file_hash(ALLOCATION),
        "world_freeze": read_artifact_json(ALLOCATION)["world_freeze_sha256"],
    }
    path = EXPERIMENT / phase / "allocation.json"
    if path.exists() and read_artifact_json(path) != config:
        raise ValueError(f"Allocation differs from frozen configuration: {path}")
    write_json(path, config)
    control, _, _, decoder = configuration()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References("cuda")
        flows = {source: ScenarioSampler(source, graph(), "cuda") for source in COHORTS}
        for offset in range(0, size, BLOCK):
            for source in COHORTS:
                admission_block(
                    phase,
                    source,
                    offset,
                    min(BLOCK, size - offset),
                    flows[source],
                    model,
                    pool,
                    control,
                    decoder,
                    registry,
                )


# --- offroad_admission_audit.py: Reproduce archived admission decisions and audit separation of all allocated identities. ---

def parity():
    control, _, _, decoder = configuration()
    historical = OUTPUT / "search/observed_routes/shared_roots_admission.csv"
    expected_hash = read_artifact_json(historical.with_name("experiment.json"))["admission_sha256"]
    if file_hash(historical) != expected_hash:
        raise ValueError("Published search admission ledger differs from its receipt")
    with historical.open(newline="") as file:
        expected = list(csv.DictReader(file))[:24]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(int, range(6)))
        model = References("cuda")
        rng = np.random.default_rng(named_stream(SEED, "v3_observed_route_search_roots"))
        draws = decode(ScenarioSampler("tail", graph(), "cuda"), [draw_latents(rng) for _ in expected])
        for row, (_, scene) in zip(expected, draws, strict=True):
            if (physical_key(scene) if scene is not None else "") != row["physical_key"]:
                raise ValueError(f"Historical physical key differs: {row['reference_identity']}")
        recovered = [
            (row["reference_identity"], scene)
            for row, (_, scene) in zip(expected, draws, strict=True)
            if scene is not None
        ]
        checks = iter(previews(recovered, model, pool, control, decoder))
        for row, (_, scene) in zip(expected, draws, strict=True):
            checked = (
                next(checks)[1]
                if scene is not None
                else {"reasons": ["projection_or_reserved"], "qualified": False, "physical_steps": 0}
            )
            if (
                ";".join(checked["reasons"]) != row["reason"]
                or checked["physical_steps"] != int(row["qualification_steps"])
                or checked["qualified"] != (row["selected"] == "True")
            ):
                raise ValueError(f"Replayed admission differs: {row['reference_identity']}")
            rows.append(dict(source="published_search", **row))
        for source in COHORTS:
            allocation = read_artifact_json(INDEPENDENT / "sealed_panels.json")["cohorts"][source]
            cases = [allocation[i] for i in range(0, len(allocation), 500)]
            entries = [load_entry(case) for case in cases]
            keys = [(case["reference_identity"], scene) for case, scene, _ in entries]
            for case, (_, check) in zip(cases, previews(keys, model, pool, control, decoder), strict=True):
                if not check["qualified"] or check["physical_steps"] != 149:
                    raise ValueError(f"Independent acceptance changed: {case['reference_identity']}")
                rows.append(
                    dict(
                        source=f"published_final_{source}",
                        reference_identity=case["reference_identity"],
                        physical_key=case["physical_key"],
                        selected="True",
                        reason="",
                        qualification_steps=149,
                    )
                )
    return rows


def separation(phase=None):
    history = historical_registry()
    registry = {k: set() for k in IDENTITY_FIELDS}
    counts, collisions = {}, []
    scope = phase if phase is not None else "*"
    for path in sorted(EXPERIMENT.glob(f"{scope}/admission/*/*.json")):
        pool, _, group, _ = path.relative_to(EXPERIMENT).parts
        block = read_artifact_json(path)
        stats = counts.setdefault(f"{pool}/{group}", {"admitted": 0, "attempts": 0, "physical_steps": 0})
        selected = [r for r in block["attempts"] if r["selected"]]
        for kind, field in IDENTITY_FIELDS.items():
            if [r[field] for r in selected] != [c[field] for c in block["cases"]]:
                raise ValueError(f"Seal differs from selected rows: {path}")
        stats["admitted"] += len(selected)
        stats["attempts"] += len(block["attempts"])
        for row in block["attempts"]:
            stats["physical_steps"] += row["physical_steps"]
            for kind, field in IDENTITY_FIELDS.items():
                value = row[field]
                if value in history[kind] or value in registry[kind]:
                    collisions.append(dict(phase=pool, kind=kind, id=value, selected=row["selected"]))
                registry[kind].add(value)
    if any(r["selected"] for r in collisions):
        raise ValueError("Selected root overlaps a prior exposed identity")
    return {
        "historical_reserved": {k: len(v) for k, v in history.items()},
        "allocation": counts,
        "repeated_candidates": collisions,
        "new_distinct": {k: len(v) for k, v in registry.items()},
    }


# --- offroad_batch_sources.py: Verify the recording permissions and scene identities behind the shared continuation batches. ---

SUPPLEMENT = EXPERIMENT / "historical_training_identities.csv"
AUDIT = EXPERIMENT / "batch_source_audit.json"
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


def audit_batch_sources():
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


# --- offroad_material_gate.py: Verify the frozen evidence for stopping at the training-root coverage gate. ---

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


def audit_material_gate():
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


# --- offroad_suffix_audit.py: Audit nonzero-prefix safe alternatives on the read-only historical and development cases. ---

DEST = OUTPUT / "offroad_repair"
STORAGE = INDEPENDENT.parent / "offroad_repair/execution"


def historical():
    panel = read_artifact_json(INDEPENDENT / "sealed_panels.json")
    tasks = []
    for cohort, cases in {**panel["cohorts"], "recorded": panel["recorded"]}.items():
        before, after = [
            pd.read_csv(INDEPENDENT / f"{arm}_{cohort}.csv").set_index("instance_id")
            for arm in ("Official", "Tail-Repaired")
        ]
        if not before.index.equals(after.index):
            raise ValueError("Historical arms have different instances")
        by_id = {row["instance_id"]: row for row in cases}
        for identity in after.index[after.offroad & ~before.violation]:
            row, case = after.loc[identity], by_id[identity]
            trace = ROOT / row.trace
            if file_hash(trace) != row.trace_sha256:
                raise ValueError(f"Historical trace changed for {identity}")
            tasks.append((dict(case, root_id=case.get("root_id", identity)), trace))
    if len(tasks) != 109:
        raise ValueError("Historical offroad transition count changed")
    return tasks


def run_one(task):
    pool, case, trace = task
    dest = STORAGE / pool / "suffixes"
    from ads.flow_planner.rounD.offroad_mining import verify_response

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (case["instance_id"] + ".json")
    recorded = pool == "historical" and case["source"] == "recorded"
    cached = json.loads(path.read_text()) if path.exists() else None
    if cached and (not recorded or cached.get("prehistory") == "route_generated_blas32"):
        row = cached
        if (
            row["trace_sha256"] != file_hash(trace)
            or row["verified"]
            and file_hash(Path(row["witness"])) != row["witness_sha256"]
        ):
            raise ValueError("Cached suffix audit does not match its source")
        return row
    with threadpool_limits(32 if recorded else 1, user_api="blas"):
        row = verify_response(
            case, trace, dest, budget=12 * 2 * 149 * 4, compare_responses=False, generated_history=recorded
        )
    if recorded:
        row["prehistory"] = "route_generated_blas32"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2) + "\n")
    temp.replace(path)
    return row


def run(pool, tasks, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(run_one, ((pool, case, trace) for case, trace in tasks)))
    rows = [{k: v for k, v in row.items() if k not in ("trials", "decisions")} for row in results]
    path = DEST / pool / "same_prefix_outcomes.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{pool} paired alternatives: {sum(r['verified'] for r in results)} / {len(results)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("panel")
    sub.add_parser("admission")
    sub.add_parser("batch-sources")
    sub.add_parser("material-gate")
    suffix_p = sub.add_parser("suffix-audit")
    suffix_p.add_argument("--workers", type=int, default=6)
    suffix_p.add_argument("--development", type=Path, help="JSON list of development case and trace records")
    args = parser.parse_args()
    if args.command == "panel":
        generate("development", MECHANISM_SIZE)
    elif args.command == "admission":
        parity()
        separation()
    elif args.command == "batch-sources":
        audit_batch_sources()
    elif args.command == "material-gate":
        audit_material_gate()
    elif args.command == "suffix-audit":
        if args.development:
            run(
                "development",
                [(r, Path(r["trace"])) for r in json.loads(args.development.read_text())],
                args.workers,
            )
        else:
            run("historical", historical(), args.workers)
