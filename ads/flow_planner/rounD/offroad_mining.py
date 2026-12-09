"""Mine clean, narrowed-road interactions and verify paired training decisions under a physical budget."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely

from ads.common.instances import file_hash, json_hash
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.conditional_repair import REPAIRED, load_policy
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS
from ads.flow_planner.rounD.offroad_diagnosis import diagnose_arm
from ads.flow_planner.rounD.offroad_panel import EXPERIMENT, STORE, new_registry, reserve
from ads.flow_planner.rounD.offroad_replay import RecordingTracker, plan_arrays
from ads.flow_planner.rounD.offroad_witness import verify_response
from ads.flow_planner.rounD.planner import rollout_policy
from ads.flow_planner.rounD.rollout import clean_before, rollout_arrays
from ads.flow_planner.rounD.root_pool import scene_file
from ads.flow_planner.rounD.search_roots import previews
from ads.search.terminal_operator_allocation import OperatorAllocation
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED
from process_dataset.src.geometry import corners
from tools.artifact_paths import read_artifact_json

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
    from ads.flow_planner.rounD.offroad_admission_audit import separation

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
    run()
