"""Audit inD paired search and export executed VectorPlanner supervision."""

import argparse
import ast
import hashlib
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.cross_domain_gate_a import assess_world
from ads.common.lanelet_planner import DECISION_FRAMES, seed_history
from ads.common.lanelet_witness import execution_labels, verified_world
from ads.common.new_ads_admission import world_assets
from ads.common.observations import to_local
from ads.vector_planner.inD.world import rollout
from ads.vector_planner.inD import data, isolation, model, panels, search
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import tangent
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import installed_artifact_references, resolve_artifact_path

MATERIALS = panels.REPAIR / "materials"
KEEP = panels.REPAIR / "keep"
TAIL_KEEP = panels.REPAIR / "tail_keep"
KEPT_ANCHORS = tuple(range(0, 121, 15))
SEARCH_REPEATS = range(3)
MIN_CASES, MIN_COLLISIONS = 500, 100
STEP_COLUMNS = ["ads_steps", "background_steps", "witness_steps"]
PAIR_COLUMNS = ["root_id", "instance_id", *isolation.KEYS, "eligible", "qualified", "outcome_sha256", *STEP_COLUMNS]


def select(table):
    unique = table[table.qualified.eq(True)].drop_duplicates("outcome_sha256")
    if unique.empty or unique.instance_id.duplicated().any():
        raise ValueError("No unique verified cases")
    rows = unique.to_dict("records")
    contacts = [r for r in rows if r["collision"]]
    road = [r for r in rows if not r["collision"]]

    def ordered(rows):
        groups = defaultdict(lambda: defaultdict(deque))
        for r in sorted(rows, key=lambda x: x["outcome_sha256"]):
            strata = (r["collision_mechanism"], r["collision_sector"], r["route_turn"], r["witness_kind"])
            groups[strata][r["root_id"]].append(r)
        active = deque([deque(g[k] for k in sorted(g)) for _, g in sorted(groups.items())])
        ordered_rows = []
        while active:
            roots = active.popleft()
            queue = roots.popleft()
            ordered_rows.append(queue.popleft())
            if queue:
                roots.append(queue)
            if roots:
                active.append(roots)
        return ordered_rows

    n = min(500, len(unique))
    n_contact = min(len(contacts), max(min(250, n), n - len(road)))
    return ordered(contacts)[:n_contact] + ordered(road)[: n - n_contact]


def audit_search():
    """Prove the exact charged budget, shared roots and isolation in all six arms."""
    from ads.vector_planner.inD import independent

    verification = search.ROOT / "verification.json"
    sealed = (independent.ROOT / "seal.json").is_file()
    if sealed:
        independent.open_seal()
        frozen = data.read(verification)
    historical = isolation.identity_sets(data.read(isolation.REGISTRY)["identities"])
    reservations = historical[0].copy(), historical[1].copy()
    for name in ("keep", "development"):
        for rows in panels.panel_rows(panels.REPAIR / name).values():
            panels.add_exclusions(rows, reservations)
    all_frames, ledgers, results = [], {}, []
    for repeat in SEARCH_REPEATS:
        shared = []
        for arm in ("adaptive", "uniform"):
            folder = search.ROOT / f"{arm}_{repeat}"
            path = folder / "outcomes.csv"
            table = pd.read_csv(path, low_memory=False)
            report_path = folder / f"report_{search.BUDGET}.json"
            report = data.read(report_path)
            if (report["charged_physical_steps"] != search.BUDGET or table.physical_steps.sum() != search.BUDGET
                    or not table[STEP_COLUMNS].sum(axis=1).eq(table.physical_steps).all()
                    or any(int(table[k].sum()) != report[k] for k in STEP_COLUMNS)
                    or table.fallback.fillna(0).ne(0).any()):
                raise ValueError(f"Mismatched frozen execution or physical cost in {folder.name}")
            digests = dict(ledger=sha256(path), report=sha256(report_path))
            if sealed:
                registered = frozen["ledgers"][folder.name]
                if any(registered[key] != digest for key, digest in digests.items()):
                    raise ValueError(f"Frozen ledger or report changed in {folder.name}")
                ledgers[folder.name] = registered
            else:
                protocol_path = folder / "protocol.json"
                protocol = data.read(protocol_path)
                if (protocol["method"] != arm or protocol["repetition"] != repeat
                        or protocol["base_decision_sha256"] != sha256(search.BASE)
                        or protocol["exclusions_sha256"] != sha256(isolation.REGISTRY)
                        or protocol["world_sha256"] != sha256(panels.WORLD_FREEZE)):
                    raise ValueError(f"Search inputs differ from the protocol in {folder.name}")
                ledgers[folder.name] = dict(**digests, protocol=sha256(protocol_path))
            executed = table.loc[table.physical_steps.gt(0)]
            for field, denied in zip(isolation.KEYS, reservations, strict=True):
                if executed[field].isna().any() or set(executed[field]) & denied:
                    raise ValueError(f"Executed {field} overlaps a reserved identity in {folder.name}")
            prefix = table.loc[table.operator.eq("shared"), PAIR_COLUMNS].reset_index(drop=True)
            if prefix.loc[prefix.eligible.eq(True), "root_id"].nunique() != search.INITIAL_ROOTS:
                raise ValueError(f"The shared prefix has the wrong cardinality in {folder.name}")
            shared.append(prefix)
            for row in table.loc[table.attempts.notna()].itertuples():
                measured = sum(a["steps"] + a["replay_steps"] for a in ast.literal_eval(row.attempts))
                if measured != row.witness_steps:
                    raise ValueError(f"Witness cost differs for {row.instance_id}")
            cases = table.loc[table.qualified.eq(True)]
            roots = cases.root_id.value_counts()
            if (not cases.outcome_sha256.is_unique or len(cases) != report["qualified_failures"]
                    or len(roots) != report["distinct_roots"] or not cases.world_valid_prefix.eq(True).all()):
                raise ValueError(f"Verified case ledger differs from {folder.name}")
            result = dict(repetition=repeat, arm=arm, verified_cases=len(cases),
                          collision_cases=int(cases.collision.eq(True).sum()),
                          offroad_cases=int(cases.offroad.eq(True).sum()), **report)
            results.append(result)
            if arm == "adaptive":
                all_frames.append(cases)
        pd.testing.assert_frame_equal(*shared, check_dtype=False)
    unique = pd.concat(all_frames, ignore_index=True).drop_duplicates("outcome_sha256")
    collisions = int(unique.collision.eq(True).sum())
    passed = len(unique) >= MIN_CASES and collisions >= MIN_COLLISIONS
    summary = dict(
        dataset="inD", model="vector_planner", world_sha256=sha256(panels.WORLD_FREEZE),
        base_decision_sha256=sha256(search.BASE), per_repeat_budget=search.BUDGET,
        shared_initial_roots=search.INITIAL_ROOTS, distinct_cases=len(unique), distinct_collisions=collisions,
        pool_gate_passed=passed, ledgers=ledgers, reports=results,
        excluded_identity_overlap=0,
    )
    if sealed:
        # The later seal checks the installed panels and registry. The search
        # receipt keeps the input identities recorded during the original run.
        summary.update({key: frozen[key] for key in ("keep_panel_sha256", "development_panel_sha256")})
    else:
        summary.update(keep_panel_sha256=sha256(KEEP / "panel.json"),
                       development_panel_sha256=sha256(panels.REPAIR / "development/panel.json"))
    if verification.is_file():
        if data.read(verification) != summary:
            raise ValueError("Frozen search verification differs from the physical ledgers")
    else:
        atomic_json(verification, summary)
    print(f"inD adaptive pool: {len(unique)} cases, {collisions} collisions, passed={passed}", flush=True)
    return select(unique) if passed else []


def observation_labels(scene, trace, present, commands, frames):
    """Reconstruct causal decision inputs and bind five physical controls and states."""
    world = SimpleNamespace(scene=scene, trace=trace, present=present, commands=commands,
                            size=scene.size, frame=len(commands))
    prefix = seed_history(scene)
    recorded = []
    for frame in frames:
        world.frame = frame
        recorded.append((frame, model.observe(world, prefix), None))
    world.frame = len(commands)
    for label in execution_labels(world, recorded):
        frame, sample = label["frame"], label["observation"]
        heading, offset = sample["heading"], sample["offset"]
        rear = sample["position"] - offset * tangent(heading)
        anchor = np.r_[rear, tangent(heading)]
        states = label["states"][1:DECISION_FRAMES + 1]
        positions = to_local(states[:, :2], anchor) - [offset, 0.]
        physical = np.column_stack((positions, wrap(states[:, 2] - heading), states[:, 3]))
        five = label["commands"][:DECISION_FRAMES]
        if (len(five) != DECISION_FRAMES or not np.isfinite(physical).all()
                or not np.isfinite(five).all() or not present[frame:frame+DECISION_FRAMES+1, 0].all()):
            raise ValueError("Five-step target is outside the verified physical interval")
        yield frame, {**model.inputs(sample), "target": label["target"][:15].astype(np.float32),
                      "valid": label["valid"][:15], "commands": five.astype(np.float32),
                      "physical": physical.astype(np.float32)}


def case_labels(row, obs, assets):
    folder = resolve_artifact_path(row["material"])
    case = data.read(folder / "case.json")
    archive = folder / "traces.npz"
    if sha256(archive) != case["traces_sha256"] or any(case[k] != row[k] for k in ("instance_id", *isolation.KEYS)):
        raise ValueError(f"Witness evidence does not match {row['instance_id']}")
    scene = restore_scene(obs.graph_for_topology(case["scene"]["topology"]), case["scene"])
    start = int(case["intervention_frame"])
    with np.load(archive, allow_pickle=False) as arrays:
        base = arrays["base_trace"]
        identity = hashlib.sha256(np.ascontiguousarray(base.round(5)).tobytes()).hexdigest()
        if identity != row["outcome_sha256"]:
            raise ValueError("Failed trajectory hash differs from the qualified case")
        for tag in str(row["directions"]).split(";"):
            state, present, action = (arrays[f"{tag}_{name}"] for name in ("trace", "present", "commands"))
            if (case["actions"][tag][0]["frame"] != start or not np.array_equal(state[:start + 1], base[:start + 1])
                    or not np.array_equal(present[:start + 1], arrays["base_present"][:start + 1])
                    or not np.array_equal(action[:start], arrays["base_commands"][:start])):
                raise ValueError("Witness leaves the reached Base prefix")
            replay_info = {}
            if not row["collision"]:
                if tag != "geometry":
                    raise ValueError("A road-only case has no frozen geometry witness")
                failed = SimpleNamespace(trace=base, present=arrays["base_present"], commands=arrays["base_commands"])
                entry = case, scene, arrays["reference"], None
                found, _, trials, spent = search.geometry_witness(entry, assets, failed, search.WITNESS_CAP,
                                                                  frames=(start,))
                if not found:
                    raise ValueError(f"No verified geometry replay on the original prefix: {row['instance_id']}")
                _, world, decisions = found[tag]
                state, present, action = (world.trace[:world.frame + 1], world.present[:world.frame + 1],
                                          world.commands[:world.frame])
                replay_info = dict(preferred_acceleration_mps2=decisions[0]["preferred"], intervention_frame=start,
                                   trials=len(trials), qualification_steps=spent, duplicate_steps=trials[-1]["replay_steps"],
                                   reexecuted=True, fallback=0, source_traces_sha256=case["traces_sha256"],
                                   replay_sha256=hashlib.sha256(state.tobytes() + present.tobytes() + action.tobytes()).hexdigest())
            frames = range(start, min(start + 4 * DECISION_FRAMES, len(action) - DECISION_FRAMES + 1), DECISION_FRAMES)
            for frame, sample in observation_labels(scene, state, present, action, frames):
                yield dict(instance_id=row["instance_id"], root_id=row["root_id"], family=tag, frame=frame,
                           collision=bool(row["collision"]), task=row["route_turn"], site_id=int(row["site_id"]),
                           **replay_info), sample


def init_replay_worker():
    global replay_obs, replay_assets
    torch.set_num_threads(1)
    replay_obs = data.Observations("inD", data.WORLD)
    replay_assets = world_assets(replay_obs)


def relabel_case(row):
    return list(case_labels(row, replay_obs, replay_assets))


def archive_bank(folder, name, records):
    index, bank = zip(*records, strict=True)
    table = folder / f"{name}_anchors.csv"
    path = folder / f"{name}_inputs.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **{k: np.stack([row[k] for row in bank]) for k in bank[0]})
    tmp.replace(path)
    tmp = table.with_suffix(".part")
    pd.DataFrame(index).to_csv(tmp, index=False)
    tmp.replace(table)
    return dict(anchors=len(index), inputs_sha256=sha256(path), index_sha256=sha256(table))


def keep(device):
    """Collect retention targets from complete, clean Base physical trajectories."""
    weights = search.frozen_base()
    output = KEEP / "materials.json"
    inputs = dict(base_sha256=sha256(weights), panel_sha256=sha256(KEEP / "panel.json"),
                  world_sha256=sha256(panels.WORLD_FREEZE), source_sha256=sha256(__file__), device=device)
    if output.is_file():
        prior = data.read(output)
        if (any(prior["inputs"][key] != inputs[key] for key in inputs if key != "source_sha256")
                or sha256(KEEP / "base_outcomes.csv") != prior["outcomes_sha256"]
                or sha256(KEEP / "natural_inputs.npz") != prior["inputs_sha256"]
                or sha256(KEEP / "natural_anchors.csv") != prior["index_sha256"]):
            raise ValueError("Frozen natural keep bank differs")
        return prior
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policy = model.VectorPolicy(device, weights)
    batches = panels.entries(obs, KEEP, "natural")
    outcomes, examples = [], []
    while group := list(islice(batches, 16)):
        worlds = rollout(group, assets, policy)
        for (meta, scene, _, _), world in zip(group, worlds, strict=True):
            stats = assess_world(meta, world)
            accepted = bool(verified_world(world))
            outcomes.append(dict(stats, verified=accepted, fallback=0))
            if not accepted:
                continue
            anchors = (f for f in KEPT_ANCHORS if f + DECISION_FRAMES <= world.frame)
            sources = observation_labels(scene, world.trace[:world.frame+1], world.present[:world.frame+1],
                                         world.commands[:world.frame], anchors)
            for frame, sample in sources:
                examples.append((dict(instance_id=meta["instance_id"], frame=frame, task=stats["route_turn"],
                                      site_id=scene.graph.spec.site), sample))
        print(f"inD Base keep {len(outcomes)}/{panels.KEEP_SIZE}, {len(examples)} executed anchors", flush=True)
    if len(outcomes) != panels.KEEP_SIZE or not examples:
        raise ValueError("Incomplete Base verification of the retention cohort")
    table = KEEP / "base_outcomes.csv"
    pd.DataFrame(outcomes).to_csv(table, index=False)
    summary = dict(inputs=inputs, admitted_panels=len(outcomes), successful_windows=sum(r["verified"] for r in outcomes),
                   outcomes_sha256=sha256(table), **archive_bank(KEEP, "natural", examples))
    atomic_json(output, summary)
    return summary


def tail_keep_exclusions():
    history = search.ROOT / "historical_executions.csv"
    files = [isolation.REGISTRY, history]
    known = [*data.read(isolation.REGISTRY)["identities"],
             *pd.read_csv(history, usecols=list(isolation.KEYS), dtype=str).to_dict("records")]
    audited = data.read(search.ROOT / "verification.json")["ledgers"]
    for repeat in SEARCH_REPEATS:
        for arm in ("adaptive", "uniform"):
            name = f"{arm}_{repeat}"
            ledger = search.ROOT / name / "outcomes.csv"
            if sha256(ledger) != audited[name]["ledger"]:
                raise ValueError(f"Search ledger changed: {name}")
            rows = pd.read_csv(ledger, usecols=[*isolation.KEYS, "physical_steps"])
            known.extend(rows.loc[rows.physical_steps.gt(0), list(isolation.KEYS)].to_dict("records"))
            files.append(ledger)
    for folder in (KEEP, panels.REPAIR / "development"):
        for rows in panels.panel_rows(folder).values():
            known.extend(rows)
        files.append(folder / "panel.json")
    return files, isolation.identity_sets(known)


def tail_keep(device, workers):
    """Retain verified Base executions in a separate, fully reserved tail cohort."""
    weights = search.frozen_base()
    histories, excluded = tail_keep_exclusions()
    # The allocator can update its exclusion sets as it assigns cases.
    panels.generate("tail_keep", TAIL_KEEP, panels.KEEP_SIZE, ("tail",), histories,
                    tuple(group.copy() for group in excluded), device, workers)
    rows = panels.panel_rows(TAIL_KEEP)["tail"]
    panels.add_exclusions(rows, excluded)
    if len(rows) != panels.KEEP_SIZE:
        raise ValueError("Incomplete Tail-Safe cohort allocation")

    output = TAIL_KEEP / "materials.json"
    inputs = dict(base_sha256=sha256(weights), panel_sha256=sha256(TAIL_KEEP / "panel.json"),
                  world_sha256=sha256(panels.WORLD_FREEZE), source_sha256=sha256(__file__), device=device)
    if output.is_file():
        prior = data.read(output)
        files = dict(outcomes_sha256="base_outcomes.csv", inputs_sha256="tail_safe_inputs.npz",
                     index_sha256="tail_safe_anchors.csv")
        if (installed_artifact_references(prior["inputs"], dataset="inD", source_files={"source_sha256": __file__}) != inputs
                or prior["admitted_panels"] != len(rows)
                or prior["excluded_identity_overlap"] or prior["fallbacks"]
                or any(sha256(TAIL_KEEP / name) != prior[key] for key, name in files.items())):
            raise ValueError("Frozen Tail-Safe bank differs")
        return prior

    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policy = model.VectorPolicy(device, weights)
    entries = panels.entries(obs, TAIL_KEEP, "tail")
    outcomes, examples = [], []
    while group := list(islice(entries, 16)):
        worlds = rollout(group, assets, policy)
        for (meta, scene, _, _), world in zip(group, worlds, strict=True):
            stats = assess_world(meta, world)
            accepted = bool(verified_world(world))
            outcomes.append(dict(stats, verified=accepted, fallback=0))
            if accepted:
                frames = (frame for frame in KEPT_ANCHORS if frame + DECISION_FRAMES <= world.frame)
                for frame, sample in observation_labels(scene, world.trace[:world.frame + 1],
                                                         world.present[:world.frame + 1],
                                                         world.commands[:world.frame], frames):
                    examples.append((dict(instance_id=meta["instance_id"], frame=frame,
                                          task=stats["route_turn"], site_id=scene.graph.spec.site), sample))
        print(f"inD Base Tail-Safe {len(outcomes)}/{len(rows)}, {len(examples)} executed anchors", flush=True)
    verified = {row["instance_id"] for row in outcomes if row["verified"]}
    if ([row["instance_id"] for row in outcomes] != [row["instance_id"] for row in rows]
            or not verified or {meta["instance_id"] for meta, _ in examples} != verified):
        raise ValueError("Incomplete Base verification of the Tail-Safe retention cohort")
    with TemporaryDirectory(prefix=".tail-safe-", dir=TAIL_KEEP) as staging:
        folder = Path(staging)
        table = folder / "base_outcomes.csv"
        pd.DataFrame(outcomes).to_csv(table, index=False)
        summary = dict(inputs=inputs, admitted_panels=len(rows), successful_windows=len(verified),
                       excluded_identity_overlap=0, fallbacks=0, outcomes_sha256=sha256(table),
                       **archive_bank(folder, "tail_safe", examples))
        atomic_json(folder / output.name, summary)
        for name in (table.name, "tail_safe_anchors.csv", "tail_safe_inputs.npz", output.name):
            (folder / name).replace(TAIL_KEEP / name)
    return summary


def tail(workers):
    selected = audit_search()
    if not selected:
        raise SystemExit("The fixed-budget verified material pool did not pass the phase B gate")
    MATERIALS.mkdir(parents=True, exist_ok=True)
    output = MATERIALS / "tail.json"
    verification = sha256(search.ROOT / "verification.json")
    selected_ids = [row["instance_id"] for row in selected]
    collision_ids = [row["instance_id"] for row in selected if row["collision"]]
    road_cases = len(selected) - len(collision_ids)
    previous = None
    if output.is_file():
        receipt = data.read(output)
        index = MATERIALS / "tail_anchors.csv"
        inputs = MATERIALS / "tail_inputs.npz"
        if (receipt["search_sha256"] != verification or sha256(inputs) != receipt["inputs_sha256"]
                or sha256(index) != receipt["index_sha256"]
                or receipt["geometry_replays"] != road_cases or receipt["geometry_replay_fallbacks"]):
            raise ValueError("Tail material bank differs from its frozen inputs and witness protocol")
        rows = pd.read_csv(index)
        if (len(rows) != receipt["anchors"] or receipt["cases"] != len(selected)
                or rows.instance_id.drop_duplicates().tolist() != selected_ids
                or receipt["collisions"] != len(collision_ids)
                or rows.loc[rows.collision, "instance_id"].drop_duplicates().tolist() != collision_ids):
            raise ValueError("Tail material identities differ from the verified search selection")
        if receipt["geometry_accelerations"] == list(search.GEOMETRY_ACCEL):
            return receipt
        with np.load(inputs, allow_pickle=False) as old:
            previous = {key: old[key][rows.collision] for key in old.files}
    groups = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=init_replay_worker) as pool:
        for group in pool.map(relabel_case, selected, chunksize=1):
            groups.append(group)
            if len(groups) % 50 == 0:
                print(f"inD tail labels: {len(groups)}/{len(selected)} frozen cases", flush=True)
    if any(not group or group[0][0]["instance_id"] != key for key, group in zip(selected_ids, groups, strict=True)):
        raise ValueError("A selected witness lacks its five-step executed training anchor")
    labels = list(chain.from_iterable(groups))
    if previous is not None:
        contacts = [sample for meta, sample in labels if meta["collision"]]
        if any(not np.array_equal(value, np.stack([sample[key] for sample in contacts]))
               for key, value in previous.items()):
            raise ValueError("Requalifying geometry altered a frozen collision demonstration")
    road = [(meta, sample) for meta, sample in labels if not meta["collision"]]
    replay = {meta["instance_id"]: meta for meta, _ in road}
    if len(replay) != road_cases or any(meta["fallback"] for meta in replay.values()):
        raise ValueError("A selected road-only case lacks a clean duplicate replay")
    zero = sum(meta["preferred_acceleration_mps2"] == 0. for meta in replay.values())
    summary = dict(search_sha256=verification, cases=len(selected),
                   collisions=len(collision_ids),
                   directions=dict(Counter(meta["family"] for meta, _ in labels)),
                   geometry_accelerations=list(search.GEOMETRY_ACCEL), geometry_replays=len(replay),
                   geometry_zero_preferred=zero, geometry_zero_preferred_rate=zero / len(replay) if road else None,
                   geometry_replay_fallbacks=0,
                   geometry_qualification_steps=sum(meta["qualification_steps"] for meta in replay.values()),
                   geometry_mean_applied_acceleration_mps2=(
                       float(np.stack([sample["commands"][:, 0] for _, sample in road]).mean()) if road else None))
    with TemporaryDirectory(prefix=".tail-", dir=MATERIALS) as staging:
        folder = Path(staging)
        summary.update(archive_bank(folder, "tail", labels))
        atomic_json(folder / output.name, summary)
        for name in ("tail_anchors.csv", "tail_inputs.npz", output.name):
            (folder / name).replace(MATERIALS / name)
    print(f"inD geometry cases re-executed: {len(replay)}, zero preferred: {zero}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("keep", "tail", "tail_keep"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with locked(panels.REPAIR / f".{args.stage}.lock"):
        if args.stage == "keep":
            keep(args.device)
        elif args.stage == "tail_keep":
            tail_keep(args.device, args.workers)
        else:
            tail(args.workers)
