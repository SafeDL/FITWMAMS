"""Encode verified CaRL highway responses and disjoint ordinary Base drives for training."""

import argparse
import ast
import fcntl
import hashlib
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely
import torch
from shapely.ops import nearest_points

from ads.carl.exiD.highway_search import (
    BASE,
    CHECKPOINT,
    EXCLUSIONS,
    ROOT,
    frozen_weights,
    pool_counts,
)
from ads.carl.exiD.ramp_cohort import WORLD
from ads.carl.lanelet import CaRLLanelet
from ads.common.cross_domain_admission import (
    content_digest,
    exogenous_digest,
    root_digest,
)
from ads.common.cross_domain_search import draw_prior, materialize
from ads.common.lanelet_native import WorldInput
from ads.common.lanelet_witness import verified_world
from ads.common.native_repair_world import execute
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.new_ads_admission import assess, world_assets
from ads.common.new_ads_cases import freeze, observed_constraint
from ads.common.randomness import PolicyRandomContext, named_stream
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    restore_scene,
)
from hierarchical_world_model.exid_ind.curved_world import qualify_background, tangent
from normalizing_flow.exid_ind.curved_conditions import Observations
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.shared.geometry import corners
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import read_artifact_json

REPAIR = ROOT / "repair"
KEEP = REPAIR / "keep"
MATERIALS = REPAIR / "materials"
KEEP_COUNT = 128
BUCKETS = ("high_speed_cruise", "following_brake", "edge_recovery", "curved_ramp")
KEYS = ("root_sha256", "exogenous_sha256")


def keep_bucket(world, frame, action):
    states = world.trace[frame]
    ego = states[0]
    front = observed_constraint(states[:, None, :3], states[:, None, 3], world.present[frame, :, None],
                                world.size, crossing=False)[0]
    if front and action[0] < -.12:
        return "following_brake"
    footprint = shapely.Polygon(corners(ego[:3], world.size[0]))
    edge = world.scene.graph.drivable.boundary
    if footprint.distance(edge) < 1.:
        closest = nearest_points(footprint, edge)[1]
        to_edge = np.asarray(closest.coords[0]) - ego[:2]
        side = to_edge @ tangent(ego[2] + np.pi / 2)
        if action[1] * np.sign(side) < -.015:
            return "edge_recovery"
    if ego[3] >= 20. and not front and abs(ego[4]) < 1.5:
        return "high_speed_cruise"
    return None


def reached(scene, trace, present):
    return SimpleNamespace(scene=scene, size=scene.size, count=len(scene.size), trace=trace, present=present, frame=0)


def action_map(decisions):
    return {d["frame"]: d["action"] for d in decisions}


def balanced_order(rows):
    """Cycle conflict mechanisms, then roots within each mechanism."""
    groups = defaultdict(lambda: defaultdict(deque))
    for _, row in rows.sort_values(["repetition", "outcome_sha256"]).iterrows():
        groups[row.collision_mechanism][row.root_id].append(row.to_dict())
    queues = deque(deque(group[k] for k in sorted(group)) for _, group in sorted(groups.items()))
    while queues:
        roots = queues.popleft()
        group = roots.popleft()
        yield group.popleft()
        if group:
            roots.append(group)
        if roots:
            queues.append(roots)


def make_anchor(
    scene,
    trace,
    present,
    commands,
    actions,
    adapter,
    identity,
    folder,
    frame,
    bucket,
    previous,
):
    # Record two native decision ticks, the previous actually executed action, and the five resulting 25-Hz states.
    frames = sorted(actions)
    index = frames.index(frame)
    if index + 1 >= len(frames) or frame + 5 >= len(trace):
        return None
    next_tick = frames[index + 1]
    if next_tick - frame not in (2, 3):
        raise ValueError("CaRL decisions must follow its native 10-Hz clock")
    state = reached(scene, trace, present)
    inputs = WorldInput(state)
    adapter.reset(inputs, PolicyRandomContext("carl", SEED, "training", identity))
    observations = []
    for at, before in [
        (frame, actions[frames[index - 1]] if index else previous),
        (next_tick, actions[frame]),
    ]:
        state.frame, adapter.action = at, np.asarray(before, np.float32)
        values, _ = adapter.encode(inputs.build())
        observations.append(values)
    poses = trace[frame + 1 : frame + 6, 0]
    initial = trace[frame, 0]
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{bucket}_{frame}.npz"
    part = file.with_suffix(".part.npz")
    np.savez_compressed(
        part,
        **{k: np.stack([obs[k] for obs in observations]) for k in observations[0]},
        initial=initial[3:].astype(np.float32),
        target=np.asarray([actions[frame], actions[next_tick]], np.float32),
        length=np.float32(scene.size[0, 0]),
        hold=np.int64(next_tick - frame),
        executed_commands=commands[frame : frame + 5, 0].copy(),
        future=np.column_stack(
            (local_poses(poses[:, :3], initial[:3]), poses[:, 3])
        ).astype(np.float32),
    )
    part.replace(file)
    return {
        "instance_id": identity,
        "frame": frame,
        "bucket": bucket,
        "file": str(file),
        "sha256": sha256(file),
    }


def keep_anchors(scene, world, decisions, adapter, identity):
    actions = action_map(decisions)
    groups = defaultdict(list)
    route = scene.paths[0]
    for frame in sorted(actions)[:-1]:
        if frame + 5 > world.frame:
            continue
        tag = keep_bucket(world, frame, actions[frame])
        if tag:
            groups[tag].append(frame)
        pose = world.trace[frame, 0, :3]
        station = route.to_frenet(pose)[0]
        role = scene.graph.lanes[int(route.lane(station))].role
        if (
            role in ("onramp", "offramp", "interchange")
            and abs(route.curvature(station)) > 0.001
        ):
            groups["curved_ramp"].append(frame)
    samples = []
    for tag, frames in groups.items():
        for idx in (
            np.linspace(0, len(frames) - 1, min(3, len(frames))).round().astype(int)
        ):
            result = make_anchor(
                scene,
                world.trace[: world.frame + 1],
                world.present[: world.frame + 1],
                world.commands,
                actions,
                adapter,
                identity,
                KEEP / "anchors" / identity,
                frames[idx],
                tag,
                [0.0, 0.0],
            )
            if result:
                samples.append(result)
    return samples


def keep_topology(job):
    topo, device = job
    torch.set_num_threads(1)
    obs = Observations("exiD", WORLD)
    assets = world_assets(obs)
    policy = CaRLLanelet(device, checkpoint=frozen_weights())
    sampler, refs = (
        ScenarioSampler("exiD", WORLD, "natural", device),
        ReferenceSampler(obs, device),
    )
    prior = read_artifact_json(EXCLUSIONS)["identities"]
    blocked = [{r[k] for r in prior} for k in KEYS]
    directory = KEEP / f"topology_{topo}"
    directory.mkdir(exist_ok=True, parents=True)
    seed = named_stream(SEED, "exid_highway_carl_ordinary_keep", topo)
    identities, admitted, attempted = [], 0, 0
    with (directory / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while admitted < KEEP_COUNT:
            receipt = directory / f"draw_{attempted}.json"
            if receipt.exists():
                record = read_artifact_json(receipt)
                if record["seed"] != seed or record["base_sha256"] != CHECKPOINT:
                    raise ValueError("Changed keep sampling provenance")
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, attempted]))
                latent = draw_prior(topo, rng)
                scene, ref = materialize(latent, sampler, refs)
                record = {
                    "draw": attempted,
                    "seed": seed,
                    "base_sha256": CHECKPOINT,
                    "eligible": False,
                    "verified": False,
                    "physical_steps": 0,
                    "background_steps": 0,
                    "samples": [],
                }
                if scene is not None:
                    encoded = encode_scene(scene)
                    root, stream = (
                        root_digest(encoded),
                        exogenous_digest(latent.reference),
                    )
                    record.update(
                        instance_id=content_digest([root, stream, encoded]),
                        root_sha256=root,
                        exogenous_sha256=stream,
                    )
                    if root not in blocked[0] and stream not in blocked[1]:
                        result = qualify_background(
                            scene, ref, assets.speed_limit, control=assets.control
                        )
                        record.update(
                            background_steps=result["physical_steps"],
                            eligible=result["qualified"],
                        )
                        if result["qualified"]:
                            entry = record, scene, ref, None
                            world, choices = execute(
                                entry, assets, policy, mode="training"
                            )
                            if any(row["fallback"] for row in choices):
                                raise ValueError(
                                    "Unexpected Base fallback on ordinary keep drive"
                                )
                            verdict, _ = assess({}, world, [])
                            valid = bool(
                                verified_world(world) and verdict["safe_route_success"]
                            )
                            samples = (
                                keep_anchors(
                                    scene, world, choices, policy, record["instance_id"]
                                )
                                if valid
                                else []
                            )
                            record.update(
                                verified=valid,
                                physical_steps=world.frame,
                                progress_m=verdict["progress_m"],
                                collision=verdict["collision"],
                                offroad=verdict["offroad"],
                                samples=samples,
                            )
                part = receipt.with_suffix(".part")
                with part.open("w") as f:
                    json.dump(record, f, allow_nan=False)
                part.replace(receipt)
            if "instance_id" in record:
                identities.append(record)
                for key, seen in zip(KEYS, blocked, strict=True):
                    seen.add(record[key])
            admitted += int(record["eligible"])
            attempted += 1
        freeze(
            directory / "cohort.json",
            {
                "drawn": attempted,
                "background_qualified": admitted,
                "successful": sum(r["verified"] for r in identities),
                "seed": seed,
                "base_sha256": CHECKPOINT,
            },
        )
        print(
            "keep",
            topo,
            admitted,
            "successful",
            sum(r["verified"] for r in identities),
            flush=True,
        )


def merge_keep(topologies):
    rows = []
    for topo in range(topologies):
        folder = KEEP / f"topology_{topo}"
        cohort = read_artifact_json(folder / "cohort.json")
        records = [read_artifact_json(folder / f"draw_{i}.json") for i in range(cohort["drawn"])]
        if (
            sum(r["eligible"] for r in records) != KEEP_COUNT
            or sum(r["verified"] for r in records) != cohort["successful"]
        ):
            raise ValueError("Incomplete closed-loop keep verification")
        rows.extend(r for r in records if "instance_id" in r)
    sampled = [r for r in rows if r["eligible"]]
    if any(len({r[k] for r in sampled}) != len(sampled) for k in KEYS):
        raise ValueError("Overlapping qualified keep candidates")
    samples = [s for row in rows if row["verified"] for s in row["samples"]]
    buckets = Counter(s["bucket"] for s in samples)
    if set(buckets) != set(BUCKETS):
        raise ValueError(f"Missing natural retention regimes: {buckets}")
    freeze(
        REPAIR / "keep_candidates.json",
        {
            "base_sha256": CHECKPOINT,
            "eligible": len(sampled),
            "successful": sum(r["verified"] for r in sampled),
            "buckets": dict(buckets),
            "samples": samples,
            "identities": [{k: r[k] for k in ("instance_id", *KEYS)} for r in rows],
        },
    )
    print(
        "keep candidates, successes, anchors",
        len(sampled),
        sum(r["verified"] for r in sampled),
        len(samples),
        flush=True,
    )


def directional_context(world, metadata):
    """Use the current CaRL field of view and road-aligned, bumper-to-bumper gaps."""
    frame = world.frame
    present = world.present[frame]
    if (
        not present.all()
        or metadata.get("omitted_count", 0)
        or metadata.get("vru_omitted_context", False)
    ):
        return {"preference": 0, "visibility": "unknown_or_omitted"}
    ego = world.trace[frame, 0]
    forward = np.asarray([np.cos(ego[2]), np.sin(ego[2])])
    normal = np.asarray([-forward[1], forward[0]])
    front, rear = [], []
    for i in range(1, world.count):
        actor = world.trace[frame, i]
        delta = actor[:2] - ego[:2]
        along, lateral = float(delta @ forward), float(delta @ normal)
        if not -50 <= along <= 78 or abs(lateral) > 64:
            continue
        length, width = world.size[i]
        angle = actor[2] - ego[2]
        occupied_width = abs(np.sin(angle)) * length + abs(np.cos(angle)) * width
        if abs(lateral) > 0.5 * (world.size[0, 1] + occupied_width) + 0.5:
            continue
        if np.cos(angle) < np.cos(np.pi / 6):
            return {"preference": 0, "visibility": "crossing_or_ambiguous"}
        occupied_length = abs(np.cos(angle)) * length + abs(np.sin(angle)) * width
        gap = max(0.0, abs(along) - 0.5 * (world.size[0, 0] + occupied_length))
        along_speed = actor[3] * np.cos(angle)
        closing = ego[3] - along_speed if along >= 0 else along_speed - ego[3]
        (front if along >= 0 else rear).append(
            {"gap_m": gap, "closing_mps": float(closing)}
        )
    front_conflict = any(
        r["gap_m"] < 5.0
        or (r["closing_mps"] > 0.0 and r["gap_m"] < 2.0 * r["closing_mps"])
        for r in front
    )
    rear_approaching = any(
        r["closing_mps"] >= 2.0 and r["gap_m"] < max(5.0, 2.0 * r["closing_mps"])
        for r in rear
    )
    front_clear = all(
        r["gap_m"] > max(12.0, 0.8 * ego[3], 2.0 * r["closing_mps"]) for r in front
    )
    rear_clear = all(
        r["gap_m"] > max(10.0, 0.5 * ego[3], 2.0 * r["closing_mps"]) for r in rear
    )
    return {
        "preference": int(rear_approaching and front_clear)
        - int(front_conflict and rear_clear),
        "visibility": "complete_simulated_slots_at_intervention",
        "front": front,
        "rear": rear,
    }


def corrections(jobs):
    rows = jobs
    torch.set_num_threads(1)
    obs = Observations("exiD", WORLD)
    adapter = CaRLLanelet("cpu", checkpoint=frozen_weights())
    for row in rows:
        casefile = Path(row["material"]) / "case.json"
        archive = casefile.with_name("traces.npz")
        case = read_artifact_json(casefile)
        identity = case["instance_id"]
        if (
            case["traces_sha256"] != sha256(archive)
            or any(row[k] != case[k] for k in ("instance_id", *KEYS))
            or case["root_sha256"] != root_digest(case["scene"])
            or case["exogenous_sha256"] != exogenous_digest(case["reference_seed"])
        ):
            raise ValueError("Search case provenance mismatch")
        frame = int(case["intervention_frame"])
        names = (
            ("yield", "clear")
            if row["witness_kind"] == "dual_direction_verified"
            else ("clear",)
        )
        attempts = [r for r in ast.literal_eval(row["attempts"]) if r["start"] == frame]
        verified = {
            r["family"]
            for r in attempts
            if r["safe"] and r["steps"] == r["replay_steps"] > frame
        }
        if verified != set(names) or set(case["actions"]) != {"base", *names}:
            raise ValueError(
                "Missing closed-loop direction verification on the shared prefix"
            )
        if len(names) == 1 and not (
            any(a["family"] == "yield" for a in attempts)
            and all(
                a["rear_closing"] and a["rear_contact"] and not a["safe"]
                for a in attempts
                if a["family"] == "yield"
            )
        ):
            raise ValueError(
                "Rear-only witness lacks causal closing and contact evidence"
            )
        receipt = MATERIALS / identity / "anchors.json"
        if receipt.exists():
            if read_artifact_json(receipt)["case_sha256"] != sha256(casefile):
                raise ValueError("Cached correction used a different case")
            continue
        scene = restore_scene(
            obs.graph_for_topology(case["scene"]["topology"]), case["scene"]
        )
        before = [a["action"] for a in case["actions"]["base"] if a["frame"] < frame]
        samples = []
        with np.load(archive, allow_pickle=False) as z:
            original = z["base_trace"]
            if (
                hashlib.sha256(
                    np.ascontiguousarray(original.round(5)).tobytes()
                ).hexdigest()
                != row["outcome_sha256"]
            ):
                raise ValueError("Base behavior differs from registered failure")
            actual = reached(scene, original, z["base_present"])
            actual.frame = frame
            directional = directional_context(actual, case)
            preference = directional["preference"]
            for name in names:
                for kind in ("trace", "present", "commands"):
                    end = frame if kind == "commands" else frame + 1
                    if not np.array_equal(
                        z["base_" + kind][:end], z[name + "_" + kind][:end]
                    ):
                        raise ValueError("Unpaired intervention origin")
                if any(a["fallback"] for a in case["actions"][name]):
                    raise ValueError("Admitted witness with fallback action")
                s = make_anchor(
                    scene,
                    z[name + "_trace"],
                    z[name + "_present"],
                    z[name + "_commands"],
                    action_map(case["actions"][name]),
                    adapter,
                    identity,
                    MATERIALS / identity,
                    frame,
                    name,
                    before[-1] if before else [0.0, 0.0],
                )
                if s:
                    samples.append(s)
        if len(samples) != len(names):
            samples = []
        else:
            if len(samples) == 2:
                with np.load(samples[0]["file"]) as a, np.load(samples[1]["file"]) as b:
                    for k in ("bev_semantics", "measurements", "value_measurements"):
                        np.testing.assert_array_equal(a[k][0], b[k][0])
                    np.testing.assert_array_equal(a["initial"], b["initial"])
            for i, s in enumerate(samples):
                s.update(
                    preference=preference,
                    alternative=samples[1 - i]["file"] if len(samples) == 2 else None,
                )
        freeze(
            receipt,
            {
                "case_sha256": sha256(casefile),
                "trace_sha256": sha256(archive),
                "directions": list(names),
                "samples": samples,
                "preference": preference,
                "directional_context": directional,
                "intervention_frame": frame,
            },
        )


def ordered_pool(table):
    """Rotate contact sectors and direction types, then mechanisms and search roots."""
    queues = deque(
        deque(balanced_order(group))
        for _, group in table.groupby(["collision_sector", "witness_kind"], sort=True)
    )
    while queues:
        group = queues.popleft()
        yield group.popleft()
        if group:
            queues.append(group)


def assemble(workers):
    search = ROOT / "search"
    budget = 600000 if pool_counts(search)["extend"] else 450000
    tables, ledgers = [], {}
    for i in range(3):
        folder = search / f"adaptive_{i}"
        ledger = folder / "outcomes.csv"
        data = pd.read_csv(ledger, low_memory=False)
        evidence = read_artifact_json(folder / f"report_{budget}.json")
        costs = data[["background_steps", "ads_steps", "witness_steps"]].sum(axis=1)
        if not (
            read_artifact_json(folder / "protocol.json")["base_decision_sha256"] == sha256(BASE)
            and evidence["charged_physical_steps"] == budget == costs.sum()
            and np.array_equal(costs, data.physical_steps)
        ):
            raise ValueError("Unbalanced physical-step ledger")
        tables.append(data.assign(repetition=i))
        ledgers[str(ledger)] = sha256(ledger)
    outcomes = pd.concat(tables, ignore_index=True)
    pool = outcomes[outcomes.qualified].drop_duplicates("outcome_sha256")
    if (
        pool.empty
        or not pool.violation.all()
        or not pool.world_valid_prefix.all()
        or pool.instance_id.duplicated().any()
    ):
        raise ValueError("Invalid correction pool")
    # Preserve collision priority even in the boundary case where only one class was verified.
    groups = {
        bool(k): list(ordered_pool(v)) for k, v in pool.groupby(pool.collision.eq(True))
    }
    keep = read_artifact_json(REPAIR / "keep_candidates.json")
    historical = read_artifact_json(EXCLUSIONS)["identities"]
    for k in KEYS:
        blocked = set(outcomes[k].dropna()) | {r[k] for r in historical}
        if blocked.intersection(r[k] for r in keep["identities"]):
            raise ValueError("Ordinary keep overlaps a historical or search identity")
    nc = len(groups.get(True, []))
    nd = len(groups.get(False, []))
    total = min(len(pool), 500)
    target = min(nc, max(total - nd, min(250, total)))
    enrolled = {True: [], False: []}
    examined = {True: 0, False: 0}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
        while sum(map(len, enrolled.values())) < total:
            needed = {
                True: max(0, target - len(enrolled[True])),
                False: max(0, total - target - len(enrolled[False])),
            }
            take = {
                k: min(n, len(groups.get(k, [])) - examined[k])
                for k, n in needed.items()
            }
            spare = total - sum(map(len, enrolled.values())) - sum(take.values())
            for k in (True, False):
                extra = min(spare, len(groups.get(k, [])) - examined[k] - take[k])
                take[k] += extra
                spare -= extra
            batch = []
            for k, count in take.items():
                batch.extend(
                    (k, r) for r in groups.get(k, [])[examined[k] : examined[k] + count]
                )
                examined[k] += count
            if not batch:
                break
            chunks = [
                [r for _, r in batch[i::workers]]
                for i in range(min(workers, len(batch)))
            ]
            list(executor.map(corrections, chunks))
            for k, r in batch:
                receipt = read_artifact_json(MATERIALS / r["instance_id"] / "anchors.json")
                if receipt["samples"]:
                    enrolled[k].append((r, receipt))
    anchors = list(keep["samples"])
    cases = []
    for group in enrolled.values():
        for r, rc in group:
            cases.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "instance_id",
                            *KEYS,
                            "outcome_sha256",
                            "root_id",
                            "collision",
                            "offroad",
                            "collision_sector",
                            "collision_mechanism",
                            "witness_kind",
                            "material",
                            "repetition",
                        )
                    },
                    "directions": rc["directions"],
                    "frame": rc["intervention_frame"],
                    "preference": rc["preference"],
                    "case_sha256": rc["case_sha256"],
                    "trace_sha256": rc["trace_sha256"],
                }
            )
            anchors.extend(rc["samples"])
    if not cases or any(sha256(Path(a["file"])) != a["sha256"] for a in anchors):
        raise ValueError("No verified training pool, or changed anchor bytes")
    freeze(
        REPAIR / "materials.json",
        {
            "model": "carl",
            "dataset": "exiD",
            "base_sha256": CHECKPOINT,
            "ledger_sha256": ledgers,
            "budgets": [budget] * 3,
            "unique_verified_cases": len(pool),
            "unique_verified_collisions": nc,
            "selected_cases": len(cases),
            "selected_collisions": len(enrolled[True]),
            "selected_departure_only": len(enrolled[False]),
            "verified_by_direction": pool.witness_kind.value_counts().to_dict(),
            "verified_contacts_by_sector": pool[pool.collision.eq(True)]
            .collision_sector.value_counts()
            .to_dict(),
            "selected_by_direction": dict(Counter(r["witness_kind"] for r in cases)),
            "selected_contacts_by_sector": dict(
                Counter(r["collision_sector"] for r in cases if r["collision"])
            ),
            "physical_steps": {
                column: int(outcomes[column].sum())
                for column in ("ads_steps", "witness_steps", "background_steps")
            },
            "distinct_search_roots_selected": len({r["root_id"] for r in cases}),
            "directional_instances": sum(len(r["directions"]) for r in cases),
            "target_shortfall": 500 - len(cases),
            "keep_sha256": sha256(REPAIR / "keep_candidates.json"),
            "historical_sha256": sha256(EXCLUSIONS),
            "keep_successes": keep["successful"],
            "keep_buckets": keep["buckets"],
            "cases": cases,
            "anchors": anchors,
        },
    )
    print(
        "verified",
        len(pool),
        "enrolled",
        len(cases),
        "collisions",
        len(enrolled[True]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("keep", "assemble"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.task == "keep":
        flow = ScenarioSampler("exiD", WORLD, "natural", "cpu")
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn")
        ) as executor:
            list(
                executor.map(
                    keep_topology, [(i, args.device) for i in range(flow.count)]
                )
            )
        merge_keep(flow.count)
    else:
        assemble(args.workers)
