"""Evaluate the frozen highway CaRL arms on the reserved generated and recorded Val windows."""

import argparse
import fcntl
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD.highway_base import ROOT, arm_weight
from ads.carl.exiD.highway_panel import PANEL, entries, interaction_tables, result_table
from ads.carl.exiD.native_contact_transitions import summarize as transitions
from ads.carl.exiD.native_interaction_strata import maneuver
from ads.carl.exiD.ramp_cohort import TASKS, WORLD, ramps
from ads.carl.lanelet import CaRLLanelet
from ads.carl.native_base_adaptation import held_step
from ads.common.cross_domain_admission import content_digest
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.lanelet_native import due
from ads.common.native_policy_evaluation import (
    ARMS,
    context,
    summarize,
    target_lane_context,
)
from ads.common.native_repair_world import execute, runtime_hash
from ads.common.new_ads_adaptation_data import recorded_inputs
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import choose, freeze
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_world import DT, FRAMES
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import read_artifact_json as read
from tools.artifact_paths import recorded_protocol

VAL_COHORT = ROOT / "repair/retention_cohort.json"
VAL = ROOT / "base_admission/val_cohort.json"
STAGES = ("repair", "targeted_repair")


def simulate_worlds(entries, assets, policy, purpose):
    worlds = []
    for item in entries:
        world, decisions = execute(item, assets, policy, mode=purpose)
        if any(decision["fallback"] for decision in decisions):
            raise ValueError(f"Unexpected CaRL deployment fallback on {item[0]['instance_id']}")
        worlds.append(world)
    return worlds


def evaluate_entries(entries, assets, policy, purpose):
    worlds = simulate_worlds(entries, assets, policy, purpose)
    rows = []
    for (metadata, scene, reference, _), world in zip(entries, worlds, strict=True):
        meta = {k: v for k, v in metadata.items() if k != "scene"}
        row = assess_final_world(meta, world, "exiD")
        lane = scene.paths[0]
        first = row["approach_role"]
        last = scene.graph.lanes[int(lane.lane(reference[0, -1, 4]))].role
        task = ("merge" if first == "onramp" and last == "through" else
                "exit" if first == "through" and last in {"interchange", "offramp"} else first)
        source_context = context(meta, world, "exiD")
        interaction, change_frame = maneuver(scene, reference, source_context, task)
        row.update(maneuver=task, neighbor_context=source_context, official_fallbacks=0,
                   target_lane_context=target_lane_context(world, "exiD", source_context),
                   reference_maneuver=interaction, reference_change_frame=change_frame,
                   first_contact_frame=int(world.first_contact_frame[0]), first_offroad_frame=int(world.first_offroad_frame[0]),
                   first_legal_exit_frame=int(world.exit_frames[0]))
        rows.append(row)
    return rows


def cohort(obs):
    dest = VAL_COHORT
    admission = read(VAL)
    original = ROOT / "repair/eligible_val_inventory.csv"
    prior = defaultdict(list)
    for row in admission["selected"]:
        prior[row["recording_id"], row["ego_id"]].append(row["frame"])

    for row in obs.windows.query("split == 'val' and tail").itertuples():
        prior[row.recording_id, row.ego_id].append(row.frame)

    def eligible(row):
        return (
            row["split"] == "val"
            and obs.split["recordings"][str(row["recording_id"])]["split"] == "val"
            and all(abs(row["frame"] - t) >= FRAMES for t in prior[row["recording_id"], row["ego_id"]])
        )

    if dest.exists():
        data = read(dest)
        if data["admission_sha256"] != sha256(VAL) or data["inventory_sha256"] != sha256(original):
            raise ValueError("Held-out Val provenance changed")
        selected = data["selected"]
    else:
        items = pd.read_csv(original).to_dict("records")
        windows = obs.windows.query("split == 'val' and slot_index >= 0 and not tail")
        curves = [row for group in windows.groupby("recording_id") for row in ramps(group)]
        curved = {r["instance_id"] for r in curves}
        items = [r for r in items if r["instance_id"] not in curved] + curves
        items = [r for r in items if eligible(r)]
        selected = []
        used = defaultdict(list)
        for task in TASKS:
            group = []
            for r in choose(items, task, cap=len(items)):
                frames = used[r["recording_id"], r["ego_id"]]
                if all(abs(t - r["frame"]) >= FRAMES for t in frames):
                    group.append(r)
                    frames.append(r["frame"])
                if len(group) == 32:
                    break
            selected.extend(group)
    if (
        len(selected) != 128
        or len({r["instance_id"] for r in selected}) != 128
        or any(not eligible(r) for r in selected)
    ):
        raise ValueError("Unexpected or overlapping held-out regular Val cohort")
    freeze(dest, dict(admission_sha256=sha256(VAL), inventory_sha256=sha256(original), selected=selected))
    return selected


def validate_cohort(obs):
    if not VAL_COHORT.exists():
        cohort(obs)
    receipt = read(VAL_COHORT)
    data = receipt["selected"]
    blocked = {}
    for r in read(VAL)["selected"]:
        blocked.setdefault((r["recording_id"], r["ego_id"]), []).append(r["frame"])
    for r in obs.windows.query("split == 'val' and tail").itertuples():
        blocked.setdefault((r.recording_id, r.ego_id), []).append(r.frame)
    for r in data:
        rec = r["recording_id"]
        prior = blocked.setdefault((rec, r["ego_id"]), [])
        if (r["split"] != "val" or obs.split["recordings"][str(rec)]["split"] != "val"
                or any(abs(f - r["frame"]) < 150 for f in prior)):
            raise ValueError("The recorded retention cohort overlaps an excluded window")
        prior.append(r["frame"])
    if (len({r["instance_id"] for r in data}) != 128 or receipt["admission_sha256"] != sha256(VAL)
            or receipt["inventory_sha256"] != sha256(ROOT / "repair/eligible_val_inventory.csv")):
        raise ValueError("Incomplete admission-disjoint Val retention cohort")
    return sorted(data, key=lambda r: (r["recording_id"], r["slot_index"]))


def predict(adapter, inputs, assets, times):
    world = inputs.world
    xy = [world.trace[0,0,:2].copy()]
    state = world.trace[0,0].copy()
    for frame in range(38):
        world.frame = frame
        if due(frame):
            # All network observations use the logged state and past actions.
            # The offline rollout integrates those requests with no pose feedback.
            command = adapter.decide(inputs.build())
        state = held_step(state, command.acceleration, command.rate, world.size[0,0], assets)
        xy.append(state[:2].copy())
    grid = np.arange(len(xy))*DT
    return np.column_stack([np.interp(times,grid, np.array(xy)[:,i]) for i in (0,1)])


def val_scores(adapter, observations, assets, selected):
    times = np.arange(1, 16) * .1
    rows = []
    for r in selected:
        inputs = recorded_inputs(observations, r)
        if not inputs.world.present[:39, 0].all():
            raise ValueError("Incomplete observed ego horizon")
        adapter.reset(inputs, PolicyRandomContext("carl", SEED, "development", r["instance_id"]))
        forecast = predict(adapter, inputs, assets, times)
        xy = inputs.world.trace[:, 0, :2]
        truth = np.column_stack([np.interp(times, np.arange(len(xy)) * DT, xy[:, axis]) for axis in (0, 1)])
        rows.append(dict(instance_id=r["instance_id"], recording_id=r["recording_id"], task=r["task"],
                         ade_1_5s_m=float(np.linalg.norm(truth - forecast, axis=1).mean())))
    return rows


def evaluate(stage, arm, shard, shards, device):
    if not 0 <= shard < shards:
        raise ValueError("Invalid development partition")
    weights = arm_weight(ROOT, stage, arm)
    output = ROOT / stage / "development"
    folder = output / "windows" / arm
    folder.mkdir(parents=True, exist_ok=True)
    deploy = dict(arm=arm, purpose="development", weight_sha256=sha256(weights),
                  world_sha256=sha256(WORLD / "world_assets/frozen.json"), input_receipt=sha256(PANEL),
                  evaluator_sha256=sha256(Path(evaluate_entries.__code__.co_filename)),
                  native_runtime_sha256=runtime_hash("exiD"), physics_hz=25, policy_hz=10, shards=shards)
    with (folder / ".protocol.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "protocol.json"
        deploy = recorded_protocol(path, deploy, dataset="exiD", source_files={"evaluator_sha256": __file__})
        freeze(path, deploy)
    signature = content_digest(deploy)
    if (output / "paired_results.json").exists():
        result_table(output, arm, deploy)
        return
    with (folder / f".worker_{shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        obs = Observations("exiD", WORLD)
        assets = world_assets(obs)
        adapter = CaRLLanelet(device, checkpoint=weights)
        completed = 0
        for item in entries(obs):
            identity = item[0]["instance_id"]
            key = content_digest(identity)
            if int(key, 16) % shards != shard:
                continue
            path = folder / (key + ".json")
            if path.exists():
                prior = read(path)
                if prior["protocol"] != signature or prior["instance_id"] != identity:
                    raise ValueError(f"Changed saved result {path}")
                continue
            row, = evaluate_entries([item], assets, adapter, "development")
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(dict(row, protocol=signature), allow_nan=False,
                                      default=lambda value: value.item() if isinstance(value, np.generic)
                                      else value.tolist()) + "\n")
            tmp.replace(path)
            completed += 1
            if completed % 25 == 0:
                print(arm, shard, completed, flush=True)


def retention(stage, device):
    dest = ROOT / stage / "development"
    obs = Observations("exiD", WORLD)
    assets = world_assets(obs)
    rows = []
    weights = {}
    for arm in ARMS:
        path = arm_weight(ROOT, stage, arm)
        weights[arm] = sha256(path)
        result = val_scores(CaRLLanelet(device, checkpoint=path), obs, assets, validate_cohort(obs))
        rows.extend(dict(arm=arm, **r) for r in result)
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(dest / "val_retention.csv", index=False)
    p = df.pivot(index="instance_id", columns="arm", values="ade_1_5s_m")
    if p.shape != (128, 3) or not np.isfinite(p.values).all():
        raise ValueError("Expected 128 complete three-arm comparisons")
    freeze(dest / "val_retention.json", dict(windows=len(p), weights=weights,
           mean_ade_m=p.mean().to_dict(), paired_change_m=p.sub(p.Base, axis=0).mean().to_dict(),
           cohort_sha256=sha256(VAL_COHORT), table_sha256=sha256(dest / "val_retention.csv"),
           method="Integrated 10 Hz deterministic commands sampled on factual observations; 15 positions up to 1.5 s."))


def finish(stage):
    out = ROOT / stage / "development"
    if not (out / "paired_results.json").exists():
        summarize("exiD", stage, "development", root=ROOT)
    tables = {arm: result_table(out, arm, read(out / "windows" / arm / "protocol.json")) for arm in ARMS}
    interaction_tables(out, tables)
    transitions(out)
    from ads.carl.exiD.native_paired_evidence import plot
    plot(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("windows", "retention", "summarize"))
    cli.add_argument("--stage", choices=STAGES, default=STAGES[0])
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "windows":
        evaluate(args.stage, args.arm, args.shard, args.shards, args.device)
    elif args.action == "retention":
        retention(args.stage, args.device)
    else:
        finish(args.stage)
