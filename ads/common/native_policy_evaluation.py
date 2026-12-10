"""Paired evaluation of the frozen native baseline and pure-weight arms."""

import argparse
import json

import numpy as np
import pandas as pd
from shapely.geometry import Point
from process_dataset.shared.geometry import wrap

from ads.common.cross_domain_admission import content_digest, paired_endpoints, transitions
from ads.common.cross_domain_evaluate import assess_final_world, independent_entries
from ads.common.cross_domain_gate_a import recorded_cases
from ads.common.cross_domain_materials import identities, load_panel
from ads.common.lanelet_native import logged_past
from ads.common.native_base_search import base_receipt
from ads.common.native_repair_world import execute, runtime_hash
from ads.common.new_ads_admission import RUNS, make_adapter, world_assets
from ads.common.new_ads_cases import freeze
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import decode_route, in_context
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD


ARMS = ("Base", "Natural-Keep-Only", "Pure-Weight Tail-Repaired")
DEVELOPMENT_COUNT = {"inD": 320, "exiD": 448}
REGRESSION_COUNT = {"inD": 1813, "exiD": 23703}


def weights_for(root, dataset, stage, arm, *, baseline=None):
    base, weights = baseline if baseline is not None else base_receipt(dataset)
    if arm != "Base":
        file = root/stage/arm/"receipt.json"
        receipt = json.loads(file.read_text())
        protocol = root/stage/"paired_training.json"
        if (receipt["protocol_sha256"] != sha256(protocol)
                or json.loads(protocol.read_text())["base_sha256"] != sha256(base)):
            raise ValueError("Arm does not descend from the frozen Base")
        weights = resolve_artifact_path(receipt["weights"])
        if sha256(weights) != receipt["weights_sha256"]:
            raise ValueError("Changed trained arm")
    return weights


def entries(observations, purpose, *, root=None, all_recorded=False):
    ds = observations.dataset
    root = root or domain_run(ds, RUNS[ds])
    if purpose == "development":
        previous = observations.run.parent/"policy_repair_native_tracker/repair/development.json"
        expected = json.loads(previous.read_text())["identities"]
        panel = observations.run/"qualification/repair_development_qualification"
        for kind in ("tail", "natural"):
            cases = list(load_panel(observations, panel, kind))
            if identities(cases) != [r for r in expected if r["source"] == kind] or len(cases) != DEVELOPMENT_COUNT[ds]:
                raise ValueError("Development panel differs from the reserved identities")
            yield from cases
    else:
        output = root/"independent"
        panel, traces = output/"sealed_panel.json", output/"sealed_references.npz"
        info = json.loads((output/"sealed_references.json").read_text())
        if info["scene_sha256"] != sha256(panel) or info["reference_sha256"] != sha256(traces):
            raise ValueError("Invalid independent seal")
        yield from independent_entries(observations, json.loads(panel.read_text()), traces)
        for meta, scene, ref, actors in recorded_cases(observations):
            if all_recorded or meta["eligible"]:
                rid = meta["instance_id"]
                meta.update(root_sha256=content_digest(["recording",meta["recording_id"],meta["ego_id"],meta["frame"]]),
                            exogenous_sha256=content_digest(["observed",ds,rid]))
                past = logged_past(ds, meta["recording_id"], meta["frame"], actors)
                yield meta, scene, ref, past


def context(meta, world, dataset):
    if not world.present[0,1:].all() or meta.get("omitted_count", 0) or meta.get("vru_omitted_context", False):
        return "unknown_or_omitted"
    if "neighbor_context" in meta:
        return meta["neighbor_context"]
    scene = world.scene
    states = world.trace[0]
    route = scene.paths[0]
    lane = route.lane(scene.initial_s()[0])
    ids = [(i, states[i], decode_route(scene.route_keys[i]), bool(world.present[0,i])) for i in range(1,world.count)]
    return in_context(states[0], lane, ids, dataset, not all(item[-1] for item in ids))


def target_lane_context(meta, world, dataset, source_context):
    """Receiving lane at intake, using the common route and visible actors."""
    scene = world.scene
    lanes, changes = decode_route(scene.route_keys[0])
    path = scene.paths[0]
    station = world.references[0, :, 4]
    first, last = np.searchsorted(path.lane_end, station[[0, -1]], side="right").clip(0, len(lanes)-1)
    target = next((lanes[i+1] for i in range(first, last) if changes[i] >= 0), None)
    if target is None and dataset == "exiD":
        origin = scene.graph.lanes[lanes[first]].role
        role = "through" if origin == "onramp" else "offramp" if origin == "through" else None
        target = next((k for k in lanes[first+1:last+1] if scene.graph.lanes[k].role == role), None)
    if target is None:
        return source_context
    if source_context == "unknown_or_omitted" or not world.present[0,1:].all():
        return "unknown_or_omitted"
    lane = scene.graph.lanes[target]
    ego = world.trace[0,0,:3]
    station, _, heading = lane.path.to_frenet(ego)
    # A receiving segment which has not yet drawn alongside the ego
    # cannot support a front/rear label at this intake time.
    if not (0 < station < lane.path.s[-1]) or abs(heading) > .65:
        return "unknown_or_omitted"
    side = []
    for pose in world.trace[0,1:,:3]:
        if lane.polygon.covers(Point(*pose[:2])):
            at, _, heading = lane.path.to_frenet(pose)
            if abs(heading) <= .65:
                side.append(at > station)
        elif abs(wrap(pose[2] - ego[2])) < .65:
            # Near a target lanelet end, adjacent longitudinal segments
            # may contain relevant traffic. Preserve that ambiguity.
            at, d, _ = lane.path.to_frenet(pose)
            if (at <= 0 or at >= lane.path.s[-1]) and abs(d) <= 2.35:
                return "unknown_or_omitted"
    return ("none","front_only","rear_only","both")[int(any(side))+2*int(any(not v for v in side))]


def sealed_development_table(dataset, output, arm, protocol):
    report = json.loads((output / "paired_results.json").read_text())
    csv = output / f"{arm}.csv"
    panel = domain_run(dataset, MAPPED_EXIT_WORLD).parent / "policy_repair_native_tracker/repair/development.json"
    if (protocol["arm"] != arm or protocol["purpose"] != "development"
            or sha256(csv) != report["tables"][arm] or sha256(panel) != protocol["input_receipt"]):
        raise ValueError(f"Development table or cohort differs from the frozen protocol for {arm}")
    table = pd.read_csv(csv, float_precision="round_trip")
    actual = table.set_index("instance_id", verify_integrity=True).sort_index()
    cohort = pd.DataFrame(json.loads(panel.read_text())["identities"]).set_index("instance_id", verify_integrity=True)
    fields = ["source", "root_sha256", "exogenous_sha256"]
    counts = dict.fromkeys(("tail", "natural"), DEVELOPMENT_COUNT[dataset])
    if (not actual[fields].equals(cohort.sort_index()[fields]) or set(table.protocol) != {content_digest(protocol)}
            or table.source.value_counts().to_dict() != counts or report["counts"] != counts):
        raise ValueError(f"Development window identities or physical inputs differ for {arm}")
    return table


def evaluate(dataset, stage, purpose, arm, shard, shards, device, *, root=None, baseline=None, factory=make_adapter, all_recorded=False):
    root = root or domain_run(dataset, RUNS[dataset])
    world_run = domain_run(dataset, MAPPED_EXIT_WORLD)
    path = weights_for(root, dataset, stage, arm, baseline=baseline)
    output = root/stage/"development" if purpose == "development" else root/"independent"
    if purpose == "final_test":
        sealed = json.loads((output/"sealed_panel.json").read_text())
        file = root/stage/"development/frozen_weights.json"
        if sealed["policy_freeze_sha256"] != sha256(file) or json.loads(file.read_text())["weights"][arm] != sha256(path):
            raise ValueError("Final evaluation must use exactly the sealed policies")
    protocol = {"arm": arm, "weight_sha256": sha256(path), "world_sha256": sha256(world_run/"world_assets/frozen.json"),
                "purpose": purpose, "input_receipt": sha256(world_run.parent/"policy_repair_native_tracker/repair/development.json")
                if purpose == "development" else sha256(output/"sealed_panel.json"),
                "native_runtime_sha256": runtime_hash(dataset)}
    folder = output/"windows"/arm
    if purpose == "development" and (output / "paired_results.json").is_file():
        if json.loads((folder / "protocol.json").read_text()) != protocol:
            raise ValueError(f"Requested deployment differs from the completed panel for {arm}")
        sealed_development_table(dataset, output, arm, protocol)
        return
    freeze(folder/"protocol.json", protocol)
    observations = Observations(dataset, world_run)
    assets = world_assets(observations)
    adapter = factory(dataset, device, checkpoint=path)
    identity = content_digest(protocol)
    for n, entry in enumerate(entries(observations, purpose, root=root, all_recorded=all_recorded)):
        if n % shards != shard:
            continue
        meta, scene, _, _ = entry
        file = folder/(content_digest(meta["instance_id"]) + ".json")
        if file.exists():
            prior = json.loads(file.read_text())
            if prior["protocol"] != identity or prior["instance_id"] != meta["instance_id"]:
                raise ValueError(f"Invalid paired window {file}")
            continue
        world, actions = execute(entry, assets, adapter, mode=purpose)
        evidence = {k:v for k,v in meta.items() if k != "scene"}
        row = assess_final_world(evidence, world, dataset)
        lane = scene.paths[0]
        start_role = row["approach_role"]
        final_role = scene.graph.lanes[int(lane.lane(world.references[0,-1,4]))].role
        maneuver = ("merge" if start_role == "onramp" and final_role == "through" else
                    "exit" if start_role == "through" and final_role in ("interchange","offramp") else
                    row["route_turn"] if dataset == "inD" else start_role)
        source_context = context(meta,world,dataset)
        row.update(protocol=identity, maneuver=maneuver, neighbor_context=source_context,
                   target_lane_context=target_lane_context(meta, world, dataset, source_context),
                   official_fallbacks=sum(bool(r["fallback"]) for r in actions))
        temp = file.with_suffix(".part")
        temp.write_text(json.dumps(row, default=lambda u:u.item(), allow_nan=False) + "\n")
        temp.replace(file)
        if n % (50*shards) == shard:
            print(arm, purpose, n, flush=True)


def summarize(dataset, stage, purpose, *, root=None):
    root = root or domain_run(dataset, RUNS[dataset])
    output = root/stage/"development" if purpose == "development" else root/"independent"
    counts = dict.fromkeys(("tail","natural"),DEVELOPMENT_COUNT[dataset])
    if purpose == "final_test":
        counts = dict.fromkeys(counts,json.loads((output/"sealed_panel.json").read_text())["pairs_per_layer"])
        counts["recorded"] = REGRESSION_COUNT[dataset]
    sealed = purpose == "development" and (output / "paired_results.json").is_file()
    tables = {}
    for arm in ARMS:
        folder = output/"windows"/arm
        protocol = json.loads((folder/"protocol.json").read_text())
        if sealed:
            table = sealed_development_table(dataset, output, arm, protocol)
        else:
            table = pd.DataFrame(json.loads(p.read_text()) for p in folder.glob("*.json") if p.name != "protocol.json")
        if table.source.value_counts().to_dict() != counts or set(table.protocol) != {content_digest(protocol)}:
            raise ValueError(f"Unfinished {purpose} panel for {arm}")
        if table[["maneuver","neighbor_context","target_lane_context"]].isna().any().any():
            raise ValueError("Each paired window requires complete maneuver and context labels")
        table = table.set_index("instance_id", verify_integrity=True).sort_index()
        matched = ["source","root_sha256","exogenous_sha256","maneuver","neighbor_context","target_lane_context"]
        if tables and not table[matched].equals(tables["Base"][matched]):
            raise ValueError("Identity or random stream differs between arms")
        if not sealed:
            table.to_csv(output/(arm+".csv"))
        tables[arm] = table
    result, strata, recordings = {}, [], []
    for source in counts:
        metrics = {}
        candidate = tables[ARMS[2]].query("source == @source")
        for arm in ARMS[:2]:
            before = tables[arm].loc[candidate.index]
            metrics[arm] = {"endpoints": paired_endpoints(before,candidate), "transitions": transitions(before,candidate)}
            if source == "recorded":
                for recording, group in before.groupby("recording_id"):
                    paired = candidate.loc[group.index]
                    common_safe = ~group.violation & ~paired.violation
                    row = {"recording_id": int(recording), "reference": arm, "windows": len(group),
                           "common_safe": int(common_safe.sum()),
                           "common_safe_progress_change_m": (paired.progress_m-group.progress_m)[common_safe].mean()}
                    for endpoint in ("violation", "collision", "offroad"):
                        a,b = group[endpoint], paired[endpoint]
                        row.update({endpoint+"_before":int(a.sum()), endpoint+"_after":int(b.sum()),
                                    endpoint+"_eliminated":int((a & ~b).sum()), endpoint+"_added":int((~a & b).sum())})
                    recordings.append(row)
            for dims in (["maneuver"],["neighbor_context"],["target_lane_context"],["maneuver","target_lane_context"]):
                for key, group in before.groupby(dims, dropna=False):
                    repaired = candidate.loc[group.index]
                    summary = {"layer": source, "versus": arm, "dimensions": "+".join(dims), "group": str(key), "n": len(group)}
                    for endpoint in ("violation","offroad","collision"):
                        a,b = group[endpoint].astype(bool),repaired[endpoint].astype(bool)
                        summary.update({f"{endpoint}_both": int((a & b).sum()), f"{endpoint}_eliminated": int((a & ~b).sum()),
                                        f"{endpoint}_added": int((~a & b).sum()), f"{endpoint}_neither": int((~a & ~b).sum())})
                    strata.append(summary)
        result[source] = metrics
    if recordings:
        pd.DataFrame(recordings).to_csv(output/"per_recording.csv",index=False)
    pd.DataFrame(strata).to_csv(output/"paired_strata.csv", index=False)
    freeze(output/"paired_results.json", {"counts":counts,"statistics":result,
                                         "tables":{arm:sha256(output/(arm+".csv")) for arm in ARMS}})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RUNS)
    parser.add_argument("--stage", choices=("repair","targeted_repair"), default="repair")
    parser.add_argument("--purpose", choices=("development","final_test"), default="development")
    parser.add_argument("--arm", choices=ARMS, default="Base")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.dataset, args.stage, args.purpose)
    else:
        evaluate(args.dataset, args.stage, args.purpose, args.arm, args.shard, args.shards, args.device)
