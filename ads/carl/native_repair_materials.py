"""Build CaRL supervision from safe Base drives or verified causal witnesses."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.ops import nearest_points

from ads.common.cross_domain_materials import load_panel
from ads.common.lanelet_native import WorldInput
from ads.common.lanelet_witness import verified_world
from ads.common.native_base_search import base_receipt
from ads.common.native_repair_world import execute
from ads.common.new_ads_adaptation_data import local_poses
from ads.common.new_ads_admission import RUNS, make_adapter, world_assets
from ads.common.new_ads_cases import freeze, observed_constraint
from ads.common.randomness import PolicyRandomContext
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import tangent
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.shared.geometry import corners
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


DOMAIN = "exiD"
BUCKETS = ("high_speed_cruise", "following_brake", "edge_recovery")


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


def encode_pairs(world, choices, adapter, identity, folder, group, start, preceding):
    inputs = WorldInput(world)
    adapter.reset(inputs, PolicyRandomContext("carl", SEED, "training", identity))
    frames = sorted(choices)
    stop = len(world.trace) - 1
    eligible = {}
    for i, f in enumerate(frames[:-1]):
        if f < start or f + 5 > stop:
            continue
        bucket = keep_bucket(world, f, choices[f]) if group == "keep" else group
        if bucket:
            eligible.setdefault(bucket, []).append(i)
    records = []
    for bucket, indices in eligible.items():
        # Cover the intervention onset as well as later reached states.
        count = min(5, len(indices))
        for idx in np.linspace(0, len(indices)-1, count).round().astype(int):
            i = indices[idx]
            f, second = frames[i:i+2]
            a, b = choices[f], choices[second]
            pair = []
            for at, previous in ((f, choices[frames[i-1]] if i else preceding), (second, a)):
                world.frame, adapter.action = at, np.asarray(previous, dtype=np.float32)
                obs, _ = adapter.encode(inputs.build())
                pair.append(obs)
            poses = world.trace[f+1:f+6, 0]
            state = world.trace[f, 0]
            future = np.column_stack((local_poses(poses[:, :3], state[:3]), poses[:, 3])).astype(np.float32)
            name = folder / f"{group}_{f}.npz"
            temp = name.with_suffix(".part.npz")
            np.savez_compressed(temp, **{k: np.stack([obs[k] for obs in pair]) for k in pair[0]},
                                initial=state[3:].astype(np.float32), target=np.asarray([a,b], np.float32),
                                hold=np.int64(second-f), length=np.float32(world.size[0, 0]), future=future)
            temp.replace(name)
            records.append({"frame": f, "bucket": bucket, "file": str(name), "sha256": sha256(name)})
    return records


def reached(scene, trace, present):
    return SimpleNamespace(scene=scene, size=scene.size, count=len(scene.size), trace=trace, present=present, frame=0)


def action_map(decisions):
    return {d["frame"]: d["action"] for d in decisions}


def keep_shard(index, total, device):
    base, checkpoint = base_receipt(DOMAIN)
    observations = Observations(DOMAIN, domain_run(DOMAIN, MAPPED_EXIT_WORLD))
    assets = world_assets(observations)
    adapter = make_adapter(DOMAIN, device, checkpoint=checkpoint)
    run = domain_run(DOMAIN, RUNS[DOMAIN])
    panel = observations.run / "qualification/repair_keep_qualification"
    output = run / "repair/keep"
    out = output
    for n, entry in enumerate(load_panel(observations, panel, "natural")):
        if n % total != index:
            continue
        meta, scene, _, _ = entry
        identity = meta["instance_id"]
        path = output / (identity + ".json")
        if path.exists() and path.stat().st_size:
            if json.loads(path.read_text())["base_sha256"] != sha256(base):
                raise ValueError("Stale Base retention sample")
            continue
        world, decisions = execute(entry, assets, adapter, mode="training")
        safe = bool(verified_world(world))
        samples = []
        if safe:
            folder = out / identity
            folder.mkdir(parents=True, exist_ok=True)
            samples = encode_pairs(reached(scene, world.trace[:world.frame+1], world.present[:world.frame+1]),
                                   action_map(decisions), adapter, identity, folder, "keep", 0, [0.,0.])
        pending = path.with_suffix(".part")
        freeze(pending, {"instance_id": identity, "root_sha256": meta["root_sha256"], "exogenous_sha256": meta["exogenous_sha256"],
                      "base_sha256": sha256(base), "verified": safe, "physical_steps": world.frame,
                      "samples": samples})
        pending.replace(path)
        if n % (total * 20) == index:
            print(index, n, flush=True)


def correction(case_path, observations, adapter, output):
    case = json.loads(case_path.read_text())
    archive = case_path.with_name("traces.npz")
    if sha256(archive) != case["traces_sha256"]:
        raise ValueError("Witness trajectory differs from its receipt")
    scene = restore_scene(observations.graph_for_topology(case["scene"]["topology"]), case["scene"])
    start = case["intervention_frame"]
    before = [v["action"] for v in case["actions"]["base"] if v["frame"] < start]
    samples = []
    output.mkdir(parents=True, exist_ok=True)
    with np.load(archive) as traces:
        for group in ("yield", "clear"):
            world = reached(scene, traces[group+"_trace"], traces[group+"_present"])
            labels = encode_pairs(world, action_map(case["actions"][group]), adapter, case["instance_id"],
                                  output, group, start, before[-1] if before else [0.,0.])
            if not labels:
                return []
            samples.extend(labels)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    keep_shard(args.shard, args.shards, args.device)
