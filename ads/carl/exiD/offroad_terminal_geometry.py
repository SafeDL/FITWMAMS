"""Classify exiD CaRL off-road endpoints using the terminal ego footprint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
import shapely
import torch
from threadpoolctl import threadpool_limits

from ads.common.new_ads_admission import world_assets
from ads.comparison.frozen_safety import LANELET_RUNS, verify_hash
from ads.comparison.recorded_offroad_attribution import attribution
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
from hierarchical_world_model.exid_ind.replay.annotation_audit import tagged_areas
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.geometry import corners
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json

MAP_TAG = "emergency_lane"


def measure(world, row, area, tag):
    frame = int(world.first_offroad_frame[0])
    collision = int(world.first_contact_frame[0]) >= 0
    if (frame, world.frame, collision) != (row.first_offroad_frame, row.physical_steps, row.collision):
        raise ValueError(f"Off-road replay differs from the frozen row: {row.instance_id}")
    state, graph = world.trace[frame, 0], world.scene.graph
    polygon = shapely.Polygon(corners(state[:3], world.size[0]))
    outside = polygon.difference(graph.drivable)
    center_outside = graph.drivable.distance(shapely.Point(state[:2]))
    overlap = outside.intersection(area).area
    label = ("tagged_lane_overlap" if overlap > 1e-8 else
             "boundary_footprint" if center_outside <= .25 else "center_departure")
    return dict(instance_id=row.instance_id, source=row.source, site_id=row.site_id,
                recording_id=row.recording_id, first_offroad_frame=frame,
                center_x_m=state[0], center_y_m=state[1], center_outside_m=center_outside,
                footprint_outside_m2=outside.area, map_tag=tag, outside_tag_overlap_m2=overlap, footprint_class=label)


def select_cases(root, chosen, arm):
    from ads.carl.exiD import independent_evaluation as independent

    weights, seal, refs = independent.open_seal(root, "repair")
    obs = Observations("exiD", independent.WORLD)
    assets = world_assets(obs)
    policy = independent.CaRLLanelet("cpu", checkpoint=weights[arm])
    for case in independent.cases(obs, seal, refs, chosen.__contains__):
        meta, scene, reference, _ = case
        key = meta["instance_id"]
        if chosen[key].first_offroad_frame == 0 and chosen[key].physical_steps == 0:
            world = CurvedWorld(scene, reference, assets)
        else:
            (world,) = independent.simulate_worlds([case], assets, policy, "final_test")
        yield key, world


def run(task):
    arm, shard, shards, reused = task
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        root = PROJECT_ROOT / "results/ads/exiD/carl"
        independent = root / "independent"
        table = independent / f"{arm}.csv"
        expected = read_artifact_json(independent / "paired_results.json")["tables"][arm]
        verify_hash(table, expected)
        source = read_outcomes(table)
        failures = source.loc[source.offroad]
        rows = failures.iloc[shard::shards]
        areas = {}
        checkpoint = independent / ".offroad_geometry" / f"{arm}-{shard}-of-{shards}.csv"
        checkpoint.parent.mkdir(exist_ok=True)
        saved = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
        if len(saved) and (not saved.instance_id.is_unique or
                           not set(saved.instance_id).issubset(rows.instance_id) or saved.source_sha256.ne(expected).any()):
            raise ValueError("Off-road checkpoint differs from the frozen source roster")
        if len(saved):
            saved = saved.loc[~saved.instance_id.isin(reused)]
            if "geometry_evidence" not in saved:
                saved["geometry_evidence"] = "replayed_endpoint"
            else:
                saved["geometry_evidence"] = saved.geometry_evidence.fillna("replayed_endpoint")
        chosen = {row.instance_id: row for row in rows.itertuples(index=False) if row.instance_id not in reused}
        for identity in saved.get("instance_id", []):
            del chosen[identity]
        if not chosen:
            return saved.assign(arm=arm)
        pending = []

        def commit():
            nonlocal saved
            if pending:
                saved = pd.concat([saved, pd.DataFrame(pending)], ignore_index=True)
                temporary = checkpoint.with_suffix(".pending")
                saved.to_csv(temporary, index=False)
                temporary.replace(checkpoint)
                pending.clear()

        for identity, world in select_cases(root, chosen, arm):
            graph = world.scene.graph
            if graph.spec.path not in areas:
                areas[graph.spec.path] = tagged_areas(graph, (MAP_TAG,))[MAP_TAG]
            expected_row = chosen.pop(identity)
            pending.append(measure(world, expected_row, areas[graph.spec.path], MAP_TAG) | {
                "source_sha256": expected,
                "geometry_evidence": "sealed_initial_pose" if expected_row.physical_steps == 0 else "replayed_endpoint",
            })
            if len(pending) >= 100:
                commit()
                print(arm, shard, len(saved), "/", len(rows), flush=True)
        if chosen:
            raise ValueError(f"Missing {len(chosen)} off-road replays for exiD/{arm}")
        commit()
        return saved.assign(arm=arm)


def read_outcomes(path):
    fields = ["instance_id", "source", "site_id", "recording_id", "first_offroad_frame",
              "physical_steps", "offroad", "collision"]
    return pd.read_csv(path, usecols=fields).sort_values("instance_id")


def reusable_geometry(output, arm):
    report = read_artifact_json(output / "paired_results.json")
    base_file, other_file = (output / f"{name}.csv" for name in ("Base", arm))
    for name, file in zip(("Base", arm), (base_file, other_file), strict=True):
        verify_hash(file, report["tables"][name])
    base, after = (read_outcomes(file).set_index("instance_id") for file in (base_file, other_file))
    after = after.loc[after.offroad]
    before = base.loc[after.index]
    ident = (before.offroad & before.physical_steps.eq(0) & after.physical_steps.eq(0)
             & before.first_offroad_frame.eq(0) & after.first_offroad_frame.eq(0))
    return set(ident.index[ident]), report["tables"][arm]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    _, _, candidate, _ = LANELET_RUNS["exiD"]
    output = PROJECT_ROOT / "results/ads/exiD/carl/independent"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        base = pd.concat(pool.map(run, [("Base", shard, args.shards, set()) for shard in range(args.shards)]))
        caches = []
        jobs = []
        for arm in ("Natural-Keep-Only", candidate):
            reused, source_hash = reusable_geometry(output, arm)
            caches.append(base.loc[base.instance_id.isin(reused)].assign(
                arm=arm, source_sha256=source_hash, geometry_evidence="identical_frozen_pose_or_trace"
            ))
            jobs.extend((arm, shard, args.shards, reused) for shard in range(args.shards))
        data = pd.concat([base, *caches, *pool.map(run, jobs)], ignore_index=True)
    counts = {name: int(pd.read_csv(output / f"{name}.csv", usecols=["offroad"]).offroad.sum())
              for name in ("Base", "Natural-Keep-Only", candidate)}
    if data.arm.value_counts().to_dict() != counts:
        raise ValueError("Off-road geometry does not cover all frozen failures")
    if data.duplicated(["arm", "instance_id"]).any():
        raise ValueError("Several audited terminal locations for the same policy and input")
    recorded, _ = attribution("exiD")
    recorded = recorded[["arm", "instance_id", "human_map_context"]].copy()
    base = recorded.arm.eq("Official")
    recorded.loc[base, "arm"] = "Base"
    data = data.merge(recorded, how="left", on=["arm", "instance_id"], validate="one_to_one")
    if data.loc[data.source.eq("recorded"), "human_map_context"].isna().any():
        raise ValueError("Missing human map context for a recorded off-road endpoint")
    data.sort_values(["arm", "source", "instance_id"]).to_csv(output / "offroad_terminal_geometry.csv", index=False)
    data.groupby(["arm", "source", "footprint_class", "human_map_context"], dropna=False).size().rename(
        "cases").to_csv(output / "offroad_terminal_geometry_summary.csv")


if __name__ == "__main__":
    main()
