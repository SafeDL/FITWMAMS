"""Verify Phase 0b against the original trajectory annotations and Lanelet2 tags."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from shapely.geometry import Polygon

from hierarchical_world_model.exid_ind.curved_evaluation import (
    replay_ego_corridor,
    scene_identity,
)
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import FRAMES, decode_route
from process_dataset.shared.geometry import corners, read_lanelet2, wrap
from process_dataset.exid_ind.lanelet_graph import lane_geometry, tags
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT
from tools.dataset_paths import MAPPED_EXIT_WORLD

POSE_COLUMNS = ["xCenter", "yCenter", "heading"]
SIZE_COLUMNS = ["length", "width"]
SOURCE_LANES = {"inD": ("parking", "bus_lane", "walkway", "crosswalk", "bicycle_lane", "traffic_island"),
                "exiD": ("emergency_lane",)}
ORTHOPHOTO_WINDOWS = {"inD": ("11:147:11094", "30:18:1742"), "exiD": ("55:225:7905", "75:80:1560")}
ORTHOPHOTO_PIXEL_SCALE = {"inD": 12., "exiD": 1.}


def tagged_areas(graph, subtypes):
    nodes, ways, relations = read_lanelet2(graph.spec.path, origin=graph.spec.origin)
    parts = defaultdict(list)
    for relation in relations:
        attributes = tags(relation)
        subtype = attributes.get("subtype")
        if subtype not in subtypes:
            continue
        members = defaultdict(list)
        for member in relation.findall("member"):
            members[member.get("role")].append(int(member.get("ref")))
        if attributes["type"] == "lanelet":
            bounds = {role: ids[0] for role, ids in members.items() if len(ids) == 1}
            if "left" in bounds and "right" in bounds:
                lane = lane_geometry(int(relation.get("id")), attributes, bounds, ways, nodes)
                parts[subtype].append(lane.polygon)
        elif attributes["type"] == "multipolygon":
            for way in members["outer"]:
                ring = ways[way]
                if len(ring) > 3 and ring[0] == ring[-1]:
                    parts[subtype].append(shapely.make_valid(Polygon([nodes[vertex] for vertex in ring])))
    return {subtype: shapely.union_all(parts[subtype]) for subtype in subtypes}


def annotation_lane_status(graph, values):
    def classify(token):
        lanelets = [int(value) for value in token.split(";") if value.strip().isdigit()]
        return any(i in graph.lanes for i in lanelets), any(graph.excluded.get(i) == "emergency_lane" for i in lanelets)

    labels, indices = np.unique(values, return_inverse=True)
    return np.asarray([classify(label) for label in labels])[indices].reshape(*values.shape, 2)


def audit_record(job):
    dataset, run_folder, recording, windows = job
    observations = Observations(dataset, run_folder)
    graph = observations.graph(recording)
    areas = tagged_areas(graph, SOURCE_LANES[dataset])
    states, _, dimensions, routes, *_ = observations.recording(recording)
    raw_dir = PROJECT_ROOT / "natural_dataset" / dataset / "data"
    columns = ["trackId", "frame", *POSE_COLUMNS, *SIZE_COLUMNS, "xVelocity", "yVelocity"]
    if dataset == "exiD":
        columns.append("laneletId")
    raw_file = raw_dir / f"{recording:02d}_tracks.csv"
    raw = pd.read_csv(raw_file, usecols=columns, dtype={"laneletId": "string"})
    raw = raw.loc[raw.trackId.isin(windows.ego_id.unique())].set_index(["trackId", "frame"]).sort_index()
    result = []
    for row in windows.itertuples(index=False):
        slot = row.slot_index
        raw_block = raw.loc[row.ego_id].loc[row.frame:row.frame + FRAMES - 1]
        if len(raw_block) != FRAMES or not np.array_equal(raw_block.index, np.arange(row.frame, row.frame + FRAMES)):
            raise ValueError(f"Incomplete raw annotation at {row.window_id}")
        poses = raw_block[POSE_COLUMNS].to_numpy()
        poses[:, 2] = np.deg2rad(poses[:, 2])
        sizes = raw_block[SIZE_COLUMNS].to_numpy()
        if not np.isfinite(sizes).all() or np.any(sizes <= 0.):
            raise ValueError(f"Invalid motor-vehicle annotation at {row.window_id}")
        cached = states[slot, 0, :, :3]
        position_delta = float(np.linalg.norm(poses[:, :2] - cached[:, :2], axis=-1).max())
        heading_delta = float(np.abs(wrap(poses[:, 2] - cached[:, 2])).max())
        size_delta = float(np.abs(sizes - dimensions[slot, 0]).max())
        path = graph.route(*decode_route(routes[slot, 0]))
        legal, _ = replay_ego_corridor(graph, path, poses, sizes)
        outside = ~legal
        points = shapely.points(poses[:, :2])
        distance = shapely.distance(graph.drivable, points)
        speed = np.linalg.norm(raw_block[["xVelocity", "yVelocity"]].to_numpy(), axis=-1)
        item = {"window_id": row.window_id, "recording_id": recording, "site_id": row.site_id,
                "variant": row.variant, "raw_position_delta_m": position_delta,
                "raw_heading_delta_rad": heading_delta, "raw_dimension_delta_m": size_delta,
                "raw_footprint_offroad_frames": int(outside.sum()), "raw_initial_offroad": bool(outside[0]),
                "sealed_footprint_offroad_frames": row.remaining_offroad_frames,
                "raw_center_outside_frames": int((outside & (distance > 0.)).sum()),
                "raw_center_over_0p25m_outside_frames": int((outside & (distance > .25)).sum()),
                "max_center_outside_m": float(distance[outside].max(initial=0.)),
                "max_speed_mps": float(speed.max())}
        if dataset == "exiD":
            highway, shoulder = annotation_lane_status(graph, raw_block.laneletId.fillna("").to_numpy(str)).T
            item["native_highway_with_center_over_0p25m_outside_frames"] = int((highway & (distance > .25)).sum())
            item["native_shoulder_without_highway_frames"] = int((shoulder & ~highway).sum())
        footprints = shapely.polygons(corners(poses[outside], sizes[outside]))
        departure = shapely.difference(footprints, graph.drivable)
        outside_area = shapely.area(departure)
        item["max_body_outside_m2"] = float(outside_area.max(initial=0.))
        item["max_body_outside_frame"] = int(raw_block.index[np.flatnonzero(outside)[outside_area.argmax()]]) if outside.any() else -1
        for name, area in areas.items():
            overlap = shapely.area(shapely.intersection(departure, area))
            item[f"max_outside_overlap_{name}_m2"] = float(overlap.max(initial=0.))
        result.append(item)
    print(f"{dataset} recording {recording:02d}, {len(result)} raw replay windows", flush=True)
    return result


def orthophoto_frames(observations, windows):
    dataset = observations.dataset
    dataset_dir = PROJECT_ROOT / "natural_dataset" / dataset / "data"
    scale = ORTHOPHOTO_PIXEL_SCALE[dataset]
    rows = windows.set_index("window_id", verify_integrity=True).loc[list(ORTHOPHOTO_WINDOWS[dataset])]
    evidence = []
    for identity, row in rows.iterrows():
        recording = int(row.recording_id)
        graph = observations.graph(recording)
        states, _, dimensions, routes, *_ = observations.recording(recording)
        slot = int(row.slot_index)
        poses, size = states[slot, 0, :, :3], dimensions[slot, 0]
        path = graph.route(*decode_route(routes[slot, 0]))
        legal, _ = replay_ego_corridor(graph, path, poses, size)
        metadata = pd.read_csv(dataset_dir / f"{recording:02d}_recordingMeta.csv").iloc[0]
        metres_per_pixel = float(metadata.orthoPxToMeter) * scale
        with Image.open(dataset_dir / f"{recording:02d}_background.png") as image:
            image_width, image_height = image.size
        pixels = poses[:, :2] * [1., -1.] / metres_per_pixel
        within = ((pixels >= -.5) & (pixels < np.array([image_width, image_height]) - .5)).all(axis=1)
        departure = shapely.difference(shapely.polygons(corners(poses, size)), graph.drivable)
        capture = {"window_id": identity, "recording_id": recording, "frame": row.frame + np.arange(FRAMES),
                   "metres_per_image_pixel": metres_per_pixel, "centre_inside_image_extent": within,
                   "footprint_outside_corridor": ~legal, "footprint_outside_corridor_m2": shapely.area(departure)}
        for name, area in tagged_areas(graph, SOURCE_LANES[dataset]).items():
            capture[f"outside_overlap_{name}_m2"] = shapely.area(shapely.intersection(departure, area))
        evidence.append(pd.DataFrame(capture))
    return pd.concat(evidence, ignore_index=True)


def sealed_replay_windows(observations):
    output = observations.run / "world_evaluation/log_replay_gate"
    prior = output / "ego_corridor.csv"
    receipt = json.loads((output / "report.json").read_text())
    if receipt["ego_corridor_sha256"] != sha256(prior) or receipt["windows_sha256"] != sha256(observations.run / "slots/windows.csv"):
        raise ValueError("The original replay cohort has changed")
    windows = observations.windows.query("split == 'test' and slot_index >= 0").copy()
    windows["window_id"] = [scene_identity(row) for row in windows.itertuples(index=False)]
    sealed = pd.read_csv(prior)[["window_id", "remaining_offroad_frames"]]
    windows = windows.merge(sealed, on="window_id", validate="one_to_one")
    if len(windows) != len(sealed) or len(windows) != receipt["windows"]:
        raise ValueError("The original replay cohort lost windows")
    return output, windows


def run(dataset, *, run_name=MAPPED_EXIT_WORLD):
    observations = Observations(dataset, domain_run(dataset, run_name))
    output, windows = sealed_replay_windows(observations)
    jobs = [(dataset, observations.run, int(number), group) for number, group in windows.groupby("recording_id")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        records = [row for batch in pool.map(audit_record, jobs) for row in batch]
    rows = pd.DataFrame(records)
    table = output / "raw_annotation_check.csv"
    rows.to_csv(table, index=False, float_format="%.9g")
    orthophotos = orthophoto_frames(observations, windows)
    orthophotos.to_csv(output / "orthophoto_frames.csv", index=False, float_format="%.9g")
    raw_bad, sealed_bad = (rows[name].gt(0) for name in ("raw_footprint_offroad_frames", "sealed_footprint_offroad_frames"))
    moving = rows.max_speed_mps.ge(.5)
    center_outside = rows.raw_center_over_0p25m_outside_frames.gt(0)
    metrics = {
        "windows": len(rows),
        "sealed_offroad_windows": int(sealed_bad.sum()),
        "raw_offroad_windows": int(raw_bad.sum()),
        "sealed_offroad_raw_legal_windows": int((sealed_bad & ~raw_bad).sum()),
        "sealed_legal_raw_offroad_windows": int((~sealed_bad & raw_bad).sum()),
        "centroid_over_0p25m_outside_windows": int(center_outside.sum()),
        "moving_windows": int(moving.sum()),
        "moving_center_over_0p25m_outside_windows": int((moving & center_outside).sum()),
        "same_annotated_dimensions_to_mm_windows": int(rows.raw_dimension_delta_m.lt(.001).sum()),
        "max_slot_raw_position_delta_m": float(rows.raw_position_delta_m.max()),
        "max_slot_raw_dimension_delta_m": float(rows.raw_dimension_delta_m.max()),
        "max_slot_raw_heading_delta_rad": float(rows.raw_heading_delta_rad.max()),
        "raw_initial_offroad_windows": int(rows.raw_initial_offroad.sum()),
        "raw_offroad_windows_max_speed_under_0p5mps": int((raw_bad & ~moving).sum()),
        "orthophoto_samples_in_image": bool(orthophotos.centre_inside_image_extent.all()),
        "outside_body_over_1m2_windows": int(rows.max_body_outside_m2.gt(1.).sum()),
        "tagged_overlap_over_0p25m2_windows": {name: int(rows[f"max_outside_overlap_{name}_m2"].gt(.25).sum())
                                             for name in SOURCE_LANES[dataset]},
        "ego_corridor_sha256": sha256(output / "ego_corridor.csv"),
        "table_sha256": sha256(table),
    }
    if dataset == "exiD":
        metrics["native_shoulder_without_highway_windows"] = int(rows.native_shoulder_without_highway_frames.gt(0).sum())
        metrics["native_highway_with_center_over_0p25m_outside_windows"] = int(
            rows.native_highway_with_center_over_0p25m_outside_frames.gt(0).sum())
    (output / "raw_annotation_check.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(SOURCE_LANES))
    run(parser.parse_args().dataset)
