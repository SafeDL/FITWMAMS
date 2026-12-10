"""Cross-check residual measured footprint departures against the companion map."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import shapely
from scipy.integrate import cumulative_simpson
from shapely.geometry import Polygon

from hierarchical_world_model.exid_ind.curved_evaluation import (
    replay_ego_corridor,
    scene_identity,
)
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import FRAMES, decode_route
from process_dataset.shared.geometry import corners
from process_dataset.exid_ind.lanelet_graph import load_graph
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT
from tools.figure_paths import research_figure_directory
from tools.dataset_paths import MAPPED_EXIT_WORLD

DRIVING_LANES = frozenset({"driving", "bidirectional", "entry", "exit", "onRamp", "offRamp"})


def reference_poses(geometries, s):
    result = np.empty((len(s), 3))
    starts = np.array([float(g.get("s")) for g in geometries])
    segment = np.searchsorted(starts, s + 1e-8, side="right") - 1
    for i in np.unique(segment):
        g = geometries[i]
        mask = segment == i
        station = np.clip(s[mask] - starts[i], 0, float(g.get("length")))
        x, y, h = (float(g.get(k)) for k in ("x", "y", "hdg"))
        p = g[0]
        if p.tag == "line":
            result[mask] = np.column_stack(
                (
                    x + np.cos(h) * station,
                    y + np.sin(h) * station,
                    np.broadcast_to(h, station.shape),
                )
            )
        elif p.tag == "arc":
            k = float(p.get("curvature"))
            angle = h + k * station
            result[mask] = np.column_stack(
                (
                    x + (np.sin(angle) - np.sin(h)) / k,
                    y + (np.cos(h) - np.cos(angle)) / k,
                    angle,
                )
            )
        elif p.tag == "spiral":
            ds = np.linspace(0, float(g.get("length")), 1001)
            before, after = (float(p.get(k)) for k in ("curvStart", "curvEnd"))
            angle = h + before * ds + 0.5 * (after - before) * ds**2 / ds[-1]
            result[mask] = np.column_stack(
                (
                    x
                    + np.interp(
                        station, ds, cumulative_simpson(np.cos(angle), x=ds, initial=0)
                    ),
                    y
                    + np.interp(
                        station, ds, cumulative_simpson(np.sin(angle), x=ds, initial=0)
                    ),
                    np.interp(station, ds, angle),
                )
            )
        else:
            raise ValueError(p.tag)
    return result


def offsets_at(values, key, s):
    if not values:
        return np.zeros(len(s))
    offsets = np.array([float(row.get(key)) for row in values])
    coeff = np.array([[float(row.get(k)) for k in "abcd"] for row in values])
    idx = np.searchsorted(offsets, s + 1e-8, side="right").clip(1) - 1
    ds = (s - offsets[idx]).clip(0)
    return (coeff[idx] * ds[:, None] ** np.arange(4)).sum(axis=1)


def companion_corridors(spec):
    folder = spec.path.parents[2] / "opendrive" / spec.path.parent.name
    source, = folder.glob("*.xodr")
    root = ET.parse(source).getroot()
    origin = root.find("header/offset")
    if float(origin.get("hdg")) != 0.:
        raise ValueError(f"Unexpected map rotation in {source}")
    shift = np.array([float(origin.get("x")), float(origin.get("y"))]) - spec.origin
    drivable, excluded = [], []
    for road in root.findall("road"):
        geometries = road.findall("planView/geometry")
        sections = road.findall("lanes/laneSection")
        for i, section in enumerate(sections):
            start = float(section.get("s"))
            end = (
                float(sections[i + 1].get("s"))
                if i + 1 < len(sections)
                else float(road.get("length"))
            )
            if end - start < 1e-7:
                continue
            s = np.linspace(start, end, int(np.ceil((end - start) / 0.12)) + 1)
            poses = reference_poses(geometries, s)
            xy = poses[:, :2] + shift
            normals = np.column_stack((-np.sin(poses[:, 2]), np.cos(poses[:, 2])))
            offset = offsets_at(road.findall("lanes/laneOffset"), "s", s)
            for direction, side in [(1, "left"), (-1, "right")]:
                previous = offset.copy()
                for lane in sorted(
                    section.findall(side + "/lane"), key=lambda x: abs(int(x.get("id")))
                ):
                    width = offsets_at(lane.findall("width"), "sOffset", s - start).clip(0)
                    if not width.max():
                        continue
                    current = previous + direction * width
                    inner = xy + previous[:, None] * normals
                    outer = xy + current[:, None] * normals
                    shape = shapely.make_valid(Polygon(np.vstack([inner, outer[::-1]])))
                    previous = current
                    kind = lane.get("type")
                    (drivable if kind in DRIVING_LANES else excluded).append(shape)
    return shapely.union_all(drivable, grid_size=1e-5), shapely.union_all(excluded, grid_size=1e-5)


def audit_record(job):
    dataset, run_folder, record, slots, expected, window_count = job
    observations = Observations(dataset, run_folder)
    graph = observations.graph(record)
    road, forbidden = companion_corridors(graph.spec)
    states, _, sizes, routes, *_ = observations.recording(record)
    total = Counter()
    for j, bad_frames in zip(slots, expected, strict=True):
        route = graph.route(*decode_route(routes[j, 0]))
        poses, size = states[j, 0, :, :3], sizes[j, 0]
        legal, _ = replay_ego_corridor(graph, route, poses, size)
        if (~legal).sum() != bad_frames:
            raise ValueError(f"Measured corridor replay changed in recording {record}, slot {j}")
        footprints = shapely.polygons(corners(poses[~legal], size))
        difference = shapely.difference(footprints, graph.drivable)
        total["remaining_lanelet_windows"] += 1
        total["fully_covered_by_opendrive_driving_lanes"] += bool(
            shapely.covers(road, footprints).all()
        )
        residual = shapely.area(shapely.difference(difference, road))
        total["covered_by_combined_maps_to_1cm2"] += bool((residual < 1e-4).all())
        total["combined_max_residual_below_0p05m2"] += bool(residual.max() < 0.05)
        total["opendrive_excluded_overlap_gt_0p25m2"] += bool(
            (shapely.area(shapely.intersection(difference, forbidden)) > 0.25).any()
        )
        total["opendrive_and_lanelet_residual_gt_1m2"] += bool((residual > 1.0).any())
    print(dataset, record, window_count, dict(total), flush=True)
    return {
        "dataset": dataset,
        "recording_id": record,
        "slot_windows": window_count,
        **total,
    }


def render_replays(observations, rows, evidence, output):
    from ads.common.cross_domain_playback import render

    corrected = evidence.loc[evidence.baseline_offroad_frames.gt(0) & evidence.remaining_offroad_frames.eq(0)]
    residual = evidence.loc[evidence.remaining_offroad_frames.gt(0)]
    figures = research_figure_directory(output)
    figures.mkdir(parents=True, exist_ok=True)
    slots = {scene_identity(row): row for row in rows.itertuples(index=False)}
    manifest = {}
    for name, panel, priority in (("repaired_seam", corrected, "seam_corrected_frames"),
                                  ("remaining_departure", residual, "remaining_offroad_frames")):
        if panel.empty:
            continue
        transitions = panel.loc[panel[priority].between(1, FRAMES * 4 // 5)]
        if len(transitions):
            panel = transitions
        identity = panel[priority].idxmax()
        window = slots[identity]
        graph = observations.graph(window.recording_id)
        legacy = load_graph(replace(graph.spec, revised_geometry=False))
        states, _, sizes, routes, *_ = observations.recording(window.recording_id)
        i = window.slot_index
        measured, size = states[i, 0], sizes[i, 0]
        speed = np.linalg.norm(measured[:, 3:5], axis=1)
        trace = np.column_stack((measured[:, :3], speed, measured[:, 5], np.full(len(measured), np.nan)))[:, None]
        path = graph.route(*decode_route(routes[i, 0]))
        worlds, frames = {}, []
        for label, road in (("Recorded motion · original map", legacy), ("Recorded motion · revised map", graph)):
            legal, end = replay_ego_corridor(road, path, measured[:, :3], size)
            inside = (np.arange(len(legal)) <= end) if end >= 0 else np.ones(len(legal), bool)
            worlds[label] = SimpleNamespace(scene=SimpleNamespace(graph=road), frame=len(legal) - 1, trace=trace,
                                            present=inside[:, None], size=size[None], takeovers=[],
                                            ego_offroad_by_frame=~legal, exit_frames=[end])
            frames.append(pd.DataFrame({"window_id": identity, "map": label, "frame": np.arange(len(legal)),
                                        "time_s": np.arange(len(legal)) / 25., "x_m": measured[:, 0], "y_m": measured[:, 1],
                                        "heading_rad": measured[:, 2], "speed_mps": speed, "ego_active": inside,
                                        "outside_mapped_corridor": ~legal}))
        csv, gif = output / f"{name}.csv", figures / f"{name}.gif"
        pd.concat(frames, ignore_index=True).to_csv(csv, index=False)
        manifest[name] = {"window_id": identity, "frames": render(worlds, gif),
                          "gif": str(gif.relative_to(PROJECT_ROOT)), "csv": str(csv.relative_to(PROJECT_ROOT))}
    (output / "playbacks.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(dataset, *, run_name=MAPPED_EXIT_WORLD):
    observations = Observations(dataset, domain_run(dataset, run_name))
    output = observations.run / "world_evaluation/log_replay_gate"
    outcomes = output / "ego_corridor.csv"
    receipt = json.loads((output / "report.json").read_text())
    if receipt["ego_corridor_sha256"] != sha256(outcomes) or receipt["windows_sha256"] != sha256(observations.run / "slots/windows.csv"):
        raise ValueError("The companion map diagnostic requires the original measured replay rows")
    rows = observations.windows.query("split == 'test' and slot_index >= 0")
    table = pd.read_csv(outcomes).set_index("window_id", verify_integrity=True)
    jobs = []
    for number, group in rows.groupby("recording_id"):
        indices = [scene_identity(row) for row in group.itertuples(index=False)]
        departures = table.loc[indices, "remaining_offroad_frames"].to_numpy()
        bad = departures > 0
        jobs.append((dataset, observations.run, int(number), group.slot_index.to_numpy()[bad], departures[bad], len(group)))
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(audit_record, jobs))
    coverage = pd.DataFrame(results).fillna(0)
    coverage.to_csv(output / "opendrive_check.csv", index=False)
    render_replays(observations, rows, table, output)
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("inD", "exiD"))
    main(parser.parse_args().dataset)
