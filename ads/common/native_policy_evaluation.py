"""Paired evaluation of the frozen native baseline and pure-weight arms."""

import json

import numpy as np
import pandas as pd
from shapely.geometry import Point

from ads.common.cross_domain_admission import (
    content_digest,
    paired_endpoints,
    transitions,
)
from ads.common.new_ads_cases import freeze
from process_dataset.exid_ind.curved_slots import decode_route, in_context
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import sha256

ARMS = ("Base", "Natural-Keep-Only", "Pure-Weight Tail-Repaired")
DEVELOPMENT_COUNT = {"inD": 320, "exiD": 448}
REGRESSION_COUNT = {"inD": 1813, "exiD": 23703}


def context(meta, world, dataset):
    if (
        not world.present[0, 1:].all()
        or meta.get("omitted_count", 0)
        or meta.get("vru_omitted_context", False)
    ):
        return "unknown_or_omitted"
    if "neighbor_context" in meta:
        return meta["neighbor_context"]
    scene = world.scene
    states = world.trace[0]
    route = scene.paths[0]
    lane = route.lane(scene.initial_s()[0])
    ids = [
        (i, states[i], decode_route(scene.route_keys[i]), bool(world.present[0, i]))
        for i in range(1, world.count)
    ]
    return in_context(states[0], lane, ids, dataset, not all(item[-1] for item in ids))


def target_lane_context(world, dataset, source_context):
    """Receiving lane at intake, using the common route and visible actors."""
    scene = world.scene
    lanes, changes = decode_route(scene.route_keys[0])
    path = scene.paths[0]
    station = world.references[0, :, 4]
    first, last = np.searchsorted(path.lane_end, station[[0, -1]], side="right").clip(0, len(lanes) - 1)
    target = next((lanes[i + 1] for i in range(first, last) if changes[i] >= 0), None)
    if target is None and dataset == "exiD":
        origin = scene.graph.lanes[lanes[first]].role
        role = "through" if origin == "onramp" else "offramp" if origin == "through" else None
        target = next((k for k in lanes[first + 1 : last + 1] if scene.graph.lanes[k].role == role), None)
    if target is None:
        return source_context
    if source_context == "unknown_or_omitted" or not world.present[0, 1:].all():
        return "unknown_or_omitted"
    lane = scene.graph.lanes[target]
    ego = world.trace[0, 0, :3]
    station, _, heading = lane.path.to_frenet(ego)
    # A receiving segment which has not yet drawn alongside the ego
    # cannot support a front/rear label at this intake time.
    if not (0 < station < lane.path.s[-1]) or abs(heading) > 0.65:
        return "unknown_or_omitted"
    side = []
    for pose in world.trace[0, 1:, :3]:
        if lane.polygon.covers(Point(*pose[:2])):
            at, _, heading = lane.path.to_frenet(pose)
            if abs(heading) <= 0.65:
                side.append(at > station)
        elif abs(wrap(pose[2] - ego[2])) < 0.65:
            # Near a target lanelet end, adjacent longitudinal segments
            # may contain relevant traffic. Preserve that ambiguity.
            at, d, _ = lane.path.to_frenet(pose)
            if (at <= 0 or at >= lane.path.s[-1]) and abs(d) <= 2.35:
                return "unknown_or_omitted"
    return ("none", "front_only", "rear_only", "both")[int(any(side)) + 2 * int(any(not v for v in side))]


def summarize(dataset, stage, purpose, *, root):
    output = root / stage / "development" if purpose == "development" else root / "independent"
    counts = dict.fromkeys(("tail", "natural"), DEVELOPMENT_COUNT[dataset])
    if purpose == "final_test":
        counts = dict.fromkeys(
            counts, json.loads((output / "sealed_panel.json").read_text())["pairs_per_layer"]
        )
        counts["recorded"] = REGRESSION_COUNT[dataset]
    tables = {}
    for arm in ARMS:
        folder = output / "windows" / arm
        protocol = json.loads((folder / "protocol.json").read_text())
        table = pd.DataFrame(
            json.loads(p.read_text()) for p in folder.glob("*.json") if p.name != "protocol.json"
        )
        if table.source.value_counts().to_dict() != counts or set(table.protocol) != {
            content_digest(protocol)
        }:
            raise ValueError(f"Unfinished {purpose} panel for {arm}")
        if table[["maneuver", "neighbor_context", "target_lane_context"]].isna().any().any():
            raise ValueError("Each paired window requires complete maneuver and context labels")
        table = table.set_index("instance_id", verify_integrity=True).sort_index()
        matched = [
            "source",
            "root_sha256",
            "exogenous_sha256",
            "maneuver",
            "neighbor_context",
            "target_lane_context",
        ]
        if tables and not table[matched].equals(tables["Base"][matched]):
            raise ValueError("Identity or random stream differs between arms")
        table.to_csv(output / (arm + ".csv"))
        tables[arm] = table
    result, strata, recordings = {}, [], []
    for source in counts:
        metrics = {}
        candidate = tables[ARMS[2]].query("source == @source")
        for arm in ARMS[:2]:
            before = tables[arm].loc[candidate.index]
            metrics[arm] = {
                "endpoints": paired_endpoints(before, candidate),
                "transitions": transitions(before, candidate),
            }
            if source == "recorded":
                for recording, group in before.groupby("recording_id"):
                    paired = candidate.loc[group.index]
                    common_safe = ~group.violation & ~paired.violation
                    row = {
                        "recording_id": int(recording),
                        "reference": arm,
                        "windows": len(group),
                        "common_safe": int(common_safe.sum()),
                        "common_safe_progress_change_m": (paired.progress_m - group.progress_m)[
                            common_safe
                        ].mean(),
                    }
                    for endpoint in ("violation", "collision", "offroad"):
                        a, b = group[endpoint], paired[endpoint]
                        row.update(
                            {
                                endpoint + "_before": int(a.sum()),
                                endpoint + "_after": int(b.sum()),
                                endpoint + "_eliminated": int((a & ~b).sum()),
                                endpoint + "_added": int((~a & b).sum()),
                            }
                        )
                    recordings.append(row)
            for dims in (
                ["maneuver"],
                ["neighbor_context"],
                ["target_lane_context"],
                ["maneuver", "target_lane_context"],
            ):
                for key, group in before.groupby(dims, dropna=False):
                    repaired = candidate.loc[group.index]
                    summary = {
                        "layer": source,
                        "versus": arm,
                        "dimensions": "+".join(dims),
                        "group": str(key),
                        "n": len(group),
                    }
                    for endpoint in ("violation", "offroad", "collision"):
                        a, b = group[endpoint].astype(bool), repaired[endpoint].astype(bool)
                        summary.update(
                            {
                                f"{endpoint}_both": int((a & b).sum()),
                                f"{endpoint}_eliminated": int((a & ~b).sum()),
                                f"{endpoint}_added": int((~a & b).sum()),
                                f"{endpoint}_neither": int((~a & ~b).sum()),
                            }
                        )
                    strata.append(summary)
        result[source] = metrics
    if recordings:
        pd.DataFrame(recordings).to_csv(output / "per_recording.csv", index=False)
    pd.DataFrame(strata).to_csv(output / "paired_strata.csv", index=False)
    freeze(
        output / "paired_results.json",
        {
            "counts": counts,
            "statistics": result,
            "tables": {arm: sha256(output / (arm + ".csv")) for arm in ARMS},
        },
    )
    return result
