"""Freeze planning splits without changing the risk calibration holdout."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from process_dataset.src.lanelet_graph import load_graph, recording_map
from tools.artifact_paths import resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD, evt_directory, world_directory


SEED = 20260926
PLAN = {
    "exiD": {(0, "standard"): (13, 3, 3), (1, "standard"): (14, 3, 3),
             (2, "standard"): (10, 2, 2), (3, "standard"): (6, 1, 1),
             (4, "standard"): (8, 2, 2), (5, "standard"): (3, 1, 1),
             (6, "standard"): (10, 2, 3)},
    "inD": {(1, "standard"): (2, 1, 1), (1, "construction"): (5, 1, 1),
            (2, "standard"): (8, 2, 2), (3, "standard"): (1, 1, 1),
            (4, "standard"): (5, 1, 1)},
}


def sha256(path):
    return hashlib.sha256(resolve_artifact_path(path).read_bytes()).hexdigest()


def freeze(dataset, output, *, source=None, raw=None, revised_geometry=False):
    source = Path(source) if source is not None else evt_directory(dataset) / "recording_protocol.json"
    risk = json.loads(source.read_text())
    if (risk["seed"], risk["frame_rate_hz"], risk["samples_per_window"]) != (SEED, 25, 150):
        raise ValueError("Unexpected frozen EVT seed or sampling protocol")
    grouped, maps = defaultdict(list), {}
    for record, original in sorted(risk["recordings"].items(), key=lambda item: int(item[0])):
        number = int(record)
        spec = recording_map(dataset, original["site"], number, raw=raw, revised_geometry=revised_geometry)
        group = (spec.site, spec.variant)
        grouped[group].append((number, original["split"]))
        if group not in maps:
            graph = load_graph(spec)
            maps[group] = {
                "path": str(spec.path), "sha256": sha256(spec.path), "origin_utm32n": spec.origin,
                "site_speed_limit_mps": spec.speed_limit,
                "lane_speed_limits_mps": sorted({lane.speed_limit for lane in graph.lanes.values()
                                                if lane.speed_limit is not None}),
                "unrestricted_lane_count": sum(lane.attributes.get("speed_limit") == "none" for lane in graph.lanes.values()),
                "drivable_lanes": len(graph.lanes), "longitudinal_edges": graph.graph.number_of_edges(),
                "lateral_edges": graph.lateral.number_of_edges(), "right_of_way_rules": len(graph.priorities),
                "right_of_way_pairs": len(graph.priority_pairs),
                "excluded_lanelets_by_subtype": {
                    str(subtype) if subtype is not None else "unspecified": list(graph.excluded.values()).count(subtype)
                    for subtype in sorted(set(graph.excluded.values()), key=str)
                },
            }
            if revised_geometry:
                maps[group]["filled_internal_seam_areas_m2"] = sorted(hole.area for hole in graph.filled_seams)
                maps[group]["mapped_exit_lanelets"] = sorted(graph.exits)
    if set(grouped) != set(PLAN[dataset]):
        raise ValueError("Frozen recording strata differ from the plan")
    rng = np.random.default_rng(SEED)
    result = {
        "dataset": dataset, "seed": SEED, "frame_rate_hz": 25, "samples_per_window": 150,
        "evt_recording_protocol_sha256": sha256(source),
        "split_algorithm": "sorted recording IDs permuted per sorted site and map variant with numpy default_rng",
        "recordings": {}, "strata": [],
    }
    if revised_geometry:
        result["revised_geometry"] = True
    for site, variant in sorted(grouped):
        group = (site, variant)
        n_train, n_val, n_test = PLAN[dataset][group]
        test = [number for number, split in grouped[group] if split == "test"]
        available = [number for number, split in grouped[group] if split == "train_val"]
        if len(test) != n_test or len(available) != n_train + n_val or len(test) + len(available) != len(grouped[group]):
            raise ValueError(f"Incorrect frozen split for {dataset} site {site} variant {variant}")
        shuffled = rng.permutation(available).tolist()
        assignments = {"train": sorted(shuffled[:n_train]), "val": sorted(shuffled[n_train:]), "test": test}
        for split, numbers in assignments.items():
            for number in numbers:
                result["recordings"][str(number)] = {"site": site, "variant": variant, "split": split}
        result["strata"].append({"site": site, "variant": variant, "map": maps[group], **assignments})
    result["counts"] = {split: sum(row["split"] == split for row in result["recordings"].values())
                        for split in ("train", "val", "test")}
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text() != serialized:
        raise ValueError(f"Existing frozen recording split differs: {output}")
    if not output.exists():
        with output.open("x") as stream:
            stream.write(serialized)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(PLAN))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or world_directory(args.dataset, MAPPED_EXIT_WORLD) / "recording_split.json"

    print(freeze(args.dataset, path, revised_geometry=path.parent == world_directory(args.dataset, MAPPED_EXIT_WORLD))["counts"])
