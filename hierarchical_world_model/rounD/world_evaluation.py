"""Load and verify the frozen roundabout world and choose controlled stimuli."""

from functools import lru_cache
import hashlib
import json

import numpy as np

from ads.common.instances import file_hash
from hierarchical_world_model.rounD.world import Control, NPC, WorldAssets, leader_for, merge_gap
from normalizing_flow.rounD.conditions import observed_frames
from process_dataset.rounD.config import HISTORY, RESULTS, SEED, WORK
from process_dataset.rounD.road import RoundaboutRoadGraph
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import relocated_source_digest, resolve_artifact_path

DIRECTORY = RESULTS / "world_assets"
WORLD_SOURCES = (
    "process_dataset/rounD/config.py", "process_dataset/rounD/road.py",
    "process_dataset/shared/geometry.py", "tools/dataset_paths.py",
    "hierarchical_world_model/rounD/world.py", "normalizing_flow/rounD/conditions.py",
    "diffusion/rounD/reference.py", "hierarchical_world_model/rounD/world_evaluation.py",
    "hierarchical_world_model/rounD/calibration.py", "hierarchical_world_model/rounD/reference_feasibility.py",
)


def scene_seed(event_id):
    return (SEED + int(hashlib.sha256(event_id.encode()).hexdigest()[:12], 16)) % 2 ** 63


@lru_cache(maxsize=1)
def graph():
    return RoundaboutRoadGraph()


@lru_cache(maxsize=1)
def npc_fit():
    with np.load(WORK / "npc_calibration.npz") as fit:
        return {key: fit[key] for key in fit.files}


def assets(settings, thresholds):
    fit = npc_fit()
    return WorldAssets(fit["errors"], NPC(*map(float, fit["parameters"])), settings, *thresholds)


def verify_frozen():
    frozen = DIRECTORY / "frozen.json"
    data = json.loads(frozen.read_text())
    checks = list(data["artifact_sha256"].items())
    checks.extend((ROOT / name, digest) for name, digest in data["world_sources"].items())
    verified = {}
    for name, expected in checks:
        path = resolve_artifact_path(name)
        if path not in verified:
            verified[path] = file_hash(path)
        if path.suffix == ".py":
            expected = relocated_source_digest(path, expected)
        if verified[path] != expected:
            raise ValueError(f"Frozen world dependency changed at {path}")
    return data, assets(Control(**data["control"]), data["deviation_thresholds"])


def initial_stimuli(row, scene, ref):
    circulate = frozenset(scene.graph.circulating)
    size = scene.size
    count = len(scene.routes)
    present = observed_frames(row)[:count, HISTORY:]
    tests = {}
    for frame in range(10, 66, 5):
        states = np.column_stack((ref[:, frame, :4], np.zeros(count)))
        ego = states[0]
        if "entry_acceleration" not in tests:
            distance, arrival, other = merge_gap(scene.paths[0], ego, scene.paths[1:], states[1:], circulate)
            if 4 < distance < 15 and 0.2 < arrival < 2.3 and ego[3] < 10 and other >= 0 and present[other + 1, frame]:
                tests["entry_acceleration"] = (frame, other + 1)
        if "circulating_brake" not in tests and scene.paths[0].lane(ref[0, frame, 4]) in circulate:
            for i, other in enumerate(states[1:], 1):
                other_velocity, gap = leader_for(scene.paths[i], other, states[:1], size[:1], size[i])
                if present[i, frame] and 4 < gap < 16 and other[3] >= 4 and ego[3] >= 5 and other[3] > .72 * ego[3]:
                    tests["circulating_brake"] = (frame, i)
                    break
    return tests


def pick_threshold(roll):
    return (max(1.6, min(1.85, float(roll.ego_delta_p99_m.quantile(.97)))),
            max(2.3, min(2.5, float(roll.ego_speed_delta_p99_mps.quantile(.97)))))
