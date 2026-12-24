"""Seal Gate A recorded windows and verify the existing generated diagnostic panel."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from hierarchical_world_model.rounD.fixed_interaction_evaluation import (
    configuration,
    freeze_or_verify,
)
from hierarchical_world_model.rounD.followup_interaction_regression import (
    FROZEN,
    freeze,
)
from hierarchical_world_model.rounD.generated_panel import OUTPUT as GENERATED
from hierarchical_world_model.rounD.interaction_evaluation import (
    measured_geometry,
    recorded_motion,
)
from hierarchical_world_model.rounD.qualification import qualify
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.conditions import (
    Scene,
    observation,
    observed_frames,
    read_events,
)
from process_dataset.rounD.config import HISTORY, RESULTS, SEED, WORK, N
from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import read_experiment_json, resolve_artifact_path

OUTPUT = RESULTS / "gate_a"
PANEL = OUTPUT / "panel.json"
STORAGE = WORK / "gate_a_recorded"


def approved_world():
    if os.environ.get("FITWMAMS_ROUND_RUN", "traffic_world") != "traffic_world":
        raise ValueError("Select FITWMAMS_ROUND_RUN=traffic_world")
    approval = RESULTS / "world_evaluation/world_result.json"
    gate = read_experiment_json(approval)
    if gate["status"] != "pass" or gate["world_freeze_sha256"] != freeze():
        raise ValueError("world evaluation has not approved this world")
    for name, sha256 in gate["evidence_sha256"].items():
        target = ROOT / name if name.startswith("results/") else RESULTS / name
        if file_hash(target) != sha256:
            raise ValueError(f"world evaluation evidence has changed: {name}")
    return gate


def recorded_reference(scene, state, coordinates):
    """Use the source track and its existing connected boundary continuation."""
    truth = recorded_motion(state, scene)
    coords = coordinates[:len(scene.routes), HISTORY:HISTORY + N, :2].transpose(1, 0, 2)
    return np.concatenate((truth[..., :4], coords), axis=-1).transpose(1, 0, 2), truth


def candidate(row):
    scene, state, coordinates = observation(row, graph())
    observed = observed_frames(row)[:len(scene.routes), HISTORY:HISTORY + N].T
    reference, truth = recorded_reference(scene, state, coordinates)
    control, _, _, _ = configuration()
    admission = qualify(scene, reference, control, diagnostics=True)
    index = np.flatnonzero(observed[:, 0])
    route = scene.paths[0]
    human_s = route.to_frenet(truth[index[[0, -1]], 0, :3])[:, 0]
    measured = measured_geometry(scene, truth, observed)
    frames = np.arange(N)[:, None]
    active = (frames >= scene.activity[:, 0]) & (frames <= scene.activity[:, 1])
    result = {"event_id": row.event_id, "recording_id": int(row.recording_id), "topology": int(row.topology),
              "qualified": bool(admission["qualified"]), "reasons": ";".join(admission["reasons"]),
              "qualification_steps": int(admission["physical_steps"]), "human_collision": bool(measured["collision"]),
              "human_offroad": bool(measured["offroad"]), "human_progress_m": float(human_s[-1] - human_s[0]),
              "human_observed_frames": len(index), "omitted_context": int(row.omitted_context),
              "continued_background_frames": int((active[:, 1:] & ~observed[:, 1:]).sum()),
              "initial_speed_mps": float(scene.physical[0, 3])}
    if not result["qualified"]:
        return result, None
    path = STORAGE / f"{row.event_id}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, routes=[" ".join(map(str, r)) for r in scene.routes], anchors=scene.anchors,
                        physical=scene.physical, activity=scene.activity, reference=reference, history=state[:, :HISTORY])
    temp.replace(path)
    entry = {"instance_id": row.event_id, "physical_key": physical_key(scene), "source": "recorded",
             "recording_id": int(row.recording_id), "path": str(path.relative_to(ROOT)), "sha256": file_hash(path),
             "human_collision": result["human_collision"], "human_offroad": result["human_offroad"],
             "human_progress_m": result["human_progress_m"], "omitted_context": result["omitted_context"]}
    return result, entry


def load_entry(item):
    path = resolve_artifact_path(item["path"], base=ROOT)
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"Gate A scene changed: {path}")
    with np.load(path) as data:
        routes = tuple(tuple(map(int, r.split())) for r in data["routes"])
        scene = Scene(routes, data["anchors"], data["physical"], graph(), data["activity"])
        if physical_key(scene) != item["physical_key"]:
            raise ValueError(f"Gate A root identity changed: {path}")
        history = data.get("history", None)
        return dict(item, policy_mode="development", policy_seed=SEED, history=history), scene, data["reference"]


def load_panel():
    approved_world()
    panel = read_experiment_json(PANEL)
    for path, digest in panel["sha256"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"Sealed Gate A panel dependency changed: {path}")
    return panel


def prepare(workers):
    approved_world()
    if PANEL.is_file():
        return load_panel()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    STORAGE.mkdir(parents=True, exist_ok=True)
    generated = GENERATED / "sealed.json"
    seal = read_experiment_json(generated)
    if seal["qualification_uses_ads"] or seal["world_freeze_sha256"] != freeze_or_verify():
        raise ValueError("Generated panel qualification does not match world qualification/C")
    strata = {population: seal["strata"][population]["cases"] for population in ("tail", "natural")}
    for population, cases in strata.items():
        if len(cases) != 256 or not all(item["world_valid_prefix"] for item in cases):
            raise ValueError(f"Generated {population} panel did not pass physical admission")
    rows = read_events().query('split == "test"')
    entries, metrics = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        events = [SimpleNamespace(**row) for row in rows.to_dict("records")]
        for index, (metric, entry) in enumerate(pool.map(candidate, events, chunksize=8), 1):
            metrics.append(metric)
            if entry is not None:
                entries.append(entry)
            if index % 512 == 0 or index == len(events):
                print(f"Gate A recording qualification: {index}/{len(events)}, accepted {len(entries)}", flush=True)
    if {case["recording_id"] for case in entries} != set(rows.recording_id):
        raise ValueError("At least one held-out recording has no executable window")
    audit = OUTPUT / "recording_admission.csv"
    pd.DataFrame(metrics).to_csv(audit, index=False)
    inputs = [FROZEN, generated, audit, Path(__file__).resolve()]
    write_json(PANEL, {"seed": SEED, "groups": {"recorded": entries, **strata},
                       "raw_recorded_windows": len(events), "qualification_uses_ads": False,
                       "sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in inputs}})
    return load_panel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    prepare(parser.parse_args().workers)
