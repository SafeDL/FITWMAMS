"""Measure how the same physical intake changes observed source marginals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from hierarchical_world_model.exid_ind.curved_qualification import (
    features,
    qualify_background,
    restore_scene,
    supports_generated_ego,
)
from hierarchical_world_model.exid_ind.curved_world import Control
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run, legal
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import world_component


@lru_cache(maxsize=3)
def source(dataset, run):
    return Observations(dataset, run)


def reference_features(reference):
    ego = reference[0]
    angle = float(wrap(ego[-1, 2] - ego[0, 2]))
    stopped = ego[:, 3] < .5
    return {"turn_left_share": float(angle > np.deg2rad(30.)),
            "turn_right_share": float(angle < -np.deg2rad(30.)),
            "focal_start_from_stop_share": float(stopped[0] and not stopped.all()),
            "focal_stops_in_window_share": float(not stopped[0] and stopped.any()),
            "focal_stopped_time_fraction": float(stopped.mean())}


def audit_window(dataset, run, vmax, control, row):
    base = source(dataset, run)
    row = SimpleNamespace(**row)
    scene, state, coord = base.scene(row.recording_id, row.slot_index)
    if not supports_generated_ego(scene):
        return None
    reference = []
    for i, (first, last) in enumerate(scene.activity):
        ix = np.clip(np.arange(FRAMES), first, last)
        rows = state[i, ix]
        reference.append(np.column_stack((rows[:, :3], np.linalg.norm(rows[:, 3:5], axis=1), coord[i, ix, :2])))
    reference = np.asarray(reference)
    initial = legal(scene)
    if initial:
        status = qualify_background(scene, reference, vmax, control=control)
    else:
        status = {"qualified": False, "physical_steps": 0., "world_valid_prefix": False}
    return {"recording_id": row.recording_id, "ego_id": row.ego_id, "frame": row.frame,
            "topology": row.topology, "source": row.cohort, "vru_omitted_context": row.vru_omitted_context,
            "contiguous_slot_count": len(scene.route_keys), "legal_c0": initial,
            "reference_event_risk": row.slot_risk, **features(scene), **reference_features(reference), **status}


def compare(rows, generated, output):
    results = []
    for (kind, topo), group in rows.groupby(["source", "topology"]):
        records = generated[kind].loc[generated[kind].topology.eq(topo)]
        for feature in ("closest_gap_m", "ego_speed_mps", "heavy_share", "reference_event_risk",
                        "turn_left_share", "turn_right_share", "focal_start_from_stop_share",
                        "focal_stops_in_window_share", "focal_stopped_time_fraction"):
            gen = records[feature].dropna()
            for window_type, block in (("all_sampled", group), ("initial_legal", group[group.legal_c0]),
                                       ("background_valid", group[group.qualified])):
                actual = block[feature].dropna()
                results.append({"source": kind, "topology": topo, "feature": feature, "source_support": window_type,
                                "observed_n": len(actual), "generated_n": len(gen), "observed_mean": actual.mean(),
                                "generated_mean": gen.mean(), "observed_median": actual.median(),
                                "generated_median": gen.median(),
                                "wasserstein": wasserstein_distance(actual, gen) if len(actual) and len(gen) else np.nan})
    pd.DataFrame(results).to_csv(output, index=False)


def chosen_group(rows, limit):
    output = []
    for cohort in ("tail", "natural"):
        available = rows.loc[(rows.tail_eligible if cohort == "tail" else rows.split.ne("test")) & rows.split.ne("test")]
        for topo, group in available.groupby("topology"):
            chosen = group.sample(n=min(limit, len(group)), random_state=SEED + topo).copy()
            chosen["cohort"] = cohort
            output.append(chosen)
    return pd.concat(output).sort_values(["recording_id", "slot_index"])


def run(dataset, run, panel, workers, limit, reuse_observed=None):
    base = Observations(dataset, run)
    input_path = world_component(run, "normalizing_flow") / "observations/rows.csv"
    available = pd.read_csv(input_path)
    v_max = json.loads((world_component(run, "normalizing_flow") / "observations/inputs.json").read_text())["train_speed_limit_mps"]
    tail_control, natural_control = (
        Control(**json.loads((panel / f"{kind}.json").read_text()).get("control", {}))
        for kind in ("tail", "natural"))
    if tail_control != natural_control:
        raise ValueError("Compare observed windows under the same controls in both generated cohorts")
    if reuse_observed is None:
        cases = chosen_group(available, limit)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            execution = list(pool.map(partial(audit_window, dataset, run, v_max, tail_control),
                                      cases.to_dict("records"), chunksize=12))
        frame = pd.DataFrame(row for row in execution if row is not None)
    else:
        receipt = json.loads(reuse_observed.with_suffix(".json").read_text())
        earlier = reuse_observed.parent / "tail.json"
        if (receipt["dataset"] != dataset or receipt["scope"] != "Train and Val observed windows"
                or receipt["inputs_sha256"] != sha256(input_path) or receipt["max_windows_per_map_and_cohort"] != limit
                or receipt["panel_receipt_sha256"]["tail"] != sha256(earlier)
                or Control(**json.loads(earlier.read_text()).get("control", {})) != tail_control):
            raise ValueError("Observed evidence must come from the same physical intake and split")
        frame = pd.read_csv(reuse_observed)
    observed = panel / "observed_background_support.csv"
    frame.to_csv(observed, index=False)
    attempts = {}
    for kind in ("tail", "natural"):
        data = pd.read_csv(panel / f"{kind}_attempts.csv").query("selected").set_index("scenario_sha256")
        items = json.loads((panel / f"{kind}_instances.json").read_text())
        with np.load(panel / f"{kind}_references.npz", allow_pickle=False) as traces:
            reference = traces["references"]
        stored = []
        for item, trace in zip(items, reference, strict=True):
            topo = item["scene"]["topology"]
            scene = restore_scene(base.graph_for_topology(topo), item["scene"])
            stored.append({"topology": topo, **features(scene), **reference_features(trace),
                           "reference_event_risk": data.at[item["scenario_sha256"], "reference_event_risk"]})
        attempts[kind] = pd.DataFrame(stored)
    compare(frame, attempts, panel / "observed_generated_same_intake.csv")
    audit = {"dataset": dataset, "scope": "Train and Val observed windows", "max_windows_per_map_and_cohort": limit,
             "inputs_sha256": sha256(input_path), "observed_windows": len(frame),
             "observed_background_valid": int(frame.qualified.sum()), "seed": SEED,
             "observed_support_sha256": sha256(observed),
             "reused_observed_sha256": sha256(reuse_observed) if reuse_observed is not None else None,
             "panel_receipt_sha256": {kind: sha256(panel / f"{kind}.json") for kind in ("tail", "natural")}}
    (panel / "observed_background_support.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("--run", default="traffic_world_relational")
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--reuse-observed", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--window-limit", type=int, default=128)
    args = parser.parse_args()
    folder = domain_run(args.dataset, args.run)
    panel = args.panel or folder / "qualification/risk_calibrated_qualification"
    run(args.dataset, folder, panel, args.workers, args.window_limit, args.reuse_observed)
