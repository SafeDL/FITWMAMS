"""Fit domain NPC parameters and whole forecast-error draws from Train."""

import argparse
from tools.dataset_paths import world_component

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hierarchical_world_model.src.curved_world import (
    Assets, Control, FORECAST_FRAMES, NPC, forward, gap_proposal, leader_for, occupancy_mask, tangent,
)
from normalizing_flow.src.curved_conditions import Observations, domain_run
from process_dataset.src.curved_slots import CLASSES, FRAMES
from process_dataset.src.geometry import wrap
from process_dataset.src.io_utils import load_config
from tools.artifact_paths import PROJECT_ROOT
from process_dataset.src.recording_split import SEED, sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


def motion(state):
    return np.column_stack((state[:, :3], np.linalg.norm(state[:, 3:5], axis=1), state[:, 5]))


def extract(dataset, run, distance, split, group):
    number, rows = group
    base = Observations(dataset, run)
    actors = np.load(run / "slots/recordings" / f"{number:02d}.npz")["actors"]
    states, errors, gap_rows = [], [], []
    seen = set()
    for row in rows.itertuples(index=False):
        scene, measured, _ = base.scene(number, row.slot_index)
        ids = actors[row.slot_index, :len(scene.route_keys)]
        live = occupancy_mask(scene)
        paths = scene.paths
        for f in range((-row.frame) % 15, FRAMES - FORECAST_FRAMES[-1], 15):
            indices = np.flatnonzero(live[f] & live[f + FORECAST_FRAMES[-1]])
            if len(indices) == 0:
                continue
            current = motion(measured[:len(paths), f])
            for i in indices:
                key = int(ids[i]), f + row.frame
                if key in seen:
                    continue
                seen.add(key)
                model_group = int(scene.classes[i] != 0)
                own = current[i]
                nearby = (np.linalg.norm(current[:, :2] - own[:2], axis=1) <= distance * 1.4) & live[f]
                nearby[i] = False
                peers = np.flatnonzero(nearby)
                rivals = current[peers]
                path = paths[i]
                lead, gap = leader_for(path, own, rivals, scene.size[peers], scene.size[i])
                d, delay = gap_proposal(dataset, scene.graph, path, own, scene.size[i],
                                        [paths[j] for j in peers], rivals, distance_cap=distance)
                acc = float(np.median(measured[i, f:f + 10, 5]))
                if np.isfinite(delay):
                    gap_rows.append((model_group, d, delay, own[3], acc, number))
                if not np.isfinite(delay) or delay > 3.5:
                    states.append((model_group, own[3], lead, gap, acc, number))
                if split == "train" and (key[0] + 7 * key[1] + number) % 17 == 0:
                    prediction = forward(path, own)
                    measured_pose = measured[i, f + FORECAST_FRAMES, :3]
                    axis = tangent(prediction[:, 2])
                    offset = measured_pose[:, :2] - prediction[:, :2]
                    error = np.column_stack((np.sum(offset * axis, axis=1),
                                             axis[:, 0] * offset[:, 1] - axis[:, 1] * offset[:, 0],
                                             wrap(measured_pose[:, 2] - prediction[:, 2])))
                    errors.append(error)
    return np.asarray(states).reshape(-1, 6), np.asarray(errors).reshape(-1, len(FORECAST_FRAMES), 3), np.asarray(gap_rows).reshape(-1, 6)


def domain_config(dataset):
    return load_config(PROJECT_ROOT / "hierarchical_world_model" / dataset / "config.yaml")


def idm_fit(rows, dataset):
    _, speed, leader, gap, acceleration, _ = rows.T
    if len(rows) < 100 or np.isfinite(gap).sum() < 30:
        raise ValueError("Too few Train follow and free-flow points to fit IDM")
    if len(rows) > 80000:
        keep = np.random.default_rng(SEED + 133).choice(len(rows), 80000, replace=False)
        speed, leader, gap, acceleration = (item[keep] for item in (speed, leader, gap, acceleration))
    target = float(np.quantile(speed, .95))
    speed_low, speed_high = domain_config(dataset)["idm_target_speed_bounds_mps"]
    target = float(np.clip(target, speed_low + .1, speed_high - .1))

    def loss(params):
        v0, a, b, headway, minimum = params
        desired = minimum + np.maximum(0, speed * headway + speed * (speed - leader) / (2 * np.sqrt(a * b)))
        fitted = a * (1 - (speed / v0)**4 - (desired / np.maximum(.18, gap))**2)
        return np.clip(fitted, -7.5, 4.) - acceleration

    fit = least_squares(loss, [target, 1.5, 2.0, 1.0, 1.5], bounds=(
        [speed_low, .35, .55, .25, .3], [speed_high, 3.8, 6.5, 3.2, 6.0]), loss="soft_l1", max_nfev=100)
    return fit.x, float(np.abs(fit.fun).mean())


def gap_fit(rows):
    if len(rows) < 15:
        raise ValueError(f"Insufficient Train coverage of mapped interactions for gap fit ({len(rows)})")
    observed = rows[:, 4] >= -.65
    if np.unique(observed).size < 2:
        raise ValueError("Both observed brake and continue proxies are needed to estimate acceptance")
    delay = rows[:, 2]
    candidates = np.arange(.65, 4.01, .10)
    scores = np.asarray([.5 * (np.mean(delay[observed] < cut) + np.mean(delay[~observed] >= cut)) for cut in candidates])
    index = int(scores.argmin())
    return float(candidates[index]), float(scores[index])


def fit(dataset, run, workers):
    base = Observations(dataset, run)
    base.require_log_replay_gate()
    rows = base.windows.query("slot_index >= 0 and split == 'train'").copy()
    rows = rows.sort_values(["recording_id", "frame", "ego_id"])
    jobs = list(rows.groupby("recording_id"))
    distance = domain_config(dataset)["interaction_distance_m"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fn = partial(extract, dataset, run, distance, "train")
        blocks = []
        for (record, _), result in zip(jobs, pool.map(fn, jobs), strict=True):
            blocks.append(result)
            print(f"Train {record:02d}: {len(result[0])} IDM points, {len(result[1])} errors, {len(result[2])} gap points", flush=True)
    actions, errors, gaps = (np.concatenate(item) for item in zip(*blocks))
    if len(errors) < 16:
        raise ValueError("Insufficient Train observations for 16 complete errors")
    ordered = np.argsort(np.linalg.norm(errors[..., :2], axis=-1).max(axis=1), kind="stable")
    drawn = errors[ordered[(len(errors) * (np.arange(16) + .5) / 16).astype(int)]]
    paired = np.stack((drawn, drawn[np.random.default_rng(SEED + 81).permutation(16)]), axis=1)
    models, diagnoses = [], []
    for i in range(2):
        driver = actions[actions[:, 0] == i]
        samples = gaps[gaps[:, 0] == i]
        idm, mae = idm_fit(driver, dataset)
        cutoff, error = gap_fit(samples)
        models.append([*idm.tolist(), cutoff])
        diagnoses.append({"vehicle_group": i, "idm_observations": len(driver), "gap_observations": len(samples),
                          "idm_mae_mps2": mae, "gap_balanced_error": error})
    output = run / "world_assets"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "npc_train_fit.npz"
    np.savez_compressed(path, parameters=models, errors=paired)
    pd.DataFrame(diagnoses).to_csv(output / "npc_train_metrics.csv", index=False)
    report = {
        "dataset": dataset, "source_sha256": sha256(Path(__file__)), "checkpoint_sha256": sha256(path),
        "train_recordings": [int(record) for record, _ in jobs], "train_windows": len(rows),
        "seed": SEED, "forecast_frames": FORECAST_FRAMES.tolist(),
        "error_observations": len(errors), "whole_trajectory_draws": len(paired), "interaction_distance_m": distance,
        "fit": diagnoses,
    }
    (output / "npc_train_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_train_assets(run, thresholds, control=None):
    receipt = json.loads((run / "world_assets/npc_train_fit.json").read_text())
    path = run / "world_assets/npc_train_fit.npz"
    if sha256(path) != receipt["checkpoint_sha256"]:
        raise ValueError("NPC fit checkpoint differs from its receipt")
    if control is None:
        control = Control(boundary_horizon_s=.58) if receipt["dataset"] == "inD" else Control()
    speed = json.loads((world_component(run, "normalizing_flow") / "observations/inputs.json").read_text())["train_speed_limit_mps"]
    with np.load(path) as arrays:
        return Assets(receipt["dataset"], tuple(NPC(*p) for p in arrays["parameters"]),
                      arrays["errors"], speed, *thresholds, receipt["interaction_distance_m"], control)


def main(dataset, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--workers", type=int, default=12)
    params = parser.parse_args(argv)
    fit(dataset, domain_run(dataset, params.run), params.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(CLASSES))
    args, remainder = parser.parse_known_args()
    import sys
    sys.argv[1:] = remainder
    main(args.dataset)
