"""Verify paired native nuPlan development evidence for the three released policies."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from ads.common.randomness import PolicyRandomContext
from ads.flow_planner.policy import ASSETS, FIELD_NAMES
from ads.flow_planner.rounD.conditional_repair import ARM_NAMES, OFFICIAL, RECIPES, load_policy, release
from ads.flow_planner.rounD.experiment_paths import TRAINING
from ads.flow_planner.rounD.training_batches import NATIVE, NATIVE_MANIFEST
from process_dataset.rounD.config import SEED
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import read_artifact_json, read_experiment_json

NATIVE_WINDOWS = 2979
METRICS = ("ade_first_1_5_s_m", "ade_m", "fde_m")


def source_samples():
    doc = read_experiment_json(NATIVE_MANIFEST)
    if doc["status"] != "passed":
        raise ValueError("Native retention materials have not passed their audit")
    output = []
    for row in doc["scenes"]["development"]:
        path = NATIVE / "development" / Path(row["path"]).name
        if sha256(path) != row["sha256"] or row["source"]["purpose"] != "development":
            raise ValueError(f"Native development retention asset changed: {path}")
        with np.load(path, allow_pickle=False) as payload:
            features = {key: payload[key].copy() for key in FIELD_NAMES.values() if key in payload}
            reference = payload["ego_agent_future"].copy()
        output.append((row["scene_id"], features, reference))
    return output


def output_file(arm):
    folder = TRAINING if arm == OFFICIAL else TRAINING / RECIPES[arm]
    return folder / f"native_{arm}.csv"


def verify():
    weights, _ = release()
    if NATIVE_MANIFEST.is_file():
        manifest_hash = sha256(NATIVE_MANIFEST)
        expected_ids = [row["scene_id"] for row in read_artifact_json(NATIVE_MANIFEST)["scenes"]["development"]]
        if len(set(expected_ids)) != NATIVE_WINDOWS or len(expected_ids) != NATIVE_WINDOWS:
            raise ValueError("The fixed native development cohort changed")
    else:
        manifest_hash = None
        expected_ids = None
    results = {}
    for arm in ARM_NAMES:
        table = output_file(arm)
        receipt = read_artifact_json(table.with_suffix(".json"))
        if manifest_hash is None:
            manifest_hash = receipt["manifest_sha256"]
        if (receipt["arm"] != arm or receipt["weights_sha256"] != weights[arm]
                or receipt["manifest_sha256"] != manifest_hash or receipt["seed"] != SEED
                or receipt["road_conflict_forecast"] is not None
                or receipt["outcomes_sha256"] != sha256(table)):
            raise ValueError(f"Invalid native regression receipt for {arm}")
        with table.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        errors = {metric: np.array([float(row[metric]) for row in rows]) for metric in METRICS}
        row_ids = [row["scene_id"] for row in rows]
        if expected_ids is None:
            if len(row_ids) != NATIVE_WINDOWS or len(set(row_ids)) != NATIVE_WINDOWS:
                raise ValueError("The fixed native development cohort changed")
            expected_ids = row_ids
        if row_ids != expected_ids or not all(np.isfinite(v).all() for v in errors.values()):
            raise ValueError(f"Invalid native regression windows for {arm}")
        results[arm] = {name: float(values.mean()) for name, values in errors.items()}
    return results


def execute(output, device):
    if "nuplan_eval" not in str(Path(torch.__file__).resolve()):
        raise ValueError("Use the nuplan_eval environment for native verification")
    sys.path.insert(0, str(ASSETS / "nuplan_eval_packages"))
    samples = source_samples()
    if len(samples) != NATIVE_WINDOWS:
        raise ValueError("The fixed native development cohort changed")
    output.mkdir(parents=True, exist_ok=False)
    for arm in ARM_NAMES:
        policy = load_policy(arm, device)
        with (output / f"{arm}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("scene_id", *METRICS))
            writer.writeheader()
            for start in range(0, len(samples), 36):
                batch = samples[start:start + 36]
                inputs = [{"features": x} for _, x, _ in batch]
                pairs = [(PolicyRandomContext("flow_planner", SEED, "development", key), 0) for key, _, _ in batch]
                with torch.inference_mode():
                    predictions = policy.native_sample(inputs, pairs)[..., :2].cpu().numpy()
                for (key, _, target), trajectory in zip(batch, predictions):
                    errors = np.linalg.norm(trajectory - target[:, :2], axis=-1)
                    if not np.isfinite(errors).all():
                        raise FloatingPointError(f"Nonfinite native error for {arm} / {key}")
                    writer.writerow(dict(scene_id=key, ade_first_1_5_s_m=float(errors[:15].mean()),
                                         ade_m=float(errors.mean()), fde_m=float(errors[-1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output is not None:
        execute(args.output, args.device)
    else:
        print(verify())
