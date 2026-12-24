"""Projected, symmetric pure-weight fine-tuning of the exiD CaRL highway Base."""

import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.carl.base_adaptation import aligned
from ads.carl.exiD.highway_base import ROOT, read
from ads.carl.exiD.ramp_cohort import TASKS
from ads.carl.exiD.training_inputs import load_batch
from ads.carl.repair_objective import actor
from ads.common.new_ads_cases import freeze
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import (
    resolve_artifact_path,
)

UPDATES = 250
STABILITY_SEEDS = (SEED + 1, SEED + 2)
STABILITY_OUTPUT = ROOT / "repair/seed_stability"
FEATURE_KEYS = ("bev_semantics", "measurements", "value_measurements")
KEEP_BUCKETS = ("high_speed_cruise", "following_brake", "curved_ramp", "edge_recovery")


def cyclic(size, count, rng):
    if not size:
        raise ValueError("Training stratum has no samples")
    return np.concatenate([rng.permutation(size) for _ in range((count + size - 1) // size)])[:count]


def recorded_stream(input_folder):
    """Keep only sampled Train examples, with their original reconstruction digests."""
    folder = ROOT / "repair/recorded_keep"
    folder.mkdir(parents=True, exist_ok=True)
    index = ROOT / "base_adaptation/training_examples.csv"
    cohort = ROOT / "base_adaptation/train_cohort.json"
    train = read(cohort)["selected"]
    allowed = {r["instance_id"] for r in train if r["split"] == "train"}
    table = pd.read_csv(index)
    if len(allowed) != 5600 or set(table.instance_id) != allowed:
        raise ValueError("Recorded keep inputs differ from the admitted Train cohort")
    rng = np.random.default_rng(SEED)
    streams, rows = [], []
    for task in TASKS:
        # Alternate factual and near-boundary recovery on every maneuver.
        for recovery in (False, True):
            part = table.loc[table.task.eq(task) & table.edge_recovery.eq(recovery)].to_dict("records")
            draws = cyclic(len(part), UPDATES, rng)
            streams.append([part[i]["file"] for i in draws])
            for i in sorted(set(draws)):
                item = part[i]
                filename = item["file"]
                path = folder / filename
                if not path.exists():
                    if input_folder is None or sha256(input_folder / filename) != item["sha256"]:
                        raise ValueError(f"Rebuilt input required for {filename}")
                    shutil.copyfile(input_folder / filename, path)
                if sha256(path) != item["sha256"]:
                    raise ValueError(f"Recorded input changed at {path}")
                rows.append(item)
    result = folder / "roster.json"
    freeze(
        result,
        {
            "source_sha256": sha256(index),
            "train_sha256": sha256(cohort),
            "selected": rows,
            "draws": [list(d) for d in zip(*streams, strict=True)],
        },
    )
    return read(result)


def schedule(material, obs_draws, replay, *, seed=SEED, output=ROOT / "repair"):
    anchors = material["anchors"]
    lookup = {r["file"]: r for r in anchors}
    if len(lookup) != len(anchors):
        raise ValueError("Training examples must have unique source files")
    available = defaultdict(lambda: defaultdict(list))
    by_case = defaultdict(list)
    cases = {r["instance_id"]: r for r in material["cases"]}
    for r in anchors:
        if sha256(Path(r["file"])) != r["sha256"]:
            raise ValueError(f"Training input digest differs: {r['file']}")
        identity, bucket = r["instance_id"], r["bucket"]
        if bucket in ("yield", "clear"):
            if identity not in cases:
                raise ValueError("Unselected correction case")
            alt = r.get("alternative")
            if alt:
                other = lookup[alt]
                if (
                    other["instance_id"] != identity
                    or other["frame"] != r["frame"]
                    or other["bucket"] == bucket
                    or other.get("alternative") != r["file"]
                ):
                    raise ValueError("Alternative directions do not share one intervention onset")
                if bucket == "yield":
                    with np.load(resolve_artifact_path(r["file"])) as left, np.load(resolve_artifact_path(alt)) as right:
                        for field in FEATURE_KEYS:
                            np.testing.assert_array_equal(left[field][0], right[field][0])
                        for field in ("initial", "length", "hold"):
                            np.testing.assert_array_equal(left[field], right[field])
            by_case[identity].append(r)
        elif bucket in KEEP_BUCKETS:
            available[bucket][identity].append(r["file"])
        else:
            raise ValueError(f"Unexpected training group {bucket}")
    if set(by_case) != set(cases):
        raise ValueError("Missing executed correction labels")
    rng = np.random.default_rng(seed + 1)
    native_draws = cyclic(len(replay), UPDATES * 16, rng).reshape(UPDATES, 16)
    keys = sorted(cases)
    case_draws = cyclic(len(keys), UPDATES * 12, rng).reshape(UPDATES, 12)
    streams = []
    for bucket in KEEP_BUCKETS:
        group = available[bucket]
        identities = sorted(group)
        stream = []
        for idx in cyclic(len(identities), UPDATES * 2, rng):
            files = group[identities[idx]]
            stream.append(str(rng.choice(files)))
        streams.append(np.asarray(stream).reshape(UPDATES, 2))
    keep, correction = [], []
    for i in range(UPDATES):
        keep.append(
            {
                "native": native_draws[i].tolist(),
                "recorded": obs_draws[i],
                "generated": [str(f) for stream in streams for f in stream[i]],
            }
        )
        selected = []
        for slot, j in enumerate(case_draws[i]):
            options = by_case[keys[j]]
            onset = min(r["frame"] for r in options)
            if slot % 4 != 3:
                options = [r for r in options if r["frame"] == onset]
            row = options[int(rng.integers(len(options)))]
            selected.append(row["file"])
        correction.append(selected)
    freeze(output / "keep_stream.json", {"seed": seed, "draws": keep})
    freeze(output / "correction_stream.json", {"seed": seed, "draws": correction})
    return lookup, keep, correction


def execution_loss(network, files, device, assets, teacher=None):
    batch = load_batch(Path(), [resolve_artifact_path(f) for f in files], device)
    features = {k: batch[k].flatten(0, 1) for k in FEATURE_KEYS}
    actions, distribution = actor(network, features)
    actions = actions.reshape(-1, 2, 2)
    scaled = (actions - batch["target"]) * actions.new_tensor([1.0, 9.0])
    command = F.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=0.1, reduction="none").mean((1, 2))
    traj = aligned(
        actions, batch["initial"], batch["hold"], batch["length"], assets.control, assets.speed_limit
    )
    delta = (traj - batch["future"]) * actions.new_tensor([1.0, 8.0, 15.0, 3.0])
    pose = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.1, reduction="none").mean((1, 2))
    cost = command + pose
    if teacher is not None:
        with torch.no_grad():
            _, reference = actor(teacher, features)
        kl = torch.distributions.kl_divergence(reference, distribution).reshape(len(files), -1).mean(1)
        cost = cost + 0.01 * kl
    return cost


def verify_alignment(anchors, assets, manifest):
    """Replay the labels through the train-time dynamics and compare all five states."""
    errors = defaultdict(list)
    for i in range(0, len(anchors), 32):
        group = anchors[i : i + 32]
        batch = load_batch(Path(), [resolve_artifact_path(r["file"]) for r in group], "cpu")
        result = aligned(
            batch["target"],
            batch["initial"],
            batch["hold"],
            batch["length"],
            assets.control,
            assets.speed_limit,
        )
        actual = batch["future"]
        torch.testing.assert_close(result, actual, rtol=0.0, atol=3e-5)
        for r, delta in zip(group, (result - actual).abs().amax(1).numpy(), strict=True):
            errors[r["bucket"]].append(delta)
    freeze(
        ROOT / "repair/execution_alignment.json",
        {
            "materials_sha256": sha256(manifest),
            "training_dynamics_sha256": sha256(Path(aligned.__code__.co_filename)),
            "coordinates": ["local_x_m", "local_y_m", "yaw_rad", "speed_mps"],
            "groups": {
                key: {
                    "anchors": len(values),
                    "physics_steps": 5 * len(values),
                    "max_abs_error": np.max(values, axis=0).tolist(),
                }
                for key, values in sorted(errors.items())
            },
        },
    )


def correction_loss(network, files, by_file, device, assets, direction_weight, case_weights):
    losses = execution_loss(network, files, device, assets)
    paired = [i for i, file in enumerate(files) if by_file[file].get("alternative")]
    if paired:
        other = [by_file[files[i]]["alternative"] for i in paired]
        second = execution_loss(network, other, device, assets)
        first = losses[paired]
        target = torch.minimum(first, second)
        for pos, i in enumerate(paired):
            r = by_file[files[i]]
            preference = r.get("preference", 0)
            if preference not in (-1, 0, 1):
                raise ValueError("Undefined directional evidence")
            if preference:
                preferred = first[pos] if (preference < 0) == (r["bucket"] == "yield") else second[pos]
                target = target.index_add(
                    0, torch.tensor([pos], device=device), (direction_weight * preferred).view(1)
                )
        losses = losses.index_copy(0, torch.tensor(paired, device=device), target)
    return (losses * losses.new_tensor([case_weights[by_file[f]["instance_id"]] for f in files])).mean()








