"""Freeze policy-independent natural-window admission cohorts."""

import hashlib
import json
from itertools import cycle

import numpy as np

from hierarchical_world_model.exid_ind.curved_world import tangent
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED
from tools.artifact_paths import read_experiment_json

TASKS = {"inD": ("through", "left", "right"), "exiD": ("free_mainline", "merge", "exit")}


def freeze(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload and read_experiment_json(path) != payload:
            raise ValueError(f"Frozen input differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def observed_constraint(poses, speed, present, size, *, crossing):
    """Visible same-lane leader or imminent lateral conflict under current motion."""
    if len(size) <= 1:
        return np.zeros(len(speed), bool)
    front = tangent(poses[0, :, 2])
    normal = tangent(poses[0, :, 2] + np.pi / 2)
    delta = poses[1:, :, :2] - poses[0, :, :2]
    ahead = (delta * front).sum(axis=-1)
    lateral = abs((delta * normal).sum(axis=-1))
    heading = abs(wrap(poses[1:, :, 2] - poses[0, :, 2]))
    clearance = (size[0, 1] + size[1:, 1, None]) / 2 + 0.75
    lead = (ahead > 0.0) & (ahead < 2.2 * speed[0] + 6.0) & (lateral < clearance) & (heading < 0.35)
    if crossing:
        velocity = speed[..., None] * tangent(poses[..., 2])
        relative = velocity[1:] - velocity[0]
        approach = -(delta * relative).sum(axis=-1)
        t = np.clip(approach / np.maximum(np.square(relative).sum(axis=-1), 0.001), 0.0, 2.0)
        gap = np.linalg.norm(delta + t[..., None] * relative, axis=-1)
        lead |= (heading >= 0.35) & (ahead >= -2.0) & (approach > 0.0) & (gap < 4.0)
        lead |= (heading >= 0.35) & (ahead >= -2.0) & (np.linalg.norm(delta, axis=-1) < 6.0)
    return (lead & present[1:]).any(axis=0)


def choose(rows, task, cap=32):
    groups = {}
    for row in rows:
        if row["task"] == task:
            groups.setdefault((row["site_id"], row["variant"]), []).append(row)
    for bucket in groups.values():
        bucket.sort(key=lambda row: hashlib.sha256(f"{SEED}/{row['instance_id']}".encode()).digest())
    selected = []
    for key in cycle(sorted(groups)):
        if groups[key]:
            selected.append(groups[key].pop(0))
        if len(selected) == cap or not any(groups.values()):
            break
    return selected
