"""Decode staged Flow roots and validate the released Flow Planner baseline."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ads.common.instances import file_hash
from ads.flow_planner.rounD.experiment_paths import FROZEN
from normalizing_flow.rounD.staged_flow import C0_DIM, K_DIM, SLOTS
from tools.artifact_paths import read_artifact_json

GATE_A = FROZEN / "gate_a"


@dataclass(frozen=True)
class Latents:
    structure: float
    size: float
    initial: np.ndarray
    knots: np.ndarray

    def to_record(self):
        return {"structure": self.structure, "size": self.size, "initial": self.initial.tolist(),
                "knots": self.knots.tolist()}

    @classmethod
    def from_record(cls, raw):
        return cls(raw["structure"], raw["size"], np.asarray(raw["initial"], np.float32), np.asarray(raw["knots"], np.float32))


def draw_latents(random):
    return Latents(float(random.random()), float(random.random()),
                   random.standard_normal(SLOTS * C0_DIM, dtype=np.float32),
                   random.standard_normal(SLOTS * K_DIM, dtype=np.float32))


def decode(sampler, states):
    static, dimensions = [[getattr(value, key) for value in states] for key in ("structure", "size")]
    initial, knots = [np.stack([getattr(value, key) for value in states]) for key in ("initial", "knots")]
    return sampler.decode(static, dimensions, initial, knots)


def deployment():
    entry = GATE_A / "deployment.json"
    choice = read_artifact_json(entry)
    if (choice["status"], choice["algorithm"], choice["road_conflict_forecast"]) != ("pass", "flow_planner", None):
        raise ValueError("The frozen Flow Planner baseline has not passed")
    for filename, digest in choice["evidence_sha256"].items():
        if file_hash(GATE_A / filename) != digest:
            raise ValueError(f"Gate A frozen evidence changed: {filename}")
    if file_hash(Path(choice["official_weights"])) != choice["weights_sha256"]:
        raise ValueError("Frozen official Flow Planner weights changed")
    return file_hash(entry)


def scene_file(row, scene, reference, folder):
    path = folder / f"{row['instance_id']}.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, routes=[" ".join(map(str, r)) for r in scene.routes], anchors=scene.anchors,
                        physical=scene.physical, activity=scene.activity, reference=reference)
    temporary.replace(path)
    return dict(row, path=str(path.resolve()), sha256=file_hash(path))
