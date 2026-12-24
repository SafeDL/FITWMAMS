"""Base and unshielded B only. Keep development and independent weights separate."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.setup import REPO_ROOT, load_policy
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD import braking, student_fit
from ads.comparison.highD.braking import CACHE, FIT, MODEL, SEED
from ads.comparison.highD.student_stream import DEST, EXPANSION, KEYS, TARGET, validate
from ads.diffusion_planner.repair_cohorts import read, verify


def checkpoints():
    """The independent result is bound to the originally accepted B checkpoint."""
    paths = {
        "base": verify(read(FIT / "protocol.json")["official"]),
        "B": DEST / "B/candidate.pth",
    }
    original = read(DEST / "independent/protocol.json")
    if original["shield"] or any(
        file_hash(p) != original["arms"][k] for k, p in paths.items()
    ):
        raise ValueError("Invalid frozen Base/B deployment")
    return paths


def initialize(arms):
    torch.set_num_threads(1)
    braking.factory = FrozenWorldFactory(
        REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu"
    )
    paths = checkpoints()
    braking.models = {k: load_policy(MODEL, paths[k], device="cuda") for k in arms}


def passed(panel, delta):
    if panel not in {"tail", "natural"}:
        raise ValueError("Unknown development panel")
    return bool(
        delta["violation"] <= -int(panel == "tail")
        and delta["collision"] <= 0
        and delta["offroad"] <= 0
    )


def verify_training():
    candidate = EXPANSION / "B/candidate.pth"
    (receipt,) = pd.read_csv(EXPANSION / "weights.csv").to_dict("records")
    plan = read(EXPANSION / "protocol.json")
    batches = student_fit.schedule()
    if (
        receipt["arm"] != "B"
        or receipt["source"] != plan["initial"]
        or receipt["sha256"] != file_hash(candidate)
        or receipt["seed"] != SEED
        or receipt["roots"] != TARGET
        or receipt["steps"] != len(batches)
        or receipt["batch"] != student_fit.BATCH
        or receipt["rate"] != student_fit.RATE
        or receipt["optimizer"] != "Adam"
        or receipt["common_updates"] != 250
        or plan["shield"]
        or any(
            receipt[p.stem] != file_hash(p)
            for p in [
                EXPANSION / "training.csv",
                EXPANSION / "replays.csv",
                EXPANSION / "protocol.json",
            ]
        )
    ):
        raise ValueError("Different B training protocol or checkpoint")
    logs = pd.read_csv(EXPANSION / "training.csv")
    anchors = student_fit.data()[0]
    order = np.concatenate(batches)
    np.testing.assert_array_equal(logs.anchor, order)
    np.testing.assert_array_equal(logs.root, anchors.iloc[order].root)
    np.testing.assert_array_equal(
        logs.step, [k for k, b in enumerate(batches, 1) for _ in b]
    )
    np.testing.assert_array_equal(
        logs.position, [j for b in batches for j in range(len(b))]
    )
    np.testing.assert_allclose(
        logs.base, anchors.iloc[order].executed, atol=1e-5, rtol=0
    )
    if (
        logs.root.nunique() != TARGET
        or logs.prediction_gradient.gt(0).sum() != receipt["nonzero_gradient"]
    ):
        raise ValueError("Invalid B training coverage")
    return candidate


def development_outcomes(panel, paths):
    from ads.comparison.highD.early_evaluation import publish, run, validate

    output = EXPANSION / "outcomes.csv"
    roster = EXPANSION / "development.csv"
    seal = EXPANSION / "seal.json"
    if output.exists():
        # Re-score the recorded executions without resealing them under new code.
        frozen = read(seal)
        receipt = read(EXPANSION / "execution.json")
        hashes = {arm: file_hash(path) for arm, path in paths.items()}
        if (
            frozen["shield"]
            or frozen["development"] != file_hash(roster)
            or frozen["training"] != file_hash(EXPANSION / "weights.csv")
            or receipt["seal"] != file_hash(seal)
            or receipt["purpose"] != "development"
            or receipt["arms"] != hashes
        ):
            raise ValueError("Different development inputs or weights")
        pd.testing.assert_frame_equal(panel, pd.read_csv(roster)[panel.columns])
        results = pd.read_csv(output, float_precision="round_trip")
        validate(results, panel, hashes)
        return results

    panel["file_sha256"] = [file_hash(CACHE / (uid + ".npz")) for uid in panel.instance]
    publish(roster, panel)
    atomic_json(
        seal,
        {
            "development": file_hash(roster),
            "training": file_hash(EXPANSION / "weights.csv"),
            "gate": file_hash(Path(__file__)),
            "shield": False,
        },
    )
    return run(EXPANSION, panel, paths, "development")


def gate():
    from ads.comparison.highD.early_evaluation import compare, publish

    table = pd.read_csv(DEST / "streams.csv")
    validate(table)
    candidate = verify_training()
    prior = read(DEST / "independent/protocol.json")
    if file_hash(DEST / "streams.csv") != prior["inputs"]["streams"]:
        raise ValueError("Changed development roster")
    panel = table.query("panel != 'training'")[["panel", *KEYS]].copy()
    panel["stream"] = [
        PolicyRandomContext(MODEL, SEED, "development", uid).identity
        for uid in panel.instance
    ]
    paths = {"base": checkpoints()["base"], "B": candidate}
    results = development_outcomes(panel.reset_index(drop=True), paths)
    report = compare(results, [("base", "B")]).rename(columns={"gate": "safety_passed"})
    publish(EXPANSION / "gate.csv", report)
    print(report.to_string(index=False))


if __name__ == "__main__":
    with locked(EXPANSION / "gate.lock"):
        gate()
