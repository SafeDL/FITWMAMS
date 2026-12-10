"""Seal untouched exiD scene roots and streams after the three-arm development decision."""

import argparse
import fcntl
import json

import pandas as pd

from ads.carl.exiD.highway_base import ROOT, arm_weight
from ads.carl.exiD.highway_history import ARCHIVE, HISTORY_RECEIPT
from ads.carl.exiD.ramp_cohort import WORLD
from ads.common.cross_domain_admission import content_digest, root_digest
from ads.common.cross_domain_seal import run
from ads.common.native_policy_evaluation import ARMS
from ads.common.new_ads_cases import freeze
from ads.common.randomness import named_stream
from hierarchical_world_model.exid_ind.curved_qualification import encode_scene
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256


def approved_weights(root, stage):
    dev = root / stage / "development"
    decision = json.loads((dev / "decision.json").read_text())
    if decision["decision"] != "release_for_independent" or not decision["evidence_sha256"]:
        raise ValueError("Independent evaluation requires the reviewed development release")
    for file, digest in decision["evidence_sha256"].items():
        if sha256(dev / file) != digest:
            raise ValueError(f"Development evidence changed at {file}")
    manifest = json.loads((dev / "frozen_weights.json").read_text())
    weights = {arm: arm_weight(root, stage, arm) for arm in ARMS}
    hashes = {arm: sha256(path) for arm, path in weights.items()}
    if (
        manifest["weights"] != hashes
        or decision["weights"] != hashes
        or not 3000 <= manifest["pairs_per_layer"] <= 5000
        or manifest["protocol"]["world_sha256"] != sha256(WORLD / "world_assets/frozen.json")
    ):
        raise ValueError("Weights, panel size or world differ from development release")
    return weights


def reserve(root, stage, obs, *, historical, historical_receipt):
    saved = json.loads(historical.read_text())
    receipt = json.loads(historical_receipt.read_text())
    if sha256(historical) != receipt["archive_sha256"] or receipt["identity_pairs"] != len(saved["identities"]):
        raise ValueError("The copied historical root/stream inventory differs from intake")
    inputs = {str(historical_receipt): sha256(historical_receipt)}
    inputs[str(historical)] = sha256(historical)
    keys = ["root_sha256", "exogenous_sha256"]
    identities = set()

    def add(rows):
        for item in rows:
            pair = tuple(item[key] for key in keys)
            if any(not isinstance(s, str) or len(s) != 64 or set(s) - set("0123456789abcdef") for s in pair):
                raise ValueError("Incomplete root or exogenous identity in historical materials")
            identities.add(pair)

    add(saved["identities"])
    for repetition in range(3):
        p = root / f"search/adaptive_{repetition}/outcomes.csv"
        ledger = pd.read_csv(p, usecols=keys)
        if ledger.isna().any(axis=1).ne(ledger.isna().all(axis=1)).any():
            raise ValueError(f"Incomplete physical identities at {p}")
        add(ledger.dropna().to_dict("records"))
        inputs[str(p)] = sha256(p)
    keep = root / "repair/keep_candidates.json"
    inputs[str(keep)] = sha256(keep)
    add(json.loads(keep.read_text())["identities"])
    materials = root / "repair/materials.json"
    inputs[str(materials)] = sha256(materials)
    add(json.loads(materials.read_text())["cases"])
    retention = root / "repair/retention_cohort.json"
    inputs[str(retention)] = sha256(retention)
    for row in json.loads(retention.read_text())["selected"]:
        rec = row["recording_id"]
        if row["split"] != "val" or obs.split["recordings"][str(rec)]["split"] != "val":
            raise ValueError("Expected validation recordings in the retention cohort")
        scene, _, _ = obs.scene(rec, row["slot_index"])
        add(
            [
                dict(
                    root_sha256=root_digest(encode_scene(scene)),
                    exogenous_sha256=content_digest(["observed", "exiD", row["instance_id"]]),
                )
            ]
        )
    for name in dict.fromkeys(("repair", stage)):
        dev = root / name / "development"
        report = json.loads((dev / "paired_results.json").read_text())
        for arm in ARMS:
            table = dev / (arm + ".csv")
            if sha256(table) != report["tables"][arm]:
                raise ValueError("Changed development identity table")
            add(pd.read_csv(table, usecols=keys).to_dict("records"))
            inputs[str(table)] = sha256(table)
    freeze(
        root / "repair/historical_exclusions.json",
        {
            "dataset": "exiD",
            "earlier_qualification_sha256": inputs,
            "identities": [dict(zip(keys, pair, strict=True)) for pair in sorted(identities)],
        },
    )


def seal(model, stage, device, workers, *, root=None, historical=ARCHIVE, historical_receipt=HISTORY_RECEIPT):
    root = root or ROOT
    approved_weights(root, stage)
    independent = root / "independent"
    independent.mkdir(exist_ok=True)
    with (independent / "seal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (independent / "sealed_panel.json").exists():
            raise FileExistsError("The independent panel is already sealed")
        if any((independent / f).exists() for f in ("windows", "paired_results.json")):
            raise ValueError("Found independent execution output before enrollment")
        obs = Observations("exiD", WORLD)
        reserve(root, stage, obs, historical=historical, historical_receipt=historical_receipt)
        generation = independent / "generation"
        run(
            obs,
            WORLD,
            stage,
            device,
            workers,
            50000,
            named_stream(SEED, "exiD", model, "highspeed_independent"),
            native_root=root,
            checkpoint_directory=generation,
        )
        for name in ("tail.pkl", "natural.pkl"):
            (generation / name).unlink(missing_ok=True)
        if generation.is_dir() and not any(generation.iterdir()):
            generation.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("carl",))
    parser.add_argument("--stage", choices=("repair", "targeted_repair"), default="repair")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    seal(args.model, args.stage, args.device, args.workers)
