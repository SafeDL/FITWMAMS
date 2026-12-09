"""Load the two frozen conditional Flow Planner arms and their matched control."""

from pathlib import Path

import torch

from ads.flow_planner.rounD.conditional_repair_policy import ConditionalFlowPlanner
from ads.flow_planner.rounD.experiment_paths import TRAINING
from ads.flow_planner.policy import MODEL, SHA256, FlowPlannerCandidate, file_hash
from tools.artifact_paths import read_artifact_json

OFFICIAL = "Official"
KEEP = "Natural-Keep-Only"
REPAIRED = "Tail-Repaired"
ARM_NAMES = (OFFICIAL, KEEP, REPAIRED)
RECIPES = {KEEP: "conditional_repair", REPAIRED: "joint_sequence_refit"}
RECEIPTS = {arm: TRAINING / recipe / "weights.json" for arm, recipe in RECIPES.items()}


def release():
    if file_hash(MODEL) != SHA256:
        raise ValueError("Official Flow Planner weights changed")
    identities = {OFFICIAL: SHA256}
    receipts = {}
    for arm, path in RECEIPTS.items():
        row = read_artifact_json(path, relocate=True)
        folder = path.parent
        actual = file_hash(Path(row["weights"]))
        ledger = folder / "training.csv"
        ledger_digest = row["training_sha256"] if arm == REPAIRED else row["history_sha256"]
        if (row["arm"] != arm or row["road_conflict_forecast"] is not None or actual != row["sha256"]
                or row["protocol_sha256"] != file_hash(folder / "training_protocol.json")
                or ledger_digest != file_hash(ledger)):
            raise ValueError(f"{arm} differs from its weight receipt")
        receipts[arm] = row
        identities[arm] = actual
    if receipts[KEEP]["trainable_parameters"] != receipts[REPAIRED]["trainable_parameters"]:
        raise ValueError("The released arms have different trainable capacity")
    return identities, receipts


def load_policy(arm, device):
    if arm == OFFICIAL:
        return FlowPlannerCandidate(device)
    _, receipts = release()
    receipt = receipts[arm]
    checkpoint = torch.load(receipt["weights"], map_location="cpu", weights_only=True)
    if (checkpoint["updates"] != receipt["updates"]
            or checkpoint["protocol_sha256"] != receipt["checkpoint_protocol_sha256"]):
        raise ValueError(f"Checkpoint provenance changed for {arm}")
    policy = ConditionalFlowPlanner(device)
    policy.network.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    return policy
