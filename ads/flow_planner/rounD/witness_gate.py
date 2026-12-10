"""Identify focal contact geometry and verify the causal witness release."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ads.common.instances import file_hash
from ads.flow_planner.rounD.audit import contact_slot
from ads.flow_planner.rounD.experiment_paths import OUTPUT
from process_dataset.rounD.config import N
from process_dataset.shared.geometry import wrap
from tools.artifact_paths import read_artifact_json

DEST = OUTPUT / "witness_gate_observed_routes"
GATE = DEST / "witness_gate.json"
PER_START = 8 * (N - 1)
GROUPS = ("tail", "natural", "recorded")


def failure_geometry(scene, trace, present, terminal, is_collision):
    if not is_collision:
        return "offroad", None
    actor, _ = contact_slot(trace, present, scene.size, terminal)
    ego, neighbor = trace[terminal, [0, actor]]
    dx, dy = neighbor[:2] - ego[:2]
    bearing = float(wrap(np.arctan2(dy, dx) - ego[2]))
    if abs(bearing) >= 3 * np.pi / 4:
        return "rear", actor
    return ("front" if abs(bearing) <= np.pi / 4 else "side"), actor


def verify():
    report = read_artifact_json(GATE)
    protocol = DEST / "protocol.json"
    if report["status"] != "pass" or file_hash(protocol) != report["protocol_sha256"]:
        raise ValueError("The observed-route witness gate did not pass")
    for name, digest in report["evidence_sha256"].items():
        if file_hash(DEST / name) != digest:
            raise ValueError(f"Witness evidence changed: {name}")
    cases = pd.read_csv(DEST / "gate_a_recoveries.csv")
    tail = cases.loc[cases.source.eq("tail")]
    gains = int((tail.reached & ~tail.legacy_reached).sum())
    losses = int((~tail.reached & tail.legacy_reached).sum())
    pvalue = binomtest(gains, gains + losses, .5, alternative="greater").pvalue
    rear = int(tail.loc[tail.family.eq("rear"), "any"].sum())
    front = int(tail.loc[tail.family.isin(["front", "side"]), "any"].sum())
    checks = {
        "tail_any_recovery_at_least_45_pct": bool(tail["any"].mean() >= .45),
        "tail_reached_recovery_at_least_25_pct": bool(tail.reached.mean() >= .25),
        "tail_reached_improvement_p_under_0_05": bool(pvalue < .05),
        "both_collision_families_represented": min(rear, front) >= 8,
        "both_response_families_verified": {"pace", "yield"}.issubset(tail.response_family),
    }
    if (checks != report["criteria"] or len(tail) != report["tail_windows"]
            or int(tail.reached.sum()) != report["tail_reached"] or int(tail["any"].sum()) != report["tail_verified"]
            or int(tail.total_steps.sum()) != report["tail_steps"]
            or not np.isclose(pvalue, report["tail_paired_reached_pvalue"], rtol=1e-10, atol=0.)):
        raise ValueError("The witness gate disagrees with its paired outcomes")
    return report


if __name__ == "__main__":
    print(verify()["status"])
