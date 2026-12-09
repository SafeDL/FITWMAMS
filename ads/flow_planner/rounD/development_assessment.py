"""Verify the training, held-out development and native nuPlan admission evidence."""

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.flow_planner.rounD.conditional_repair import ARM_NAMES, OFFICIAL, RECIPES, REPAIRED, release
from ads.flow_planner.rounD.cross_domain_gate import paired_power
from ads.flow_planner.rounD.experiment_paths import ROOT, TRAINING
from ads.flow_planner.rounD.native_regression import verify as verify_native
from tools.artifact_paths import read_artifact_json, resolve_artifact_path

DEST = TRAINING / RECIPES[REPAIRED]
PANEL = TRAINING / "sealed_panels.json"
GATE = DEST / "development_gate.json"


def verify():
    gate = read_artifact_json(GATE)
    identities, _ = release()
    if (gate["status"] != "pass" or gate["weights_sha256"] != identities
            or gate["protocol_sha256"] != file_hash(DEST / "training_protocol.json")
            or gate["road_conflict_forecast"] is not None):
        raise ValueError("The learned arm differs from its development release")
    panel = read_artifact_json(PANEL)["allocation"]
    for name, digest in gate["evidence_sha256"].items():
        if file_hash(resolve_artifact_path(name, base=ROOT)) != digest:
            raise ValueError(f"Development evidence changed: {name}")
    tables = {}
    for arm in ARM_NAMES:
        folder = TRAINING if arm == OFFICIAL else TRAINING / RECIPES[arm]
        path = folder / f"development_{arm}.csv"
        metadata = read_artifact_json(path.with_suffix(".json"))
        digest = file_hash(path)
        if (metadata["arm"] != arm or digest != gate["development_sha256"][arm]
                or metadata["outcomes_sha256"] != digest or metadata["panels_sha256"] != file_hash(PANEL)
                or metadata["weights_sha256"] != identities[arm] or metadata["road_conflict_forecast"] is not None):
            raise ValueError(f"Development receipt changed for {arm}")
        tables[arm] = pd.read_csv(path).set_index("instance_id", verify_integrity=True).sort_index()
        for cohort in ("tail", "natural"):
            selected = tables[arm].loc[tables[arm].source.eq(cohort)]
            sealed = {case["instance_id"]: case["physical_key"] for case in panel[f"dev_{cohort}"]}
            if selected.physical_key.to_dict() != sealed:
                raise ValueError(f"Development case identities differ for {arm} in {cohort}")
    official, keep, candidate = (tables[arm] for arm in ARM_NAMES)
    fields = ["physical_key", "reference_identity", "source"]
    if not official[fields].equals(candidate[fields]) or not keep[fields].equals(candidate[fields]):
        raise ValueError("The three arms used different development inputs")
    for group in ("tail", "natural"):
        selected = official.source.eq(group)
        for endpoint in ("violation", "collision"):
            measured = paired_power(official.loc[selected, endpoint], candidate.loc[selected, endpoint],
                                    gate["target_cohort_size"])
            recorded = gate["power_analysis"][f"{group}_{endpoint}"]
            if set(measured) != set(recorded) or any(
                    not np.isclose(value, recorded[key], rtol=1e-10, atol=1e-12) for key, value in measured.items()):
                raise ValueError("Development power no longer agrees with the release")
    native = verify_native()
    drift = native[REPAIRED]["ade_first_1_5_s_m"] - native[OFFICIAL]["ade_first_1_5_s_m"]
    if not np.isclose(drift, gate["native_ade_drift_m"], atol=1e-12):
        raise ValueError("Native retention differs from the development release")
    return gate


if __name__ == "__main__":
    print(verify()["status"])
