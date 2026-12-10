"""Verify the physical support and contact audit of the frozen roundabout world."""

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.flow_planner.rounD.experiment_paths import OUTPUT, ROOT
from process_dataset.shared.safety_envelope_risk import oriented_box_gap
from tools.artifact_paths import read_artifact_json

GATE = OUTPUT / "audit/audit_gate.json"


def contact_slot(trace, present, size, frame):
    slots = np.flatnonzero(present[frame, 1:]) + 1
    state = trace[frame]
    gaps = oriented_box_gap(state[0, :3], size[0], state[slots, :3], size[slots])
    if not (gaps <= 0).any():
        raise ValueError("A frozen collision must have a focal contact at its terminal frame")
    return int(slots[gaps.argmin()]), int((gaps <= 0).sum())


def verify():
    report = read_artifact_json(GATE)
    if report["status"] != "pass":
        raise ValueError("The physical support audit did not pass")
    for name, digest in report["evidence_sha256"].items():
        if file_hash(GATE.parent / name) != digest:
            raise ValueError(f"Physical audit evidence changed: {name}")
    protocol = read_artifact_json(GATE.parent / "physical_protocol.json")
    adapter = read_artifact_json(GATE.parent / "flow_adapter_audit.json")
    for inputs in (protocol["frozen_input_sha256"], adapter["sources_sha256"]):
        for name, digest in inputs.items():
            if file_hash(ROOT / name) != digest:
                raise ValueError(f"Physical audit input changed: {name}")
    support = pd.read_csv(GATE.parent / "physical_support_by_window.csv")
    recorded = support.loc[support.panel.eq("recorded")]
    if (len(recorded) != report["recorded_windows"]
            or int(recorded.supported_20.sum()) != report["recorded_supported_20"]
            or int(support.panel.ne("recorded").sum()) != report["development_windows"]):
        raise ValueError("Physical support counts differ from the released audit")
    return report


if __name__ == "__main__":
    print(verify()["status"])
