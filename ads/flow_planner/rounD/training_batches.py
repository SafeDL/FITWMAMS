"""Read native nuPlan supervision from the frozen replay and development splits."""

from pathlib import Path

import numpy as np

from ads.flow_planner.policy import FIELD_NAMES
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, read_experiment_json

NATIVE = PROJECT_ROOT / "results/ads/nuplan/data_protocol/nuplan-v1.1/retention/diffusion_planner"
NATIVE_MANIFEST = NATIVE / "materials.json"


def native_samples(purpose):
    source = read_experiment_json(NATIVE_MANIFEST)
    if source["status"] != "passed" or purpose not in ("replay", "development"):
        raise ValueError("Only the native official retention release is supported")
    examples = []
    for row in source["scenes"][purpose]:
        path = NATIVE / purpose / Path(row["path"]).name
        if sha256(path) != row["sha256"] or row["source"]["purpose"] != purpose:
            raise ValueError(f"Native hold material provenance failed for {path}")
        with np.load(path, allow_pickle=False) as sample:
            features = {key: sample[key].copy() for key in FIELD_NAMES.values() if key in sample}
            target = sample["ego_agent_future"].astype(np.float32)
        examples.append({"instance_id": row["scene_id"], "frame_id": 0, "features": features, "target": target,
                         "valid": np.ones(len(target), bool)})
    return examples
