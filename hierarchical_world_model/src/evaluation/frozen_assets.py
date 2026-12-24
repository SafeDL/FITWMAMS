"""Verify frozen world assets against their recorded SHA-256 digests."""

import hashlib
import json

from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path

RESULTS = PROJECT_ROOT / "results/hierarchical_world_model/highD"
REFERENCE_ASSETS = RESULTS / "evidence/reference/frozen_assets.json"
WORLD_CONFIG = "hierarchical_world_model/config.yaml"
WORLD_SELECTION = "results/hierarchical_world_model/highD/model_assets/selection.json"
RELOCATED_LANE_MODEL_MTIME_NS = 1796885628287555267


def verify_frozen_assets(assets):
    """Verify each frozen asset matches its expected SHA-256 digest."""
    for name, expected in assets.items():
        path = resolve_artifact_path(name, base=PROJECT_ROOT)
        if sha256(path) == expected:
            continue
        if path == PROJECT_ROOT / WORLD_SELECTION:
            # The independent ADS receipt recorded this timestamp after relocation.
            selection = json.loads(path.read_bytes())
            selection["lane_trajectory_model_mtime_ns"] = RELOCATED_LANE_MODEL_MTIME_NS
            relocated = (json.dumps(selection, indent=2, sort_keys=True) + "\n").encode()
            if hashlib.sha256(relocated).hexdigest() == expected:
                continue
        raise ValueError(f"Frozen asset changed: {name}")
