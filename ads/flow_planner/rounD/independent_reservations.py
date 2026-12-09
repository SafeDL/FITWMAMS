"""Read the historical exclusions frozen before independent scenario selection."""

from ads.common.instances import json_hash
from ads.flow_planner.rounD.experiment_paths import INDEPENDENT
from tools.artifact_paths import read_artifact_json

EXCLUSIONS = INDEPENDENT / "excluded_identities.json"
IDENTITY_FIELDS = {"root": "root_id", "physical": "physical_key", "external": "reference_identity"}


def build():
    allocation = read_artifact_json(INDEPENDENT / "independent_protocol.json")
    saved = read_artifact_json(EXCLUSIONS)
    if set(saved) != set(IDENTITY_FIELDS):
        raise ValueError("Independent exclusions must cover root, physical and external identities")
    registry = {kind: set(values) for kind, values in saved.items()}
    counts = {kind: len(values) for kind, values in registry.items()}
    digests = {kind: json_hash(sorted(values)) for kind, values in registry.items()}
    if (any(values != sorted(registry[kind]) for kind, values in saved.items())
            or counts != allocation["reserved_counts"] or digests != allocation["reserved_sha256"]):
        raise ValueError("Historical exclusions differ from the pre-test freeze")
    return registry, {"reserved_counts": counts, "reserved_sha256": digests}
