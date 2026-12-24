"""Frozen seed and file digests shared by every recording split."""

from hierarchical_world_model.src.core.utils import file_sha256
from tools.artifact_paths import resolve_artifact_path

SEED = 20260926


def sha256(path):
    """Stream large weights and execution files without buffering the entire file."""
    return file_sha256(resolve_artifact_path(path))
