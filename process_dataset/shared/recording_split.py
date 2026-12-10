"""Frozen seed and file digests shared by every recording split."""

import hashlib

from tools.artifact_paths import resolve_artifact_path

SEED = 20260926


def sha256(path):
    return hashlib.sha256(resolve_artifact_path(path).read_bytes()).hexdigest()
