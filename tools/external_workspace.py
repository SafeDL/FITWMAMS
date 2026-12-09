"""Resolve the nuPlan workspace from its mount, with a project-local fallback."""

import os
from pathlib import Path

from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path


def nuplan_workspace():
    root = os.environ.get("FITWMAMS_EXTERNAL_ROOT")
    if root:
        return Path(root).expanduser().resolve() / "nuplan_workspace"
    mounted = resolve_artifact_path("/media/hp/DATA/nuplan_workspace")
    if mounted.is_dir():
        return mounted
    return PROJECT_ROOT / "external_resources/nuplan_workspace"


if __name__ == "__main__":
    print(nuplan_workspace())
