"""Verify frozen world assets across the recorded storage migration."""

import hashlib
import json
from zipfile import ZipFile

import yaml

from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path

from ..core.utils import file_sha256

RESULTS = PROJECT_ROOT / "results/hierarchical_world_model/highD"
REFERENCE_ASSETS = RESULTS / "evidence/reference/frozen_assets.json"
CONTEXT_SOURCE = RESULTS / "evidence/interaction/execution_source_snapshot.zip"
MODEL_ASSETS = "results/hierarchical_world_model/highD/model_assets/"
WORLD_CONFIG = "hierarchical_world_model/config.yaml"
PREPARED_HIGHD = "natural_dataset/highD/prepared"
FORMER_HIGHD = "results/shared_training_data/highD"
SELECTION_FIELDS = {
    MODEL_ASSETS + "mobil.json": ("selection_report",),
    MODEL_ASSETS + "selection.json": ("evidence", "npc_calibration"),
}
ORIGINAL_SELECTION = (
    "/home/hp/FITWMAMS/archive/hierarchical_world_model/"
    "npc_population_environment/previous_results/search/selection.json"
)


def verify_frozen_assets(assets):
    """Check exact bytes or reconstruct the original path-only changes."""
    migrated = []
    for name, expected in assets.items():
        path = resolve_artifact_path(name, base=PROJECT_ROOT)
        if file_sha256(path) == expected:
            continue
        if name == WORLD_CONFIG:
            value = path.read_bytes()
            before_layout = value
            for released, current in (
                ("results/flow", "results/normalizing_flow/highD"),
                ("results/diffusion", "results/diffusion/highD"),
                ("results/hierarchical_world_model", "results/hierarchical_world_model/highD"),
            ):
                before_layout = before_layout.replace(current.encode(), released.encode())
            original = before_layout.replace(PREPARED_HIGHD.encode(), FORMER_HIGHD.encode())
            if hashlib.sha256(before_layout).hexdigest() == expected:
                original = before_layout
            if hashlib.sha256(original).hexdigest() != expected:
                with ZipFile(CONTEXT_SOURCE) as snapshot:
                    original = snapshot.read(name)
                if hashlib.sha256(original).hexdigest() != expected:
                    raise ValueError(f"Frozen config in source archive changed: {name}")
            config = yaml.safe_load(original)
            for section, fields in {
                "paths": config["paths"].keys(),
                "takeover": ("error_trajectories_path",),
                "npc_response": ("output_dir",),
            }.items():
                for field in fields:
                    relocated = resolve_artifact_path(config[section][field], base=PROJECT_ROOT)
                    if not relocated.exists():
                        raise FileNotFoundError(relocated)
                    config[section][field] = str(relocated.relative_to(PROJECT_ROOT))
            unchanged = yaml.safe_load(path.read_bytes()) == config
        elif str(path.relative_to(PROJECT_ROOT)) in SELECTION_FIELDS:
            selection = PROJECT_ROOT / MODEL_ASSETS / "selection_history.json"
            document = json.loads(path.read_bytes())
            keys = SELECTION_FIELDS[str(path.relative_to(PROJECT_ROOT))]
            container = document
            for key in keys[:-1]:
                container = container[key]
            if resolve_artifact_path(container[keys[-1]], base=PROJECT_ROOT) != selection or not selection.is_file():
                raise ValueError(f"Migrated selection link changed: {name}")
            container[keys[-1]] = ORIGINAL_SELECTION
            original = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
            unchanged = hashlib.sha256(original).hexdigest() == expected
        else:
            unchanged = False
        if not unchanged:
            raise ValueError(f"Frozen asset changed: {name}")
        migrated.append(name)
    return migrated


def verify_source_archive(path, sources):
    with ZipFile(path) as archive:
        for name, digest in sources.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Frozen source in {path.name} changed: {name}")
