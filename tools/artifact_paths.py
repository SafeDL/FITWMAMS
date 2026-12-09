"""Resolve recorded artifact locations without filesystem compatibility links.

Frozen files retain their original bytes. Readers opt in to translating path
references; hashing always reads the unchanged file at its current location.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIGRATION_MANIFEST = PROJECT_ROOT / "results/storage_migration.json"


@lru_cache(maxsize=4)
def _load_migration(manifest: Path, modified_ns: int, size: int):
    del modified_ns, size  # Cache identity follows manifest revisions.
    document = json.loads(manifest.read_text())
    original_root = document.get("project_root", str(PROJECT_ROOT))
    mappings = {}
    for entry in document["path_mappings"]:
        old = os.path.normpath(entry["source"])
        new = os.path.normpath(entry["destination"])
        if old in mappings and mappings[old] != new:
            raise ValueError(f"Conflicting artifact locations: {old}")
        if old != new:
            mappings[old] = new
    if original_root != str(PROJECT_ROOT):
        for old, new in list(mappings.items()):
            if old.startswith(original_root + os.sep):
                mappings[str(PROJECT_ROOT) + old[len(original_root):]] = new
        mappings[original_root] = str(PROJECT_ROOT)
    mounts = [
        (os.path.normpath(entry["canonical"]), os.path.normpath(entry["mounted"]))
        for entry in document.get("runtime_mounts", [])
    ]
    mounts.sort(key=lambda item: len(item[0]), reverse=True)
    # Frozen records name both mount points. Store file migrations once under the canonical mount.
    for canonical, mounted in mounts:
        for old, new in tuple(mappings.items()):
            if old.startswith(canonical + os.sep):
                mappings.setdefault(mounted + old[len(canonical):], new)
    sources = document.get("execution_sources", {})
    digests = {pin: entry["installed_sha256"] for entry in sources.values()
               for pin in (entry["recorded_sha256"], *entry.get("recorded_sha256_aliases", ()))}
    return mappings, tuple(mounts), sources, digests, document.get("domain_execution_sources", {})


def _migration():
    stat = MIGRATION_MANIFEST.stat()
    return _load_migration(MIGRATION_MANIFEST, stat.st_mtime_ns, stat.st_size)


def resolve_artifact_path(value: str | os.PathLike, *, base=None) -> Path:
    """Translate only documented locations, with exact path-prefix boundaries."""
    path = Path(value)
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    current = os.path.abspath(path)
    if not MIGRATION_MANIFEST.is_file():
        return Path(current)
    rules, mounts, _, _, _ = _migration()
    visited = set()
    while current not in visited:
        visited.add(current)
        old = current
        while old not in rules and old != os.path.dirname(old):
            old = os.path.dirname(old)
        if old in rules:
            current = rules[old] + current[len(old) :]
        else:
            # Apply explicit current mount locations only after logical migrations.
            # Never feed these back into historical rules (which may name the same mount).
            for canonical, mounted in mounts:
                if (
                    (current == canonical or current.startswith(canonical + os.sep))
                    and not Path(canonical).exists()
                    and Path(mounted).is_dir()
                ):
                    return Path(mounted + current[len(canonical) :])
            return Path(current)
    raise ValueError(f"Cyclic artifact location mapping: {value}")


def relocate_artifact_references(value):
    """Return a runtime view; never modify the source document or its identities."""
    if isinstance(value, str):
        return str(resolve_artifact_path(value)) if value.startswith(os.sep) else value
    if isinstance(value, list):
        return [relocate_artifact_references(item) for item in value]
    if isinstance(value, dict):
        return {
            relocate_artifact_references(key): relocate_artifact_references(item)
            for key, item in value.items()
        }
    return value


def read_artifact_json(path, *, relocate=False):
    """Read original metadata, optionally translating only its runtime paths."""
    value = json.loads(resolve_artifact_path(path).read_text())
    return relocate_artifact_references(value) if relocate else value


def relocated_source_digest(path, recorded, *, dataset=None):
    """Translate a recorded source pin only for its documented file and revision."""
    current = resolve_artifact_path(path, base=PROJECT_ROOT)
    if current.is_relative_to(PROJECT_ROOT):
        _, _, sources, _, domains = _migration()
        name = str(current.relative_to(PROJECT_ROOT))
        change = domains.get(dataset, {}).get(name, sources.get(name))
        if change and recorded in (change["recorded_sha256"], *change.get("recorded_sha256_aliases", ())):
            return change["installed_sha256"]
    return recorded


def installed_artifact_references(value, *, dataset=None, source_files=None):
    """Read a frozen record with paths in the current checkout's layout."""
    def location(name):
        if name.startswith(("results/", "figures/", "ads/")):
            current = resolve_artifact_path(name, base=PROJECT_ROOT)
            return str(current.relative_to(PROJECT_ROOT) if current.is_relative_to(PROJECT_ROOT) else current)
        if os.path.isabs(name):
            return str(resolve_artifact_path(name))
        return name

    def relocate(value):
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                key = location(key)
                if source_files and key in source_files and isinstance(item, str):
                    item = relocated_source_digest(source_files[key], item, dataset=dataset)
                elif key.endswith(".py") and isinstance(item, str) and len(item) == 64:
                    item = relocated_source_digest(key, item, dataset=dataset)
                elif key in {"implementation_sha256", "collector_sha256"} and isinstance(item, str):
                    _, _, _, digests, _ = _migration()
                    item = digests.get(item, item)
                else:
                    item = relocate(item)
                if key in result and result[key] != item:
                    raise ValueError(f"Conflicting evidence at relocated path {key}")
                result[key] = item
            return result
        return location(value) if isinstance(value, str) else value

    return relocate(value)


def read_experiment_json(path):
    return installed_artifact_references(json.loads(resolve_artifact_path(path).read_bytes()))


def recorded_protocol(path, current, *, dataset, source_files=None):
    """Use the original protocol for fingerprints after verifying its installed inputs."""
    if path.is_file():
        original = json.loads(path.read_bytes())
        if original != current and installed_artifact_references(
            original, dataset=dataset, source_files=source_files
        ) != current:
            raise ValueError(f"Frozen protocol differs at {path}")
        return original
    return current
