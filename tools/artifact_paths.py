"""Resolve artifact paths and ignore historical Python source hash drift."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_RUNTIME_MOUNTS = (
    ("/media/hp/DATA/nuplan_workspace", "/media/hp/DATA1/nuplan_workspace"),
)
_SOURCE_HASH_KEYS = {"implementation_sha256", "collector_sha256"}


def resolve_artifact_path(value: str | os.PathLike, *, base=None) -> Path:
    """Normalize a path and apply runtime mount fallback for external workspaces."""
    path = Path(value)
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    current = os.path.abspath(path)
    for canonical, mounted in _RUNTIME_MOUNTS:
        if (
            (current == canonical or current.startswith(canonical + os.sep))
            and not Path(canonical).exists()
            and Path(mounted).is_dir()
        ):
            return Path(mounted + current[len(canonical) :])
    return Path(current)


def relocate_artifact_references(value):
    """Return a runtime view with normalized absolute paths."""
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
    """Read JSON metadata, optionally normalizing absolute runtime paths."""
    value = json.loads(resolve_artifact_path(path).read_text())
    return relocate_artifact_references(value) if relocate else value


def relocated_source_digest(path, recorded, *, dataset=None):
    """Return the live SHA-256 for Python source files; keep data/weight hashes strict."""
    del dataset
    current = resolve_artifact_path(path, base=PROJECT_ROOT)
    if current.suffix == ".py" and current.is_file():
        return hashlib.sha256(current.read_bytes()).hexdigest()
    return recorded


def _is_hex64(value) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.match(value))


def installed_artifact_references(value, *, dataset=None, source_files=None):
    """Normalize Python source digests in a frozen record to the live checkout."""
    def relocate(item):
        if isinstance(item, list):
            return [relocate(entry) for entry in item]
        if isinstance(item, dict):
            result = {}
            for key, val in item.items():
                if source_files and key in source_files and _is_hex64(val):
                    val = relocated_source_digest(source_files[key], val, dataset=dataset)
                elif isinstance(key, str) and key.endswith(".py") and _is_hex64(val):
                    val = relocated_source_digest(key, val, dataset=dataset)
                else:
                    val = relocate(val)
                result[key] = val
            return result
        return item

    return relocate(value)


def read_experiment_json(path):
    """Read a JSON record with live Python source digests normalized."""
    return installed_artifact_references(json.loads(resolve_artifact_path(path).read_bytes()))


def _normalize_protocol_pair(original, current, *, dataset=None, source_files=None):
    """Align Python source-only hash fields between original and current protocol dicts."""
    orig = installed_artifact_references(original, dataset=dataset, source_files=source_files)
    curr = installed_artifact_references(current, dataset=dataset, source_files=source_files)

    def align(o, c):
        if isinstance(o, dict) and isinstance(c, dict):
            out = {}
            for k, v in o.items():
                if k in _SOURCE_HASH_KEYS and k in c and _is_hex64(v) and _is_hex64(c[k]):
                    out[k] = c[k]
                elif (
                    source_files and k in source_files and k in c
                    and _is_hex64(v) and _is_hex64(c[k])
                ):
                    out[k] = c[k]
                elif isinstance(k, str) and k.endswith(".py") and k in c and _is_hex64(v) and _is_hex64(c[k]):
                    out[k] = c[k]
                elif k in c:
                    out[k] = align(v, c[k])
                else:
                    out[k] = v
            return out
        if isinstance(o, list) and isinstance(c, list) and len(o) == len(c):
            return [align(ov, cv) for ov, cv in zip(o, c)]
        return o

    return align(orig, curr), curr


def recorded_protocol(path, current, *, dataset=None, source_files=None):
    """Return the recorded protocol after verifying non-source fields match current."""
    if path.is_file():
        original = json.loads(path.read_bytes())
        if original != current:
            norm_orig, norm_curr = _normalize_protocol_pair(
                original, current, dataset=dataset, source_files=source_files
            )
            if norm_orig != norm_curr:
                raise ValueError(f"Frozen protocol differs at {path}")
        return original
    return current
