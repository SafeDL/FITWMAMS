import hashlib
import json

import pytest

from tools import artifact_paths as paths


def test_resolve_artifact_path_and_external_mount_fallback(tmp_path, monkeypatch):
    canonical = tmp_path / "canonical/nuplan_workspace"
    mounted = tmp_path / "mounted/nuplan_workspace"
    mounted.mkdir(parents=True)
    monkeypatch.setattr(paths, "_RUNTIME_MOUNTS", ((str(canonical), str(mounted)),))

    assert paths.resolve_artifact_path("sub/a.json", base=tmp_path) == tmp_path / "sub/a.json"
    assert paths.resolve_artifact_path(mounted / "model.pth") == mounted / "model.pth"
    assert paths.resolve_artifact_path(canonical / "model.pth") == mounted / "model.pth"

    canonical.mkdir(parents=True)
    assert paths.resolve_artifact_path(canonical / "model.pth") == canonical / "model.pth"


def test_read_artifact_json_relocates_only_runtime_view(tmp_path, monkeypatch):
    canonical = tmp_path / "canonical/nuplan_workspace"
    mounted = tmp_path / "mounted/nuplan_workspace"
    mounted.mkdir(parents=True)
    monkeypatch.setattr(paths, "_RUNTIME_MOUNTS", ((str(canonical), str(mounted)),))

    frozen = tmp_path / "frozen.json"
    original = json.dumps({"path": f"{canonical}/a.npz", "count": 3}).encode()
    frozen.write_bytes(original)

    assert paths.read_artifact_json(frozen)["path"] == f"{canonical}/a.npz"
    assert paths.read_artifact_json(frozen, relocate=True)["path"] == f"{mounted}/a.npz"
    assert frozen.read_bytes() == original


def test_relocated_source_digest_ignores_python_edits_but_keeps_data_strict(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    py_file = tmp_path / "pkg/mod.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_bytes(b"new python implementation\n")
    live_py = hashlib.sha256(py_file.read_bytes()).hexdigest()
    old_py = "a" * 64

    assert paths.relocated_source_digest("pkg/mod.py", old_py) == live_py
    assert paths.relocated_source_digest("weights/model.pt", old_py) == old_py


def test_read_experiment_json_normalizes_python_source_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    py_file = tmp_path / "ads/flow_planner/rounD/training.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_bytes(b"refactored code\n")
    actual = hashlib.sha256(py_file.read_bytes()).hexdigest()
    original = "b" * 64
    weight_hash = "c" * 64

    evidence = tmp_path / "protocol.json"
    evidence.write_text(
        json.dumps({
            "sources": {"ads/flow_planner/rounD/training.py": original},
            "weights_sha256": weight_hash,
        })
    )
    view = paths.read_experiment_json(evidence)
    assert view["sources"] == {"ads/flow_planner/rounD/training.py": actual}
    assert view["weights_sha256"] == weight_hash


def test_recorded_protocol_tolerates_python_drift_and_rejects_data_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    py_file = tmp_path / "ads/active.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_bytes(b"v2\n")
    after = hashlib.sha256(py_file.read_bytes()).hexdigest()
    before = "a" * 64
    data_hash = "d" * 64

    protocol = tmp_path / "protocol.json"
    original = {
        "sources": {"ads/active.py": before},
        "implementation_sha256": before,
        "weights_sha256": data_hash,
    }
    protocol.write_text(json.dumps(original))

    installed = {
        "sources": {"ads/active.py": after},
        "implementation_sha256": after,
        "weights_sha256": data_hash,
    }
    assert paths.recorded_protocol(protocol, installed, dataset="inD") == original

    with pytest.raises(ValueError, match="Frozen protocol differs"):
        paths.recorded_protocol(
            protocol, {**installed, "weights_sha256": after}, dataset="inD"
        )
