"""Dataset settings, shared geometry and named-run isolation."""

import json

import numpy as np
import pytest

from process_dataset.src.io_utils import load_config
from process_dataset.src.geometry import corners, wrap
from tools.dataset_paths import (
    EVT_CALIBRATION,
    EVT_COMPARISON,
    world_directory,
)
from tools.artifact_paths import PROJECT_ROOT


def test_domain_evt_configs_match_published_recordings():
    for domain in ("exiD", "inD"):
        cfg = load_config(PROJECT_ROOT / "process_dataset" / domain / "config.yaml")
        protocol = json.loads((PROJECT_ROOT / "results/evt" / domain / "recording_protocol.json").read_text())
        assert cfg["recordings"] == len(protocol["recordings"])
        assert cfg["context_radius_m"] == protocol["context_radius_m"]


def test_world_directory_rejects_traversal(monkeypatch):
    monkeypatch.setenv("FITWMAMS_EXID_RUN", "../bad")
    with pytest.raises(ValueError, match="single experiment directory name"):
        world_directory("exiD")


def test_shared_geometry_wrap_and_corners():
    wrapped = wrap(np.array([-np.pi - 0.5, 0.0, np.pi + 0.5]))
    np.testing.assert_allclose(wrapped, [np.pi - 0.5, 0.0, -np.pi + 0.5])
    box = corners(np.array([1.0, 2.0, 0.0]), np.array([4.0, 2.0]))
    np.testing.assert_allclose(box, [[3.0, 3.0], [-1.0, 3.0], [-1.0, 1.0], [3.0, 1.0]])


def test_evt_names_isolate_inputs_and_compiled_results(monkeypatch):
    from tools.dataset_paths import evt_calibration_path, evt_directory

    for key in ("EXID", "ROUND", "IND"):
        monkeypatch.delenv(f"FITWMAMS_{key}_RUN", raising=False)
    assert evt_calibration_path() == EVT_CALIBRATION
    assert evt_directory("rounD") == PROJECT_ROOT / "results/evt/rounD"
    monkeypatch.setenv("FITWMAMS_EXID_RUN", "pilot")
    exid_only = evt_calibration_path()
    assert exid_only.parent == EVT_COMPARISON / "runs/exiD=pilot/rounD=/inD="
    assert evt_directory("exiD") == PROJECT_ROOT / "results/evt/exiD/runs/pilot"
    assert evt_directory("inD") == PROJECT_ROOT / "results/evt/inD"
    monkeypatch.setenv("FITWMAMS_IND_RUN", "pilot")
    assert evt_calibration_path() != exid_only
    assert evt_directory("inD") == PROJECT_ROOT / "results/evt/inD/runs/pilot"
