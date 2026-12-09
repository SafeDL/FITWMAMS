import json

import pytest

from hierarchical_world_model.rounD import world_evaluation as world


def test_checked_in_world_matches_its_frozen_inputs():
    data, _ = world.verify_frozen()
    assert set(world.WORLD_SOURCES) - {"tools/dataset_paths.py"} <= set(data["world_sources"])


def test_named_run_verifies_sources_from_the_project_root(tmp_path, monkeypatch):
    name = "process_dataset/rounD/road.py"
    road = tmp_path / name
    road.parent.mkdir(parents=True)
    road.write_text("selected map reader")
    run = tmp_path / "results/rounD/runs/trial/world_assets"
    run.mkdir(parents=True)
    (run / "frozen.json").write_text(json.dumps({
        "world_sources": {name: world.file_hash(road)}, "artifact_sha256": {},
        "control": {}, "deviation_thresholds": [1., 2.],
    }))
    monkeypatch.setattr(world, "DIRECTORY", run)
    monkeypatch.setattr(world, "ROOT", tmp_path)
    monkeypatch.setattr(world, "assets", lambda control, thresholds: thresholds)
    assert world.verify_frozen()[1] == [1., 2.]
    road.write_text("modified map reader")
    with pytest.raises(ValueError, match="Frozen world dependency changed"):
        world.verify_frozen()
