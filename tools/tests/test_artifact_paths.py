import json

import pytest

from tools import artifact_paths as paths


def configure(tmp_path, monkeypatch, mappings):
    manifest = tmp_path / "migration.json"
    manifest.write_text(json.dumps({"path_mappings": mappings}))
    monkeypatch.setattr(paths, "MIGRATION_MANIFEST", manifest)
    paths._load_migration.cache_clear()


def test_longest_prefix_chain_and_boundaries(tmp_path, monkeypatch):
    target = tmp_path / "current"
    configure(tmp_path, monkeypatch, [
        {"source": "/old", "destination": "/intermediate"},
        {"source": "/old/special", "destination": str(target)},
        {"source": "/intermediate", "destination": str(target / "other")},
    ])
    assert paths.resolve_artifact_path('/old/special/a.json') == target / 'a.json'
    assert paths.resolve_artifact_path('/old/a.json') == target / 'other/a.json'
    assert str(paths.resolve_artifact_path('/older/a.json')) == '/older/a.json'


def test_runtime_references_do_not_rewrite_frozen_bytes(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.json"
    original = b'{"path": "/old/a.npz", "/old/manifest.json": "unchanged-hash"}\n'
    frozen.write_bytes(original)
    configure(tmp_path, monkeypatch, [
        {"source": "/old", "destination": str(tmp_path / "current")},
    ])
    raw = paths.read_artifact_json(frozen)
    runtime = paths.read_artifact_json(frozen, relocate=True)
    assert raw['path'] == '/old/a.npz'
    assert runtime['path'] == str(tmp_path / 'current/a.npz')
    assert runtime[str(tmp_path / 'current/manifest.json')] == 'unchanged-hash'
    assert frozen.read_bytes() == original


def test_cycle_is_rejected(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch, [
        {"source": "/first", "destination": "/second"},
        {"source": "/second", "destination": "/first"},
    ])
    with pytest.raises(ValueError, match="Cyclic"):
        paths.resolve_artifact_path('/first/a.npz')


def test_explicit_runtime_mount_after_migration_does_not_cycle(tmp_path, monkeypatch):
    canonical = tmp_path / "not_mounted"
    mounted = tmp_path / "actual_mount"
    mounted.mkdir()
    configure(tmp_path, monkeypatch, [{"source": str(mounted), "destination": str(canonical)}])
    manifest = paths.MIGRATION_MANIFEST
    doc = json.loads(manifest.read_text())
    doc["runtime_mounts"] = [{"canonical": str(canonical), "mounted": str(mounted)}]
    manifest.write_text(json.dumps(doc))
    assert paths.resolve_artifact_path(mounted / "model.pth") == mounted / "model.pth"
    assert paths.resolve_artifact_path(canonical / "model.pth") == mounted / "model.pth"
    # A restored canonical mount takes precedence; metadata stays unchanged.
    canonical.mkdir()
    assert paths.resolve_artifact_path(mounted / "model.pth") == canonical / "model.pth"


def test_real_migration_resolves_legacy_highd_dataset():
    paths._load_migration.cache_clear()
    resolved = paths.resolve_artifact_path(
        "/home/hp/FITWMAMS/highD_dataset/Matlab/data/01_tracks.csv"
    )
    assert resolved == paths.PROJECT_ROOT / "natural_dataset/highD/data/01_tracks.csv"
    assert resolved.is_file()
    assert paths.resolve_artifact_path(
        "/home/hp/FITWMAMS/process_highD/config.yaml"
    ) == paths.PROJECT_ROOT / "process_dataset/highD/config.yaml"
    assert paths.resolve_artifact_path(
        "/home/hp/FITWMAMS/results/highd_shared_training_data/highd_sequence_cache/sequence_cache/manifest.json"
    ) == paths.PROJECT_ROOT / "natural_dataset/highD/prepared/sequence_cache/manifest.json"


def test_relative_frozen_lane_cohort_resolves_to_retained_result():
    resolved = paths.resolve_artifact_path(
        "results/hierarchical_world_model/reference_guided_traffic_evaluation/lane_cohort.json",
        base=paths.PROJECT_ROOT,
    )
    assert resolved == paths.PROJECT_ROOT / "results/hierarchical_world_model/highD/evidence/reference/lane_cohort.json"
    assert resolved.is_file()


@pytest.mark.parametrize(("recorded", "current"), [
    (
        "/media/hp/DATA1/nuplan_workspace/FITWMAMS_round/cross_topology/recordings/10.npz",
        "results/hierarchical_world_model/rounD/execution/recordings/10.npz",
    ),
    (
        "/media/hp/DATA/nuplan_workspace/exp/danger_knowledge/validity_retest/ordinary_501_original_policy.npz",
        "results/ads/highD/validation/road_geometry/ordinary_501_original_policy.npz",
    ),
    (
        "/media/hp/DATA/nuplan_workspace/FITWMAMS_results/behavior_coverage_repair/"
        "adaptive_subset/C/repeat_0/A/search",
        "results/ads/highD/training_inputs/full_budget_search/repeat_0/inherited_prefix/search",
    ),
])
def test_retained_frozen_paths_resolve_after_retiring_obsolete_parents(recorded, current):
    resolved = paths.resolve_artifact_path(recorded)
    assert resolved == paths.PROJECT_ROOT / current
    assert resolved.exists()


def test_moved_checkout_applies_history_before_rebasing_project(tmp_path, monkeypatch):
    original = tmp_path / "previous"
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(paths, "PROJECT_ROOT", checkout)
    manifest = tmp_path / "migration.json"
    manifest.write_text(json.dumps({
        "project_root": str(original),
        "path_mappings": [
            {"source": "/former-volume", "destination": str(original / "trial")},
            {"source": str(original / "trial"), "destination": str(original / "results")},
        ],
    }))
    monkeypatch.setattr(paths, "MIGRATION_MANIFEST", manifest)
    assert paths.resolve_artifact_path("/former-volume/weights.pt") == checkout / "results/weights.pt"
    assert paths.resolve_artifact_path(original / "unchanged.csv") == checkout / "unchanged.csv"


def test_relocated_execution_source_keeps_original_evidence(tmp_path, monkeypatch):
    import hashlib

    source = tmp_path / "ads/flow_planner/rounD/training.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"renamed import")
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    original = hashlib.sha256(b"former import").hexdigest()
    old = tmp_path / "ads/flow_planner/rounD/v3_training.py"
    configure(tmp_path, monkeypatch, [{"source": str(old), "destination": str(source)}])
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    manifest = json.loads(paths.MIGRATION_MANIFEST.read_bytes())
    manifest["execution_sources"] = {
        "ads/flow_planner/rounD/training.py": {"recorded_sha256": original, "installed_sha256": actual}
    }
    paths.MIGRATION_MANIFEST.write_text(json.dumps(manifest))
    evidence = tmp_path / "protocol.json"
    raw = json.dumps({"sources": {"ads/flow_planner/rounD/v3_training.py": original}, "weights_sha256": original}).encode()
    evidence.write_bytes(raw)
    view = paths.read_experiment_json(evidence)
    assert view["sources"] == {"ads/flow_planner/rounD/training.py": actual}
    assert view["weights_sha256"] == original
    assert evidence.read_bytes() == raw
    source.write_bytes(b"unexpected implementation")
    assert hashlib.sha256(source.read_bytes()).hexdigest() != view["sources"]["ads/flow_planner/rounD/training.py"]


def test_frozen_result_paths_in_a_moved_checkout_and_external_store(tmp_path, monkeypatch):
    original = tmp_path / "original"
    checkout = tmp_path / "checkout"
    external = tmp_path / "weights"
    relative = "results/inD/runs/traffic_world_v2"
    current = "results/hierarchical_world_model/inD"
    checkpoint = "results/exiD/weights.pth"
    configure(tmp_path, monkeypatch, [
        {"source": str(original / relative), "destination": str(original / current)},
        {"source": str(original / checkpoint), "destination": str(external / "weights.pth")},
    ])
    manifest = paths.MIGRATION_MANIFEST
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "project_root": str(original)}))
    monkeypatch.setattr(paths, "PROJECT_ROOT", checkout)
    frozen = tmp_path / "frozen.json"
    evidence = json.dumps({relative: [str(original / relative), checkpoint, "trial-id"]})
    frozen.write_text(evidence)
    assert paths.read_experiment_json(frozen) == {
        current: [str(checkout / current), str(external / "weights.pth"), "trial-id"]
    }
    assert frozen.read_text() == evidence


def test_recorded_protocol_checks_merged_sources_and_preserves_fingerprint(tmp_path, monkeypatch):
    old = "ads/retired.py"
    current = "ads/active.py"
    before, after = "a" * 64, "b" * 64
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    configure(tmp_path, monkeypatch, [{"source": str(tmp_path / old), "destination": str(tmp_path / current)}])
    manifest = json.loads(paths.MIGRATION_MANIFEST.read_bytes())
    manifest["domain_execution_sources"] = {"inD": {current: {"recorded_sha256": before, "installed_sha256": after}}}
    paths.MIGRATION_MANIFEST.write_text(json.dumps(manifest))
    protocol = tmp_path / "protocol.json"
    original = {"sources": {old: before, current: after}, "weights_sha256": before}
    encoded = json.dumps(original).encode()
    protocol.write_bytes(encoded)
    installed = {"sources": {current: after}, "weights_sha256": before}
    assert paths.recorded_protocol(protocol, installed, dataset="inD") == original
    assert protocol.read_bytes() == encoded
    with pytest.raises(ValueError, match="Frozen protocol differs"):
        paths.recorded_protocol(protocol, {**installed, "weights_sha256": after}, dataset="inD")
    with pytest.raises(ValueError, match="Conflicting evidence"):
        paths.recorded_protocol(protocol, installed, dataset="exiD")
    original["sources"][old] = "c" * 64
    protocol.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Conflicting evidence"):
        paths.recorded_protocol(protocol, installed, dataset="inD")
