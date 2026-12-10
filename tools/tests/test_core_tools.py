"""Offline unit tests for core shared utilities in tools/."""

import json

import numpy as np
import pytest

from tools import dataset_paths, evt, external_workspace, figure_qa, plot_style, upstream_source
from tools.artifact_paths import PROJECT_ROOT


def test_evt_empirical_survival_and_fit_gpd_validation():
    values = np.array([1.0, 2.0, 3.0, 4.0, np.nan, np.inf])
    surv = evt.empirical_survival(values, np.array([0.5, 2.0, 4.0]))
    np.testing.assert_allclose(surv, [1.0, 0.5, 0.0])

    with pytest.raises(ValueError, match="at least one finite"):
        evt.empirical_survival(np.array([np.nan, np.inf]), 1.0)
    with pytest.raises(ValueError, match="at least five positive"):
        evt.fit_gpd_excess(np.array([0.1, 0.2, 0.3, 0.4]))


def test_evt_return_level_limits_and_model_roundtrip(tmp_path):
    with pytest.raises(ValueError, match="greater than one"):
        evt.return_level_from_params(period=1.0, u=1.0, xi=0.1, beta=0.5, exceedance_rate=0.2)

    exp_limit = evt.return_level_from_params(
        period=100.0, u=2.0, xi=0.0, beta=0.5, exceedance_rate=0.2
    )
    assert exp_limit == pytest.approx(2.0 + 0.5 * np.log(20.0))

    pareto_level = evt.return_level_from_params(
        period=100.0, u=2.0, xi=0.2, beta=0.5, exceedance_rate=0.2
    )
    assert pareto_level > exp_limit

    rng = np.random.default_rng(20260926)
    samples = rng.exponential(scale=1.2, size=400)
    model = evt.fit_evt_model(samples, bootstrap_samples=10, random_seed=20260926)
    out = tmp_path / "evt_model.json"
    model.to_json(out)
    reloaded = evt.GPDTailModel.from_dict(json.loads(out.read_text(encoding="utf-8")))

    assert reloaded.u == pytest.approx(model.u)
    assert reloaded.xi == pytest.approx(model.xi)
    assert reloaded.beta == pytest.approx(model.beta)
    assert reloaded.return_level(50) == pytest.approx(model.return_level(50))

    queries = np.array([model.u - 0.1, model.u + 0.5, model.u + 2.0])
    s = reloaded.survival(queries)
    scores = reloaded.score(queries)
    assert np.all(np.diff(s) <= 0.0)
    assert np.all(np.diff(scores) >= 0.0)


def test_dataset_paths_resolution_and_run_name_guard(monkeypatch):
    for domain in dataset_paths.CROSS_DATASETS:
        monkeypatch.delenv(f"FITWMAMS_{domain.upper()}_RUN", raising=False)
    monkeypatch.delenv("FITWMAMS_HIGHD_RUN", raising=False)

    assert dataset_paths.evt_calibration_path() == dataset_paths.EVT_CALIBRATION
    assert dataset_paths.world_directory("exiD") == PROJECT_ROOT / "results/hierarchical_world_model/exiD"
    assert dataset_paths.evt_directory("rounD") == PROJECT_ROOT / "results/evt/rounD"
    assert dataset_paths.ads_directory("inD", "vector_planner") == PROJECT_ROOT / "results/ads/inD/vector_planner"

    monkeypatch.setenv("FITWMAMS_EXID_RUN", "ablation_a")
    assert dataset_paths.world_directory("exiD") == PROJECT_ROOT / "results/hierarchical_world_model/exiD/runs/ablation_a"
    assert dataset_paths.evt_directory("exiD") == PROJECT_ROOT / "results/evt/exiD/runs/ablation_a"
    assert "exiD=ablation_a" in str(dataset_paths.evt_calibration_path())

    custom_world = PROJECT_ROOT / "results/hierarchical_world_model/rounD/runs/custom"
    assert dataset_paths.world_component(custom_world, "normalizing_flow") == (
        PROJECT_ROOT / "results/normalizing_flow/rounD/runs/custom"
    )
    assert dataset_paths.world_component(PROJECT_ROOT / "tmp_world", "normalizing_flow") == (
        PROJECT_ROOT / "tmp_world/flow"
    )

    for bad in ("../escape", "nested/run", ".."):
        monkeypatch.setenv("FITWMAMS_EXID_RUN", bad)
        with pytest.raises(ValueError):
            dataset_paths.world_directory("exiD")


def test_external_workspace_env_override_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FITWMAMS_EXTERNAL_ROOT", str(tmp_path))
    assert external_workspace.nuplan_workspace() == tmp_path.resolve() / "nuplan_workspace"

    monkeypatch.delenv("FITWMAMS_EXTERNAL_ROOT", raising=False)
    monkeypatch.setattr(external_workspace, "resolve_artifact_path", lambda _p: tmp_path / "missing")
    assert external_workspace.nuplan_workspace() == PROJECT_ROOT / "external_resources/nuplan_workspace"


def test_figure_qa_dynamic_env_and_plot_style_font_dir(tmp_path, monkeypatch):
    scripts_dir = tmp_path / "audit_scripts"
    scripts_dir.mkdir()
    target = scripts_dir / "audit_panel_alignment.py"
    target.write_text("# dummy\n", encoding="utf-8")

    monkeypatch.setenv("FITWMAMS_FIGURE_AUDIT_SCRIPTS", str(scripts_dir))
    assert figure_qa.audit_script("audit_panel_alignment.py") == target
    with pytest.raises(FileNotFoundError, match="FITWMAMS_FIGURE_AUDIT_SCRIPTS"):
        figure_qa.audit_script("nonexistent_auditor.py")

    monkeypatch.delenv("FITWMAMS_FIGURE_AUDIT_SCRIPTS", raising=False)
    monkeypatch.setattr(figure_qa, "AUDIT_SCRIPTS", tmp_path / "missing_dir")
    with pytest.raises(FileNotFoundError):
        figure_qa.audit_script("audit_panel_alignment.py")

    monkeypatch.setenv("FITWMAMS_FONT_DIR", str(tmp_path / "no_fonts"))
    plot_style._register_times_new_roman()


def test_tree_digest_is_deterministic_and_skips_worktree_metadata(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/a.py").write_text("x = 1\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/HEAD").write_text("ref")
    (tmp_path / "pkg/__pycache__").mkdir()
    (tmp_path / "pkg/__pycache__/a.cpython-310.pyc").write_bytes(b"\0")
    first = upstream_source.tree_digest(tmp_path, worktree=True)
    assert first == upstream_source.tree_digest(tmp_path, worktree=True)
    assert first["files"] == 1
    assert upstream_source.tree_digest(tmp_path)["files"] == 3
    (tmp_path / "pkg/a.py").write_text("x = 2\n")
    assert upstream_source.tree_digest(tmp_path, worktree=True)["tree_sha256"] != first["tree_sha256"]
