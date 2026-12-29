"""Verification contracts for M2 Deepening 300 dpi figures and terminology hygiene."""

import inspect
import re

from PIL import Image

from hierarchical_world_model.comparison import deepening_figures as figs


def test_no_forbidden_terms_or_prohibited_plots_in_renderer():
    src = inspect.getsource(figs)
    # Strip docstring & comment lines before checking plotted label strings
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]
    code = "\n".join(code_lines)
    assert "errorbar(" not in code
    assert "scatter(" not in code
    assert "forest_panel" not in code
    assert "臂" not in code
    # Ensure plotted labels inside quotes never expose isolated Emp/Det/Nom mode labels
    quoted = re.findall(r'"([^"]+)"', code)
    bad = [
        q
        for q in quoted
        if re.search(r"(?<![A-Za-z])(Emp|Det|Nom)(?![A-Za-z])", q) and "no Emp" not in q
    ]
    assert not bad, f"Forbidden terms in figure labels: {bad}"


def test_supplement_renderers_only_write_retained_figures(tmp_path, monkeypatch):
    from hierarchical_world_model.comparison import conformal_style_figures
    from tools import figure_paths

    root = figure_paths.FIGURES / "hierarchical_world_model"
    expected = {
        "conformal_handover/horizon_sensitivity_4domain.png",
        "style_takeover/observability_contraction_4domain.png",
        "style_takeover/benchmark_b_seams_4domain.png",
        "handover_deepening/coverage_and_cascade.png",
        "handover_deepening/external_npc_comparison.png",
        "handover_deepening/pillar1_realism_matrix.png",
        "handover_deepening/pillar3_stimulus_monotonicity.png",
    }
    monkeypatch.setattr(figure_paths, "FIGURES", tmp_path)
    staged = tmp_path / "hierarchical_world_model"
    conformal_style_figures.render_all()
    figs.render_all(staged / "handover_deepening")
    assert {
        p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()
    } == expected
    assert not list(root.rglob("*.pdf"))
    for relative in expected:
        for path in (staged / relative, root / relative):
            assert path.stat().st_size > 10_000
            with Image.open(path) as img:
                assert img.width == 2148
                assert min(img.info["dpi"]) >= 299
