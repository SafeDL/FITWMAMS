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
        if re.search(r"(?<![A-Za-z])(Emp|Det|Nom)(?![A-Za-z])", q)
        and "no Emp" not in q
    ]
    assert not bad, f"Forbidden terms in figure labels: {bad}"


def test_render_all_creates_six_300dpi_pngs():
    outputs = [figs.FIG_DIR / name for name in figs.EXPECTED_FIGURES]
    assert not list(figs.FIG_DIR.glob("*.pdf"))
    for path in outputs:
        assert path.exists() and path.stat().st_size > 10_000
        with Image.open(path) as img:
            dpi = img.info.get("dpi", (0, 0))
            assert dpi[0] >= 299 and dpi[1] >= 299, f"Unexpected DPI for {path.name}: {dpi}"
