"""Canonical image-only destinations for scientific figures.

Numeric evidence stays beside the experiment. Figure paths identify a project directory.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.artifact_paths import PROJECT_ROOT as ROOT
from tools.artifact_paths import resolve_artifact_path
from tools.plot_style import PAPER_FIGURE_DPI

FIGURES = ROOT / "figures"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def research_figure_directory(destination: str | Path) -> Path:
    """Return the root figure directory for a project destination."""
    path = Path(os.path.abspath(Path(destination).expanduser()))
    if path.is_relative_to(FIGURES):
        return path
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Scientific figure destination must identify a project directory: {path}")
    relative = path.relative_to(ROOT)
    parts = list(relative.parts)
    if parts and parts[0] == "results":
        parts.pop(0)
    parts = [part for part in parts if part != "figures"]
    # World-model figures are grouped directly by topic, unlike the source tables.
    if parts[:2] == ["hierarchical_world_model", "dataset_comparison"]:
        del parts[1]
    return FIGURES.joinpath(*parts)


def research_figure_path(destination: str | Path) -> Path:
    path = Path(destination)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(
            f"Scientific figures require a raster image, not {path.suffix or 'an unspecified format'}"
        )
    target = resolve_artifact_path(research_figure_directory(path.parent) / path.name)
    if not target.is_relative_to(FIGURES):
        raise ValueError(f"Scientific figure destination must stay in {FIGURES}: {target}")
    return target


def save_research_figure(figure, destination: str | Path, **kwargs) -> Path:
    """Save a PNG or JPEG at the project's uniform 300 dpi resolution."""
    path = research_figure_path(destination)
    if any(ax.tables for ax in getattr(figure, "axes", ())):
        raise ValueError("论文表格应由源数据在论文中编辑，不能输出为科研图片")
    declared = kwargs.get("format")
    if declared and "." + declared.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Scientific figure format must be a raster image: {declared}")
    if declared and declared.lower() != path.suffix[1:].lower():
        raise ValueError("Scientific figure format and filename extension must agree")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=PAPER_FIGURE_DPI, **kwargs)
    return path


@contextmanager
def temporary_geometry_pdf(figure):
    """Expose a temporary PDF to font/layout audits, then remove it on any exit."""
    with TemporaryDirectory(prefix="figure_geometry_") as directory:
        path = Path(directory) / "geometry.pdf"
        figure.savefig(path)
        yield path
