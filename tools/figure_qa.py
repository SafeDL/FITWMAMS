"""Panel alignment and rendered geometry checks for manuscript figures."""

import json
import os
import runpy
import string
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from tools.figure_paths import save_research_figure, temporary_geometry_pdf


def _audit_scripts_dir() -> Path:
    env_dir = os.environ.get("FITWMAMS_FIGURE_AUDIT_SCRIPTS")
    if env_dir:
        return Path(env_dir).expanduser()
    candidates = (
        Path.home() / ".codex/skills/nature-figure/scripts",
        Path.home() / ".gemini/config/plugins/mycodexskills/skills/nature-figure/scripts",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def audit_script(name):
    base = _audit_scripts_dir()
    script = base / name
    if not script.is_file():
        raise FileNotFoundError(
            f"Cannot find {name} in {base}. "
            "Set FITWMAMS_FIGURE_AUDIT_SCRIPTS to the directory containing the figure auditors."
        )
    return script


@lru_cache(maxsize=1)
def _load_auditor(script: Path):
    return runpy.run_path(str(script))


def require_panel_alignment(figure, **options):
    auditor = _load_auditor(audit_script("audit_panel_alignment.py").resolve())
    return auditor["require_matplotlib_panel_alignment"](figure, **options)


def audit_manuscript_render(figure, stem):
    """Check the text, fonts and collisions in the temporary print rendering."""
    import pymupdf

    with temporary_geometry_pdf(figure) as pdf:
        with pymupdf.open(pdf) as document:
            families = sorted(
                {
                    span["font"]
                    for page in document
                    for block in page.get_text("dict")["blocks"]
                    if "lines" in block
                    for line in block["lines"]
                    for span in line["spans"]
                }
            )
        if not all("timesnewroman" in f.lower().replace(" ", "") for f in families):
            raise RuntimeError(f"Unexpected rendered font family in {stem}: {families}")

        collision_report = pdf.with_suffix(".collisions.json")
        checks = {"fonts": {"families": families, "all_times_new_roman": True}}
        return_codes = {}
        for name, script, options in (
            ("text", "audit_pdf_text.py", ["--min-pt", "5", "--json"]),
            (
                "collisions",
                "audit_figure_collisions.py",
                ["--json-out", str(collision_report)],
            ),
        ):
            run = subprocess.run(
                [sys.executable, str(audit_script(script)), str(pdf), *options],
                text=True,
                capture_output=True,
                check=False,
            )
            return_codes[name] = run.returncode
            try:
                checks[name] = (
                    json.loads(run.stdout)
                    if name == "text"
                    else json.loads(collision_report.read_text())
                )
            except (FileNotFoundError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"Invalid {name} audit for {stem}: {run.stderr}"
                ) from error
            if run.stderr:
                checks[name + "_stderr"] = run.stderr

    checks["return_codes"] = return_codes
    if any(return_codes.values()):
        raise RuntimeError(f"Rendered QA blocked {stem}: {checks}")
    return checks


def save_audited_panels(figure, axes, destination):
    """Export an audited figure and return its verification evidence."""
    labels = string.ascii_lowercase[:len(axes)]
    if len(axes) > 1:
        for label, axis in zip(labels, axes, strict=True):
            axis.annotate(
                f"({label})", (0, 1), xycoords="axes fraction", xytext=(-8, 6),
                textcoords="offset points", va="bottom", weight="bold",
                fontsize=10.5, gid=f"panel-label-{label}",
            )
    figure.canvas.draw()
    alignment = require_panel_alignment(figure, axes=axes, panel_ids=labels, strict=True)
    rendering = audit_manuscript_render(figure, destination.stem)
    path = save_research_figure(figure, destination)
    return path, {"alignment": alignment, "rendering": rendering}
