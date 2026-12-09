"""Shared plotting style for paper-oriented result figures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

REAL_COLOR = "#4E749E"
GENERATED_COLOR = "#CC7D47"
SAMPLED_COLOR = "#638E6B"
REFERENCE_COLOR = "#333333"
PAPER_FIGURE_DPI = 300
IEEE_DOUBLE_WIDTH = 7.2
IEEE_SINGLE_WIDTH = 3.5
PAPER_SERIF_FONTS = [
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "Liberation Serif",
    "DejaVu Serif",
]
PAPER_PANEL_LABELSIZE = 16.0
PAPER_SIX_PANEL_FIGSIZE = (14.4, 8.2)
PAPER_SIX_PANEL_LAYOUT = {"pad": 1.05, "w_pad": 1.35, "h_pad": 1.65}
PAPER_PANEL_RC = {
    "font.family": "serif",
    "font.serif": PAPER_SERIF_FONTS,
    "mathtext.fontset": "stix",
    "mathtext.rm": "STIXGeneral",
    "mathtext.it": "STIXGeneral:italic",
    "mathtext.bf": "STIXGeneral:bold",
    "axes.unicode_minus": False,
    "font.size": 13.0,
    "axes.titlesize": 16.0,
    "axes.labelsize": 15.0,
    "xtick.labelsize": 13.5,
    "ytick.labelsize": 13.5,
    "legend.fontsize": 13.0,
    "figure.titlesize": 16.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.45,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
}


def configure_matplotlib() -> Any:
    """Configure matplotlib for deterministic, serif, mathtext-ready figures."""
    cache_dir = Path(tempfile.gettempdir()) / "tread_matplotlib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

    import matplotlib

    matplotlib.use("Agg", force=True)
    matplotlib.rcParams.update(PAPER_PANEL_RC)
    return matplotlib


def get_pyplot() -> Any:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    return plt


def _register_times_new_roman() -> None:
    """Register genuine Times New Roman font files when available."""
    from matplotlib import font_manager

    env_dir = os.environ.get("FITWMAMS_FONT_DIR")
    font_dir = (
        Path(env_dir).expanduser()
        if env_dir
        else Path.home() / ".local/share/fonts/MicrosoftTimesNewRoman"
    )
    if font_dir.is_dir():
        for path in font_dir.glob("*.TTF"):
            font_manager.fontManager.addfont(str(path))
        for path in font_dir.glob("*.ttf"):
            font_manager.fontManager.addfont(str(path))


def manuscript_pyplot() -> Any:
    """Use the project palette with Times New Roman at IEEE manuscript size."""
    plt = get_pyplot()
    _register_times_new_roman()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.sf": "Times New Roman",
        "mathtext.tt": "Times New Roman",
        "mathtext.cal": "Times New Roman",
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": REFERENCE_COLOR,
        "axes.labelcolor": REFERENCE_COLOR,
        "text.color": REFERENCE_COLOR,
        "xtick.color": REFERENCE_COLOR,
        "ytick.color": REFERENCE_COLOR,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.4,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": None,
    })
    return plt


def style_axes(ax: Any, *, grid: bool = True, axis: str = "both") -> None:
    if grid:
        ax.grid(True, axis=axis, color="#E6E6E6", linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.65, color=REFERENCE_COLOR)
