"""Shared plotting style for paper-oriented result figures."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

# Low-saturation academic blue/orange palette shared across all manuscript figures.
PAPER_BLUE_DARK = "#3D6385"    # Primary highlight for "Ours"
PAPER_BLUE_MID = "#6B8BA8"
PAPER_BLUE_LIGHT = "#AEBFD1"
PAPER_ORANGE_DARK = "#B56E45"  # Primary comparison / increase accent
PAPER_ORANGE_MID = "#CF9672"
PAPER_ORANGE_LIGHT = "#E8C6AE"
PAPER_INK = "#2B3540"
PAPER_MUTED = "#64707D"
PAPER_GRID = "#DCE2E8"
PAPER_BG_NEUTRAL = "#F5F6F7"

REAL_COLOR = PAPER_BLUE_MID
GENERATED_COLOR = PAPER_ORANGE_MID
SAMPLED_COLOR = PAPER_BLUE_DARK
REFERENCE_COLOR = PAPER_INK
PAPER_FIGURE_DPI = 300
IEEE_DOUBLE_WIDTH = 7.16
IEEE_SINGLE_WIDTH = 3.5
PAPER_SERIF_FONTS = [
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "Liberation Serif",
    "DejaVu Serif",
]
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
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.titlesize": 11.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.handlelength": 1.45,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.2,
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


def freeze_layout(fig: Any) -> None:
    """Keep constrained axes fixed across screen, print audit and PNG renderers."""
    if fig.get_constrained_layout():
        fig.set_dpi(PAPER_FIGURE_DPI)
        fig.canvas.draw()
        fig.set_layout_engine("none")


def style_axes(ax: Any, *, grid: bool = True, axis: str = "both") -> None:
    if grid:
        ax.grid(True, axis=axis, color=PAPER_GRID, linewidth=0.45, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.65, color=REFERENCE_COLOR)


def signed_heatmap(ax, values, rows, columns, limit):
    """Encode paired changes by color, reserving hatching for absent pairs."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    data = np.asarray(values, dtype=float)
    if data.shape != (len(rows), len(columns)) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected one value per row and column and a positive color limit")
    cmap = LinearSegmentedColormap.from_list(
        "paired", [PAPER_BLUE_DARK, PAPER_BLUE_LIGHT, PAPER_BG_NEUTRAL,
                   PAPER_ORANGE_LIGHT, PAPER_ORANGE_DARK], N=513,
    )
    image = ax.imshow(data, cmap=cmap, vmin=-limit, vmax=limit,
                      aspect="auto", interpolation="nearest")
    for y, x in np.argwhere(~np.isfinite(data)):
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor="white",
                               edgecolor=PAPER_MUTED, linewidth=0, hatch="///", rasterized=True))
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(.5, len(columns) - 1), minor=True)
    ax.set_yticks(np.arange(.5, len(rows) - 1), minor=True)
    ax.tick_params(which="both", length=0)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.spines[:].set_visible(False)
    return image
