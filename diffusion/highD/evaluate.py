#!/usr/bin/env python3
"""Evaluate a highD joint-background diffusion model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion.src.data import output_directory  # noqa: E402
from diffusion.src.evaluation import evaluate_background_diffusion  # noqa: E402
from hierarchical_world_model.src.core.utils import (
    load_yaml,
    setup_logging,
)  # noqa: E402

CONFIG = ROOT / "diffusion/config.yaml"


def main() -> None:
    setup_logging()
    config = load_yaml(CONFIG)
    cohort = output_directory(config, CONFIG.parent) / "cohorts/cut_in.npz"
    if not cohort.is_file():
        raise FileNotFoundError(f"Missing {cohort}. Run python -m diffusion.highD.prepare")
    evaluate_background_diffusion(config, config_dir=CONFIG.parent)


if __name__ == "__main__":
    main()
