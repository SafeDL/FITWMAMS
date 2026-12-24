"""Adapt the archived highD source generator to the current deployed configuration."""

from pathlib import Path
from unittest.mock import patch

from ads.comparison import source_outcomes
from ads.comparison.highD.safety_stream import cohort_settings, freeze, sha256
from process_dataset.highD import run_risk_construction as source


def run():
    qualify = source._qualify

    def charged(job):
        result = qualify(job)
        # Same nominal tracking cost as GeneratedSource._materialise.
        result["physical_steps"] = (
            len(job[4]) if result["nominal_tracking_min_clearance_m"] is not None else 0
        )
        return result

    config = cohort_settings("highD_safety")
    config["runtime"]["workers"] = source.WORKERS
    out = source_outcomes.folder("highD")
    freeze(
        out / "config.json",
        {
            "settings": config,
            "adapter": sha256(Path(__file__)),
            "generator": sha256(Path(source.__file__)),
            "runner": sha256(Path(source_outcomes.__file__)),
        },
    )
    with (
        patch.object(source, "settings", return_value=config),
        patch.object(source, "_qualify", charged),
    ):
        source_outcomes.run("highD", 3)


if __name__ == "__main__":
    run()
