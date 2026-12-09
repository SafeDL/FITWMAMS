#!/usr/bin/env python3
"""Render selected highD natural driving segments to GIF."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from process_dataset.src.io_utils import load_config  # noqa: E402
from process_dataset.src.natural_event_playback import (  # noqa: E402
    NaturalPlaybackOptions,
    render_natural_tail_event_gif,
    render_natural_tail_events,
)
from process_dataset.src.natural_segments import validate_lateral_integrity  # noqa: E402
from process_dataset.src.preprocessing_pipeline import natural_output_paths  # noqa: E402

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "highD/config.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Render the top-k highest-risk tail contexts; use <=0 for all rows.",
    )
    parser.add_argument(
        "--random-count",
        type=int,
        default=0,
        help="Randomly render this many rows from the complete natural-segment cohort.",
    )
    parser.add_argument("--random-seed", type=int, default=20260813)
    parser.add_argument(
        "--cohort",
        choices=("all", "lane-change", "strict-cutin", "no-lane-change"),
        default="all",
        help="Semantic cohort used with --random-count.",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config_path = Path(args.config).resolve()
    cfg = load_config(str(config_path))
    paths = natural_output_paths(cfg, config_path)
    segments = pd.read_csv(paths["segment_csv"])
    validate_lateral_integrity(segments, source=str(paths["segment_csv"]))
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else paths["out_dir"]
        / "playbacks"
        / ("evt_tail" if int(args.random_count) <= 0 else "random_audit")
    )
    from tools.figure_paths import research_figure_directory

    output_dir = research_figure_directory(output_dir)
    options = NaturalPlaybackOptions(frame_stride=max(int(args.frame_stride), 1))
    if int(args.random_count) <= 0:
        evt_summary = json.loads(
            (paths["out_dir"] / "evt_summary.json").read_text(encoding="utf-8")
        )
        tail = segments.loc[segments["event_risk"] > float(evt_summary["u"])]
        render_natural_tail_events(
            config_path=config_path,
            contexts=tail,
            output_dir=output_dir,
            risk_trace_npz=paths["risk_trace_npz"],
            top_k=int(args.top_k),
            options=options,
        )
        return

    if args.cohort == "lane-change":
        segments = segments.loc[segments["num_lane_changes"] > 0]
    elif args.cohort == "strict-cutin":
        segments = segments.loc[segments["num_strict_cutins"] > 0]
    elif args.cohort == "no-lane-change":
        segments = segments.loc[segments["num_lane_changes"] == 0]
    if segments.empty:
        raise RuntimeError(f"No rows available for cohort={args.cohort!r}")
    count = min(int(args.random_count), len(segments))
    selected = segments.sample(n=count, random_state=int(args.random_seed))
    selected = selected.sort_values("segment_id", kind="mergesort")
    output_dir.mkdir(parents=True, exist_ok=True)
    for rank, (_, row) in enumerate(selected.iterrows(), start=1):
        segment_id = str(row["segment_id"]).replace("/", "_")
        render_natural_tail_event_gif(
            config_path=config_path,
            segment_row=row,
            output_path=(
                output_dir / f"natural_random_{args.cohort}_{rank:03d}_{segment_id}.gif"
            ),
            risk_trace_npz=paths["risk_trace_npz"],
            options=options,
        )


if __name__ == "__main__":
    main()
