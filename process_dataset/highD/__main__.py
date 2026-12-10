"""Prepare, fit, and export the highD natural-driving dataset."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from hierarchical_world_model.src.core.sequential_dataset import (
    CANONICAL_SEQUENCE_PROTOCOL,
    prepare_sequential_dataset,
    sequence_cache_owner_dir,
)
from hierarchical_world_model.src.core.utils import load_yaml, setup_logging
from process_dataset.highD.event_bank import (
    _sequence_splits,
    build_testing_event_bank,
    write_event_bank,
)
from process_dataset.highD.evt_pipeline import (
    evt_output_paths,
    fit_evt,
    load_evt_context,
)
from process_dataset.highD.natural_event_playback import (
    NaturalPlaybackOptions,
    render_natural_tail_event_gif,
    render_natural_tail_events,
)
from process_dataset.highD.natural_segments import validate_lateral_integrity
from process_dataset.highD.preprocessing_pipeline import (
    build_natural_segments_dataset,
    natural_output_paths,
)
from process_dataset.shared.io_utils import load_config
from tools.figure_paths import research_figure_directory

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def extract(args) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    build_natural_segments_dataset(
        config_path=Path(args.config).resolve(),
        recording_override=args.recordings,
    )


def fit_evt_command(args) -> None:
    summary = fit_evt(args.config.resolve())
    print(
        json.dumps(
            {
                "calibration_scope": summary["calibration_scope"],
                "calibration_segments": summary["source"]["calibration_segments"],
                "u": summary["u"],
                "xi": summary["xi"],
                "beta": summary["beta"],
                "exceedance_rate": summary["exceedance_rate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def prepare_sequences(args) -> None:
    setup_logging(args.log_level)
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    protocol = str(config["dataset"]["sequence_protocol"])
    if protocol != CANONICAL_SEQUENCE_PROTOCOL:
        raise ValueError(
            f"dataset.sequence_protocol must be {CANONICAL_SEQUENCE_PROTOCOL!r}"
        )
    manifest = prepare_sequential_dataset(
        config,
        config_dir=config_path.parent,
        rebuild=args.rebuild,
        max_sequences=args.max_sequences,
    )
    owner = sequence_cache_owner_dir(config, config_dir=config_path.parent)
    print(f"Prepared canonical sequence cache: {owner / 'sequence_cache'}")
    print(
        f"{manifest['num_sequences']} sequences, "
        f"{manifest['future_transition_frames']} transitions each"
    )


def build_event_bank(args) -> None:
    context = load_evt_context(args.config.resolve())
    evt_paths = evt_output_paths(context)
    model_path = evt_paths["model"]
    model = json.loads(model_path.read_text(encoding="utf-8"))
    segment_path = Path(context["preprocessing_paths"]["segment_csv"]).resolve()
    grouping = context["config"]["event_grouping"]
    bank_cfg = context["config"]["event_bank"]
    result = build_testing_event_bank(
        pd.read_csv(segment_path),
        evt_threshold=float(model["u"]),
        exceedance_rate=float(model["exceedance_rate"]),
        split_by_event=_sequence_splits(context["sequence_cache"]),
        seed=int(bank_cfg["seed"]),
        min_shared_actors=int(grouping["min_shared_actors"]),
        min_actor_overlap=float(grouping["min_actor_overlap"]),
        max_group_span_windows=float(grouping["max_group_span_windows"]),
    )
    result.summary["evt_model"] = str(model_path)
    result.summary["source_segment_csv"] = str(segment_path)
    write_event_bank(result, context["event_bank_dir"])
    print(json.dumps(result.summary, ensure_ascii=False, indent=2))


def render_playbacks(args) -> None:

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("extract")
    sub.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    sub.add_argument(
        "--recordings",
        default=None,
        help='Optional override: "all" or comma-separated recording IDs.',
    )
    sub.set_defaults(run=extract)

    sub = commands.add_parser("fit-evt")
    sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    sub.set_defaults(run=fit_evt_command)

    sub = commands.add_parser("prepare-sequences")
    sub.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    sub.add_argument("--rebuild", action="store_true")
    sub.add_argument("--max-sequences", type=int)
    sub.add_argument("--log-level", default="INFO")
    sub.set_defaults(run=prepare_sequences)

    sub = commands.add_parser("build-event-bank")
    sub.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
    )
    sub.set_defaults(run=build_event_bank)

    sub = commands.add_parser("render-playbacks")
    sub.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    sub.add_argument("--output-dir", default=None)
    sub.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Render the top-k highest-risk tail contexts; use <=0 for all rows.",
    )
    sub.add_argument(
        "--random-count",
        type=int,
        default=0,
        help="Randomly render this many rows from the complete natural-segment cohort.",
    )
    sub.add_argument("--random-seed", type=int, default=20260813)
    sub.add_argument(
        "--cohort",
        choices=("all", "lane-change", "strict-cutin", "no-lane-change"),
        default="all",
        help="Semantic cohort used with --random-count.",
    )
    sub.add_argument("--frame-stride", type=int, default=1)
    sub.set_defaults(run=render_playbacks)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
