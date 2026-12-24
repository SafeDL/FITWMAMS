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
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
