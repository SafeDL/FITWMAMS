"""Prepare, train, evaluate, or verify the highD scenario-condition Flow."""

import argparse
from pathlib import Path

from normalizing_flow.highD.data import build_scenario_dataset
from normalizing_flow.highD.evaluation import evaluate_tail_flow
from normalizing_flow.highD.train import train_natural_flow, train_tail_flow
from normalizing_flow.shared.utils import load_yaml, setup_logging
from tools.artifact_paths import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "train-natural", "evaluate", "verify"))
    command = parser.parse_args().command
    config_dir = Path(__file__).resolve().parent
    config_name = "natural.yaml" if command == "train-natural" else "tail.yaml"
    config = load_yaml(config_dir / config_name)

    if command == "verify":
        from normalizing_flow.highD.frozen_evidence import verify

        verify(config, config_dir=config_dir)
        return

    setup_logging()
    if command == "prepare":
        build_scenario_dataset(config, config_dir=config_dir)
        return

    commands = {"train": train_tail_flow, "train-natural": train_natural_flow, "evaluate": evaluate_tail_flow}
    commands[command](config, config_dir=config_dir, repo_root=PROJECT_ROOT)


if __name__ == "__main__":
    main()
