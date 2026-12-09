"""Run Lanelet2 world stages with the selected dataset's local assets."""

import argparse
import sys

from hierarchical_world_model.src import curved_calibration, curved_evaluation, curved_qualification


def main(dataset):
    stages = {
        "calibrate_npc": curved_calibration.main,
        "evaluate": curved_evaluation.main,
        "qualify": curved_qualification.main,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    options = parser.parse_args(sys.argv[1:2])
    stages[options.stage](dataset, sys.argv[2:])
