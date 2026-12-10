"""Run Lanelet2 world stages for exiD or inD."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exiD", "inD"))
    parser.add_argument("stage", choices=("calibrate_npc", "evaluate", "qualify"))
    options = parser.parse_args(sys.argv[1:3])

    from hierarchical_world_model.exid_ind import (
        curved_calibration,
        curved_evaluation,
        curved_qualification,
    )

    stages = {
        "calibrate_npc": curved_calibration.main,
        "evaluate": curved_evaluation.main,
        "qualify": curved_qualification.main,
    }
    stages[options.stage](options.dataset, sys.argv[3:])


if __name__ == "__main__":
    main()
