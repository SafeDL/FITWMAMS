"""Analyze saved traffic-response evidence at the physical-event level."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hierarchical_world_model.src.evaluation.response.audit import (
    audit_execution,
    support,
)
from hierarchical_world_model.src.evaluation.response.behavior import analyze_behavior
from hierarchical_world_model.src.evaluation.response.handover import analyze_handover
from hierarchical_world_model.src.evaluation.response.report import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("behavior", "handover", "audit", "summarize", "all"),
        default="all",
        nargs="?",
    )
    phase = parser.parse_args().phase
    torch.set_num_threads(1)
    if phase in ("behavior", "all"):
        analyze_behavior()
    if phase in ("handover", "all"):
        analyze_handover()
    if phase in ("audit", "all"):
        audit_execution()
        support()
    if phase in ("summarize", "all"):
        summarize()


if __name__ == "__main__":
    main()
