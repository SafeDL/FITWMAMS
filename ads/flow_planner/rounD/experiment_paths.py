"""Locations of the frozen traffic world and the policy repair experiment."""

from process_dataset.rounD.config import RESULTS
from tools.artifact_paths import PROJECT_ROOT as ROOT

FROZEN = ROOT / "results/hierarchical_world_model/rounD"
OUTPUT = ROOT / "results/ads/rounD/flow_planner"
INDEPENDENT = OUTPUT / "independent"
TRAINING = OUTPUT / "repair/observed_routes"

if RESULTS != FROZEN:
    raise ValueError(f"Frozen policy repair requires the traffic world at {FROZEN}, selected {RESULTS}")
