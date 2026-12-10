"""Symmetric project-local output and figure paths across datasets."""

import os
from pathlib import Path

from tools.artifact_paths import PROJECT_ROOT

MAPPED_EXIT_WORLD = "traffic_world_mapped_exits"
NATIVE_TRACKER_REPAIR = "policy_repair_native_tracker"

CROSS_DATASETS = ("exiD", "rounD", "inD")
EVT_COMPARISON = PROJECT_ROOT / "results/evt/dataset_comparison"
EVT_CALIBRATION = EVT_COMPARISON / "calibration.csv"


def _is_single_name(name: str) -> bool:
    return Path(name).name == name and name not in {".", ".."}


def _run_name(env_var: str) -> str:
    name = os.environ.get(env_var, "")
    if name and not _is_single_name(name):
        raise ValueError(f"{env_var} must be a single experiment directory name")
    return name


def evt_calibration_path() -> Path:
    """Keep the aggregate with the exact selection of input runs."""
    names = [_run_name(f"FITWMAMS_{domain.upper()}_RUN") for domain in CROSS_DATASETS]
    if not any(names):
        return EVT_CALIBRATION
    selection = [f"{domain}={name}" for domain, name in zip(CROSS_DATASETS, names)]
    return EVT_COMPARISON.joinpath("runs", *selection, EVT_CALIBRATION.name)


def world_directory(dataset: str, run: str | None = None) -> Path:
    canonical = PROJECT_ROOT / "results/hierarchical_world_model" / dataset
    selected = _run_name(f"FITWMAMS_{dataset.upper()}_RUN") if run is None else run
    if not selected or selected in (MAPPED_EXIT_WORLD, "traffic_world"):
        return canonical
    if not _is_single_name(selected):
        raise ValueError("Expected a single experiment directory name")
    return canonical / "runs" / selected


def evt_directory(dataset: str) -> Path:
    name = _run_name(f"FITWMAMS_{dataset.upper()}_RUN")
    canonical = PROJECT_ROOT / "results/evt" / dataset
    if name and name not in (MAPPED_EXIT_WORLD, "traffic_world"):
        return canonical / "runs" / name
    return canonical


def ads_directory(dataset: str, planner: str) -> Path:
    return PROJECT_ROOT / "results/ads" / dataset / planner


def world_component(world: Path, component: str) -> Path:
    """Place the prior and reference outputs next to their dataset counterparts."""
    world_root = PROJECT_ROOT / "results/hierarchical_world_model"
    if not world.is_relative_to(world_root):
        return world / ("flow" if component == "normalizing_flow" else component)
    return (PROJECT_ROOT / "results" / component) / world.relative_to(world_root)
