"""Check real distribution loading, including the fitted natural Flow asset."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from ads.common.setup import REPO_ROOT, load_world
from hierarchical_world_model.src.composition import HierarchicalWorldSampler


def test_generated_road_admission_runs_before_diffusion(monkeypatch):
    from hierarchical_world_model.src import composition

    states = np.zeros((7, 6), np.float32)
    states[0, 2] = 20
    states[1, :4] = (30, 6, 20, 0)
    sampler = object.__new__(HierarchicalWorldSampler)
    sampler.flow_schema = sampler.diffusion_contract = {}
    sampler.generated_road = {"lane_centers_m": [-4, 0, 4], "lane_width_m": 4}
    monkeypatch.setattr(
        composition,
        "prepare_flow_condition",
        lambda *args, **kwargs: {"c0_states": states},
    )
    scenario = SimpleNamespace(
        c0=np.zeros((1, 26)),
        slot_mask=np.array([[1, 0, 0, 0, 0, 0]], bool),
        vehicle_dimensions=np.tile([4.8, 1.8], (1, 7, 1)),
    )
    with pytest.raises(ValueError, match="generated initial environment is invalid"):
        sampler._compose(scenario, scenario_seed=1, motion_seed=1)


@pytest.mark.parametrize("distribution", ["tail_generated", "natural_generated"])
def test_registered_generator_loads_its_declared_population(distribution):
    settings = yaml.safe_load(
        (REPO_ROOT / "ads/configs/highd.yaml").read_text()
    )
    if (
        distribution == "natural_generated"
        and not (REPO_ROOT / settings["evaluation"]["natural_flow_checkpoint"]).exists()
    ):
        pytest.skip("natural Flow is fitted by the formal experiment stage")
    settings["runtime"]["device"] = "cpu"
    sampler, _, _, assets = load_world(settings, distribution=distribution)
    assert sampler.flow.training is False
    assert len(assets["flow_checkpoint"]) == 64


def test_natural_checkpoint_cannot_silently_replace_tail_flow():
    checkpoint = REPO_ROOT / "results/normalizing_flow/highD/natural/checkpoints/scenario_flow.pt"
    if not checkpoint.exists():
        pytest.skip("natural Flow has not been fitted")
    with pytest.raises(ValueError, match="evt_tail Flow checkpoint"):
        HierarchicalWorldSampler(
            flow_checkpoint=checkpoint,
            diffusion_checkpoint=Path("unused"),
            diffusion_contract=Path("unused"),
            repo_root=REPO_ROOT,
        )
