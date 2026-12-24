import numpy as np
import torch

from hierarchical_world_model.src.core.dynamics import (
    DynamicsConfig,
    KinematicTrafficDynamics,
)
from hierarchical_world_model.src.paired_feasibility import Rule
from hierarchical_world_model.src.paired_straight import integrate
from hierarchical_world_model.src.paired_trajectory import evaluate


def test_nominal_unicycle_translation_and_control():
    state = np.array([1.0, 3.0, 24.0, 0.9, 0.0, 0.0])
    u = np.random.default_rng(20260926).uniform([-6, -0.1], [4, 0.1], size=(37, 2))
    expected = []
    dynamics = KinematicTrafficDynamics(DynamicsConfig(speed_max_mps=100))
    current = torch.from_numpy(state[None])
    for command in u:
        current = dynamics.step(
            current,
            torch.from_numpy(command[None]),
            torch.ones(1, dtype=torch.bool),
            0.04,
        )
        expected.append(
            [
                *current[0, :2].numpy(),
                np.arctan2(current[0, 3].item(), current[0, 2].item()),
            ]
        )
    np.testing.assert_allclose(integrate(state, u, 0.04), expected, atol=1e-10)


def test_whole_path_feasibility_with_one_late_hit():
    pose = np.zeros((16, 37, 3))
    pose[:, :, 0] = 12.0
    altered = pose.copy()
    altered[0, -1, 0] = 0.2
    size = np.array([[4.0, 2.0]] * 2)

    def run(rule, road=True):
        return evaluate(
            rule,
            size,
            1,
            [pose, altered],
            {},
            lambda u: np.zeros_like(pose),
            lambda p: np.full(len(p), road),
            None,
            audit=True,
        )

    assert run(Rule()).trigger
    assert not run(Rule(votes=15)).trigger
    assert run(Rule(), False).preexisting
