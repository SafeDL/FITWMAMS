"""The diagnostic changes control ownership at a shared actual stimulus state."""

import numpy as np
import torch

from hierarchical_world_model.src.evaluation.common_prefix import (
    StimulusTargetAutonomy,
)
from hierarchical_world_model.src.evaluation.logged import (
    logged_traffic_rollout,
)
from hierarchical_world_model.src.takeover import TakeoverController
from hierarchical_world_model.tests.test_logged_traffic_evaluation import fixture
from hierarchical_world_model.tests.traffic_context import THETA


def test_target_admission_uses_identical_complete_prefix_and_preserves_others():
    torch.set_num_threads(1)
    arrays, plan, u = fixture(60)
    full = logged_traffic_rollout(arrays, plan, u, controller=TakeoverController(THETA))
    branch = logged_traffic_rollout(
        arrays, plan, u, controller=StimulusTargetAutonomy(THETA, forced_slots=[0])
    )
    for key in ("states", "actions", "base_actions"):
        np.testing.assert_array_equal(branch[key][:, :25], full[key][:, :25])
    assert not branch["takeover_owned"][0, :25, 0].any()
    assert branch["takeover_started"][0, 25, 0]
    assert not branch["takeover_started"][0, 25, 1:].any()
    assert branch["takeover_owned"][0, 25:, 0].all()
    assert branch["road_step_calls"].item() == 60
