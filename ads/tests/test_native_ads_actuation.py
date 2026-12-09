"""Check deployed CaRL actions and observable reference releases."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ads.carl.base_adaptation import aligned
from ads.carl.native_base_adaptation import held_step
from ads.common.control import carl_action_commands
from hierarchical_world_model.src.curved_world import Control


@pytest.mark.parametrize("hold", [2,3])
@pytest.mark.parametrize("speed,actions", [(26., [[.4,.2],[-.8,-.15]]), (.04,[[-.9,-.3],[-.7,.2]])])
def test_second_observation_step_matches_two_action_alignment(hold, speed, actions):
    assets = SimpleNamespace(control=Control(), speed_limit=40.)
    state = np.array([0.,0.,0.,speed,-.3,-.06])
    initial = state[3:].copy()
    actual = []
    for f in range(5):
        if f in (0,hold):
            acceleration, rate = carl_action_commands(actions[int(f==hold)], steering=state[5],
                                                      speed=state[3],acceleration=state[4])
        state = held_step(state,acceleration,rate,4.8,assets)
        actual.append(state[:4])
    predicted = aligned(torch.tensor([actions],dtype=torch.float64),
                        torch.tensor(initial[None]),torch.tensor([hold]),torch.tensor([4.8],dtype=torch.float64),
                        assets.control,assets.speed_limit)
    np.testing.assert_allclose(predicted[0].numpy(),actual,atol=1e-10)



def test_reference_release_requires_the_leader_to_remain_observable():
    from ads.common.native_interaction_strata import maneuver
    ref=np.zeros((2,20,6))
    ref[1,:,0]=12.
    ref[:,:,3]=16.
    ref[1,9:,1]=4.
    scene=SimpleNamespace(paths=[SimpleNamespace(lane_end=[100.])], route_keys=["11:", "11:"],
                          size=np.array([[4.8,1.9],[4.8,1.9]]),activity=np.array([[0,19],[0,19]]))
    assert maneuver(scene,ref,"front_only","through") == ("corridor_release",9)
    scene.activity[1,1]=8
    assert maneuver(scene,ref,"front_only","through")[0] == "following"
