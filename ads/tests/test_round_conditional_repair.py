import numpy as np
import torch

from ads.flow_planner.rounD.conditional_repair_policy import CONTEXT_WIDTH, ConditionalRepair, observed_context


def test_context_uses_current_visibility_and_sorts_by_measured_distance():
    neighbors = np.zeros((5, 3, 11), dtype=np.float32)
    neighbors[0, 0] = 5.
    neighbors[1, -1, :8] = [8., 0., 1., 0., 1., 0., 2., 4.]
    neighbors[3, -1, :8] = [3., 0., 1., 0., 3., 0., 2., 4.]
    focal = np.zeros(16, dtype=np.float32)
    focal[4] = 2.
    features = {"ego_current_state": focal, "neighbor_agents_past": neighbors}

    context = observed_context(features)

    assert context.shape == (CONTEXT_WIDTH,)
    positions = context[6:-1].reshape(3, 9)
    np.testing.assert_allclose(positions[:, 0], [.15, .4, 0.])
    np.testing.assert_allclose(positions[:, 4], [.1, -.1, 0.])
    np.testing.assert_allclose(positions[:, -1], [1., 1., 0.])


def test_zero_initialization_and_supervised_gradient_isolation():
    model = ConditionalRepair(8)
    context = torch.ones((3, CONTEXT_WIDTH))
    predicted, _ = model(context)
    assert torch.count_nonzero(predicted) == 0

    for label, active, inactive in ((1, model.brake, model.pace), (2, model.pace, model.brake)):
        model.zero_grad(set_to_none=True)
        output, _ = model(context, torch.full((3,), label, dtype=torch.long))
        output.sum().backward()
        assert torch.count_nonzero(active[-1].bias.grad) > 0
        assert torch.count_nonzero(inactive[-1].bias.grad) == 0
        assert model.router[-1].bias.grad is None
