import numpy as np
import pytest
import torch

from ads.common.curved_execution_loss import diffusion_commands, flow_commands
from ads.common.nuplan.features import rear_offset
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.planner import PlannerTracker
from hierarchical_world_model.src.curved_world import Control, CurvedWorld, tangent
from normalizing_flow.src.curved_conditions import K_DIM, Scene
from process_dataset.src.curved_slots import FRAMES
from process_dataset.src.lanelet_graph import load_graph, recording_map


@pytest.mark.parametrize("integrate, tracker", [(diffusion_commands, PlannerTracker), (flow_commands, NativeTracker)])
def test_five_differentiable_commands_match_the_native_tracker(integrate, tracker):
    graph = load_graph(recording_map("exiD", 0, 0))
    lane = max(graph.lanes.values(), key=lambda item: item.path.s[-1])
    sizes = np.array([[4.7, 1.82]], dtype=np.float32)
    speed, limit = 43., 53.
    scene = Scene(graph, 0, (f"{lane.identifier}:",), np.asarray([0]), np.asarray([[0, FRAMES - 1]]),
                  np.asarray([0]), sizes, np.array([[.2, 0., 0., speed]], dtype=np.float32),
                  np.zeros((1, K_DIM), np.float32))
    path = scene.paths[0]
    progress = scene.initial_s()[0]
    reference = np.broadcast_to(np.r_[path.from_frenet(progress), speed, progress, 0.], (1, FRAMES, 6))
    control = Control(boundary_horizon_s=0.)
    world = CurvedWorld(scene, reference, mode="reference", speed_limit=limit, control=control)
    state = world.trace[0, 0]
    xy = state[:2].copy()
    observation = {"state": np.r_[xy, speed * tangent(state[2]), 0., 0.], "position": xy,
                   "heading": state[2], "offset": rear_offset(sizes)}
    times = np.arange(1, 81) * .1
    heading = .06 * (1 - np.exp(-times / 2.))
    plan = np.column_stack((speed * times - .20 * times**2, .12 * times**2, heading))
    native = tracker(plan, observation, 0)
    for _ in range(5):
        world.step(native.command(world), external=True)
    encoded = torch.tensor(np.column_stack((plan[:, :2], np.cos(heading), np.sin(heading)))[None], requires_grad=True)
    proposed = integrate(encoded, encoded.new_tensor([speed]), encoded.new_zeros(1), encoded.new_tensor(sizes),
                         encoded.new_tensor([observation["offset"]]), control, limit)
    np.testing.assert_allclose(proposed.detach().numpy()[0], world.commands[:5, 0], atol=2e-5, rtol=1e-4)
    proposed.square().mean().backward()
    assert torch.isfinite(encoded.grad).all()
