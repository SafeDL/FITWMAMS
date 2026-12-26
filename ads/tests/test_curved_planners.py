"""Planner controls and observed states on ramps, roundabouts and intersections."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from highway_env.vehicle.kinematics import Vehicle

from ads.common import new_ads_adaptation_data
from ads.common.curved_execution_loss import diffusion_commands, flow_commands
from ads.common.lanelet_witness import execution_labels
from ads.common.nuplan.features import rear_offset
from ads.flow_planner.rounD.conditional_repair import (
    CONTEXT_WIDTH,
    ConditionalRepair,
    observed_context,
)
from ads.flow_planner.rounD.flow_lqr import HORIZONS, ROLLOUT_STEPS, lqr_rollout
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.flow_planner.rounD.observed_witness import ResponseScene, nearest_lanes
from ads.flow_planner.rounD.planner import (
    PlannerTracker,
    build_observation,
    protective_acceleration,
)
from ads.flow_planner.rounD.search_allocation import CostBalancedRoots
from ads.vector_planner.inD import (
    conditional,
    development,
    independent,
    panels,
    repair,
    search,
)
from ads.vector_planner.inD import witnesses as witness
from ads.vector_planner.inD.admission import checks, pair_offroad
from ads.vector_planner.inD.model import STATIONS, TAU, VectorTransformer
from ads.vector_planner.inD.recovery import LIMITS, motion_adjustment
from hierarchical_world_model.rounD.reference_feasibility import preview_actor
from hierarchical_world_model.rounD.world import (
    DT,
    FORECAST,
    NPC,
    Control,
    World,
    WorldAssets,
    controls_forecast,
    tangent,
)
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.conditions import Scene
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.exid_ind.lanelet_graph import load_graph, recording_map
from process_dataset.rounD.config import N
from process_dataset.rounD.road import Route

# rounD Flow-Planner


@pytest.mark.parametrize(
    "integrate, tracker",
    [(diffusion_commands, PlannerTracker), (flow_commands, NativeTracker)],
)
def test_five_differentiable_commands_match_the_native_tracker(integrate, tracker):
    from hierarchical_world_model.exid_ind.curved_world import (
        Control,
        CurvedWorld,
        tangent,
    )
    from normalizing_flow.exid_ind.curved_conditions import K_DIM, Scene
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


# rounD conditional policy repair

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


# rounD Flow-Planner LQR tracking

@pytest.mark.parametrize("speed0,speed_plan,curvature", [(6., 7., .04), (.0, .0, .0), (8., 5., -.03)])
def test_differentiable_lqr_matches_native_tracker_and_vehicle(speed0, speed_plan, curvature):
    length, width, offset, steering = 4.7, 1.9, 1.3, .02
    control = Control()
    path = speed_plan * np.arange(1, 81) * .1
    heading = path * curvature
    xy = np.column_stack((np.sin(heading) / curvature, (1 - np.cos(heading)) / curvature)) if curvature else np.column_stack((path, heading))
    poses = np.column_stack((xy, heading))
    policy = torch.tensor(np.column_stack((xy, np.cos(heading), np.sin(heading)))[None], requires_grad=True)
    parameters = [torch.tensor([value]) for value in (speed0, steering, length, offset)]
    commands, outcomes = lqr_rollout(policy, *parameters, control)
    observation = {"state": np.array([offset, 0., speed0, 0., 0., 0.]), "offset": offset, "heading": 0.}
    tracker = NativeTracker(poses, observation, 0)
    state = SimpleNamespace(frame=0, size=np.array([[length, width]]), trace=np.zeros((ROLLOUT_STEPS + 1, 1, 6)))
    vehicle = Vehicle(None, [offset, 0.], heading=0., speed=speed0)
    vehicle.LENGTH, vehicle.MIN_SPEED = length, 0.
    actual, path = [], []
    for n in range(ROLLOUT_STEPS + 1):
        state.frame = n
        state.trace[n, 0] = [*vehicle.position, vehicle.heading, vehicle.speed, 0., steering]
        path.append(np.r_[vehicle.position - offset * tangent(vehicle.heading), vehicle.speed])
        if n == ROLLOUT_STEPS:
            break
        acceleration, steering = tracker.command(state)
        acceleration = np.clip(acceleration, max(-control.brake_limit, -vehicle.speed / DT), control.accel_limit)
        steering = np.clip(steering, -control.steering_limit, control.steering_limit)
        vehicle.act({"acceleration": float(acceleration), "steering": float(steering)})
        vehicle.step(DT)
        actual.append([acceleration, steering])
    expected = np.column_stack([np.interp(HORIZONS, np.arange(len(path)) * DT, signal) for signal in np.array(path).T])
    np.testing.assert_allclose(commands[0].detach(), actual[:5], atol=2e-5)
    np.testing.assert_allclose(outcomes[0].detach(), expected, atol=2e-5)
    (commands.square().sum() + outcomes.square().sum()).backward()
    assert bool(torch.isfinite(policy.grad).all())


# rounD counterfactuals from observed routes

def test_observed_route_uses_lanelet_ids_and_ignores_hidden_actor_routes():
    road = graph()
    ego_route = road.route((next(iter(road.circulating)),))
    anchor = road.point_index.data[len(road.point_owner) // 2]
    index = len(road.point_owner) // 2
    pose = np.r_[anchor, road.point_heading[index], 8., 0., 0.]
    visible_lane = int(nearest_lanes(road, pose[None])[0])
    assert visible_lane in road.lanes
    scene = SimpleNamespace(graph=road, size=np.tile([4., 2.], (3, 1)), physical=np.zeros((3, 9)),
                            paths=(ego_route, object(), object()))
    traces = np.vstack((pose, pose, np.full(6, np.nan)))[None]
    world = SimpleNamespace(scene=scene, frame=0, trace=traces, present=np.array([[True, True, False]]))
    first = ResponseScene(world)
    scene.paths = (ego_route, None, None)
    world.trace[0, 2] = pose
    after = ResponseScene(world)
    assert first.paths[0] is ego_route
    assert first.paths[1].lane_ids[0] == visible_lane
    assert first.paths[1] is after.paths[1]
    assert first.paths[2] is after.paths[2] is None


# exiD and inD observation masks

def test_recorded_controls_preserve_planner_specific_entry_masks(monkeypatch):
    data = new_ads_adaptation_data
    frames = np.arange(data.FRAMES)
    scene = SimpleNamespace(
        size=np.array([[4.0, 2.0], [4.0, 2.0]]),
        activity=np.array([[0, data.FRAMES - 1], [5, 20]]),
    )
    raw = np.zeros((2, data.FRAMES, 5))
    raw[:, :, 3] = 3.0 + frames * data.DT
    raw[:, :, 2] = 0.1 * frames * data.DT
    observations = SimpleNamespace(scene=lambda record, slot: (scene, raw, None))
    monkeypatch.setattr(data, "WorldInput", lambda log: log)
    carl = data.recorded_inputs(observations, {"recording_id": 0, "slot_index": 0})
    vector = data.recorded_world(scene, raw)
    np.testing.assert_array_equal(carl.trace[:, 0], vector.trace[:, 0])
    np.testing.assert_allclose(vector.trace[1:, 1, 4], 1.0)
    np.testing.assert_array_equal(carl.trace[:8, 1, 4:], 0.0)
    np.testing.assert_array_equal(carl.trace[8:21, 1], vector.trace[8:21, 1])
    np.testing.assert_array_equal(carl.trace[21:, 1, 4:], 0.0)


# rounD vehicle entry and exit

def test_late_actor_enters_road_and_causal_history_at_its_boundary():
    path = Route(np.array([[0., 0.], [100., 0.]]), [1], [100.])

    class StraightRoad:
        circulating = frozenset()
        def __init__(self):
            self.lanes = {}

        def route(self, ids):
            return path

        def on_road(self, pose, size):
            return np.ones(np.asarray(pose).shape[:-1], bool)

    graph = StraightRoad()
    physical = np.array([[.12, 0., 0., 6., 4.5, 1.9, 12., 12., 12., 0., 0., 0.],
                         [.26, 0., 0., 4., 4.5, 1.9, 7., 7., 7., 0., 0., 0.]])
    scene = Scene(((1,), (1,)), np.array([1, 1]), physical, graph, np.array([[0, N - 1], [3, N - 1]]))
    pos = np.stack([12 + 6 * DT * np.arange(N), 26 + 4 * DT * np.maximum(0, np.arange(N) - 3)])
    ref = np.zeros((2, N, 6))
    ref[..., 0] = ref[..., 4] = pos
    ref[..., 3] = physical[:, 3, None]
    assets = WorldAssets(np.zeros((16, 2, len(FORECAST), 3)), NPC(12, 1.4, 2.5, 1., 1., 1.5), Control(), .6, 1.)
    world = World(scene, ref, assets)
    assert len(world.road.vehicles) == 1
    assert build_observation(world)["slots"].tolist() == [0]
    assert protective_acceleration(world, 1.) == 1.
    for _ in range(3):
        world.step((0., 0.), external=True)
    assert world.present[:, 1].sum() == 1
    assert len(world.road.vehicles) == 2
    assert build_observation(world)["slots"].tolist() == [0, 1]
    np.testing.assert_array_equal(world.trace[3, 1, :2], [26., 0.])
    world.step((0., 0.), external=True)
    np.testing.assert_allclose(world.trace[4, 1, :2], [26. + 4 * DT, 0.])
    projected, active, failure = preview_actor(scene, 1, ref[1], assets.control)
    np.testing.assert_array_equal(active[:5], world.present[:5, 1])
    np.testing.assert_allclose(projected[3:5], world.trace[3:5, 1, :3])
    assert failure == -1


def test_map_only_constraint_predicts_the_real_first_step():
    state = np.array([3., 2., .81, 6.2])
    steer = np.array([-.33, .11])
    prediction = controls_forecast(state, 4.4, np.array([-5., 2.]), steer, np.array([DT, .2]))
    beta = np.arctan(.5 * np.tan(steer))
    np.testing.assert_allclose(prediction[:, 0, 0], state[0] + DT * state[3] * np.cos(state[2] + beta))
    np.testing.assert_allclose(prediction[:, 0, 2], state[2] + DT * 2 * state[3] / 4.4 * np.sin(beta))


def test_named_run_isolates_evt_and_application_outputs(monkeypatch):
    import subprocess
    import sys

    monkeypatch.setenv("FITWMAMS_ROUND_RUN", "independent")
    subprocess.run([sys.executable, "-c", """
from tools.artifact_paths import PROJECT_ROOT
from process_dataset.exid_ind import calibrate_topology_evt as evt
from process_dataset.rounD import events
from process_dataset.rounD import config as paths
from ads.flow_planner.rounD import gate_a_panel
from tools.figure_paths import research_figure_directory
assert evt.evt_directory("rounD") == events.EVT == PROJECT_ROOT / "results/evt/rounD/runs/independent"
assert paths.RESULTS == PROJECT_ROOT / 'results/hierarchical_world_model/rounD/runs/independent'
assert events.WORK == paths.WORK == paths.RESULTS / 'execution'
assert gate_a_panel.PANEL == paths.RESULTS / 'gate_a/panel.json'
assert research_figure_directory(paths.RESULTS) == PROJECT_ROOT / 'figures/hierarchical_world_model/rounD/runs/independent'
"""], check=True)


# rounD search budget

def test_ring_cem_direction_and_disabled_updates_reproduce_mutations():
    from ads.flow_planner.rounD import elite_search as cem

    result = cem.control()
    assert result["objective_mean"] > 0


def test_terminal_exploration_uses_still_safe_roots():
    population = CostBalancedRoots()
    population.register_context(0, "verified-root", 1.)
    population.register(0, "collision-proof")
    population.account("verified-root", 600, True)
    population.register_context(1, "failed-without-proof", .97)
    population.register_context(2, "safe-risky-root", .84)
    population.safe_status.add(2)
    population._exploratory_round(np.random.default_rng(20260926))
    assert set(population.current) == {0, 2}


def test_root_yield_uses_charged_physical_steps_and_survives_checkpoint():
    population = CostBalancedRoots()
    population.account("cheap", 320, True)
    population.account("slow", 1300, True)
    population.account("slow", 680, False)
    assert population.rate("cheap") > population.rate("slow")
    state = json.loads(json.dumps(population.state()))
    copy = CostBalancedRoots()
    copy.recent, copy.successes, copy.safe_status = (
        state["recent"], state["successes"], state["safe_status"]
    )
    copy.load_costs()
    assert copy.rate("cheap") == population.rate("cheap")
    assert copy.rate("slow") == population.rate("slow")


# inD VectorPlanner

def vector_inputs(count):
    route = torch.zeros(count, len(STATIONS), 8)
    route[..., 0] = torch.as_tensor(STATIONS)
    route[..., 2] = 1.
    neighbors = torch.zeros(count, 32, 21, 11)
    ego = torch.zeros(count, 11)
    ego[:, 0], ego[:, 10] = 4., 1.25
    route[..., 0] += ego[:, None, 10]
    return route, neighbors, ego


def test_vector_output_ignores_history_of_an_actor_not_currently_visible():
    torch.manual_seed(9)
    network = VectorTransformer().eval()
    route, neighbors, ego = vector_inputs(2)
    poisoned_prefix = neighbors.clone()
    poisoned_prefix[:, 6, :-1] = torch.randn(2, 20, 11) * 1.e4
    poisoned_prefix[:, 6, -1, :8] = torch.randn(2, 8) * 1.e4
    with torch.inference_mode():
        normal = network(route, neighbors, ego)
        modified = network(route, poisoned_prefix, ego)
    assert normal.shape == (2, 80, 4)
    assert torch.isfinite(normal).all()
    torch.testing.assert_close(normal, modified, atol=0., rtol=0.)


def test_conditional_policy_exactly_reloads_and_starts_at_base(tmp_path):
    inputs = vector_inputs(3)
    inputs[1][1, 2, :, 8] = 1.
    original = VectorTransformer().eval()
    wrapped = conditional.ConditionalVectorTransformer.from_base(original).eval()
    for name, architecture, network in (("base", "vector_planner", original),
                                        ("conditional", conditional.ARCHITECTURE, wrapped)):
        path = tmp_path / f"{name}.pth"
        torch.save(dict(architecture=architecture, state_dict=network.state_dict()), path)
        loaded = conditional.load_policy("cpu", path)
        assert loaded.algorithm == "vector_planner"
        torch.testing.assert_close(network.state_dict(), loaded.network.state_dict(), atol=0., rtol=0.)
        if architecture == conditional.ARCHITECTURE:
            torch.testing.assert_close(original.state_dict(), loaded.network.base.state_dict(), atol=0., rtol=0.)
            with torch.inference_mode():
                torch.testing.assert_close(loaded.network.base(*inputs), loaded.network(*inputs), atol=0., rtol=0.)
    with torch.no_grad():
        wrapped.conditional_repair.road.output[-1].bias.fill_(.3)
    poisoned = inputs[1].clone()
    poisoned[:, 6, :, :8] = torch.randn_like(poisoned[:, 6, :, :8]) * 1.e4
    with torch.inference_mode():
        normal = wrapped(*inputs, return_logits=True, return_residuals=True)
        modified = wrapped(inputs[0], poisoned, inputs[2], return_logits=True, return_residuals=True)
    torch.testing.assert_close(normal, modified, atol=0., rtol=0.)


def test_conditional_expert_credit_is_owner_only_and_bypasses_shared_head():
    network = conditional.ConditionalVectorTransformer(VectorTransformer()).train()
    inputs = vector_inputs(3)
    repair_head = network.conditional_repair
    with torch.no_grad():
        for owner, name in enumerate(conditional.EXPERT_NAMES, 1):
            getattr(repair_head, name).output[-1].bias.fill_(.1 * owner)
    plan = network(*inputs, owner=torch.tensor([1, 2, 3]))
    torch.testing.assert_close(plan, network(*inputs), atol=0., rtol=0.)
    groups = repair.parameter_groups(network)
    parameters = groups["shared"] + groups["experts"] + groups["router"]
    for index in range(3):
        grads = torch.autograd.grad(plan[index, :15, :2].sum(), parameters, retain_graph=True, allow_unused=True)
        assert all(grad is None for grad in grads[:len(groups["shared"])])
        start = len(groups["shared"])
        for expert, name in enumerate(conditional.EXPERT_NAMES):
            stop = start + len(tuple(getattr(repair_head, name).parameters()))
            values = grads[start:stop]
            assert any(torch.count_nonzero(value) for value in values) is (expert == index)
            start = stop
        assert any(torch.count_nonzero(value) for value in grads[-len(groups["router"]):])


def test_router_neutral_loss_ignores_perturbed_train_observations():
    factual = torch.randn(3, 4, requires_grad=True)
    natural = torch.randn(2, 4, requires_grad=True)
    tail_safe = torch.randn(3, 4, requires_grad=True)
    active = torch.tensor([False, True, True])
    loss = repair.neutral_loss(factual, natural, tail_safe, active)
    expected = (torch.nn.functional.cross_entropy(factual[:1], torch.zeros(1, dtype=torch.long))
                + torch.nn.functional.cross_entropy(natural, torch.zeros(2, dtype=torch.long))
                + torch.nn.functional.cross_entropy(tail_safe, torch.zeros(3, dtype=torch.long))) / 3.
    torch.testing.assert_close(loss, expected)
    assert torch.count_nonzero(torch.autograd.grad(loss, factual)[0][1:]) == 0
    all_active = repair.neutral_loss(factual, natural, tail_safe, torch.ones(3, dtype=torch.bool))
    expected_fallback = .5 * (torch.nn.functional.cross_entropy(natural, torch.zeros(2, dtype=torch.long))
                              + torch.nn.functional.cross_entropy(tail_safe, torch.zeros(3, dtype=torch.long)))
    torch.testing.assert_close(all_active, expected_fallback)


def test_sector_context_is_causal_and_detects_front_rear_side_neighbors():
    _, neighbors, ego = vector_inputs(2)
    neighbors[0, 0, -1, :9] = torch.tensor([6., 0., 1., 0., 1., 0., 2., 4.5, 1.])
    neighbors[0, 1, -1, :9] = torch.tensor([-7., 0., 1., 0., 8., 0., 2., 4.5, 1.])
    neighbors[0, 2, -1, :9] = torch.tensor([3., 5., 1., 0., 2., 0., 2., 4.5, 1.])
    poisoned = neighbors.clone()
    poisoned[:, 6, -1, :8] = 1.e4
    clean = conditional.sector_context(neighbors, ego)
    assert clean.shape == (2, conditional.SECTOR_FEATURES)
    torch.testing.assert_close(clean, conditional.sector_context(poisoned, ego), atol=0., rtol=0.)
    assert clean[0, 0] == 1. and clean[0, 1] > .7 and clean[0, 2] > 0.
    assert clean[0, 3] == 1. and clean[0, 4] > .7 and clean[0, 5] > 0.
    assert clean[0, 6] > .7 and clean[0, 7] == pytest.approx(.4)
    assert torch.count_nonzero(clean[1, :7]) == 0


def test_expert_residuals_are_channel_bounded_and_directly_trainable():
    network = conditional.ConditionalVectorTransformer(VectorTransformer()).train()
    experts = [getattr(network.conditional_repair, name) for name in conditional.EXPERT_NAMES]
    with torch.no_grad():
        for expert in experts:
            expert.output[-1].bias.fill_(.3)
        experts[0].output[-1].bias.fill_(-.3)
    plan, residuals = network(*vector_inputs(3), return_residuals=True)
    assert plan.shape == (3, 80, 4)
    assert residuals.shape == (3, 3, 20, 3)
    assert torch.count_nonzero(residuals[:, :2, :, 1:]) == 0
    limits = torch.tensor([[conditional.BRAKE_LIMIT, 0., 0.],
                           [conditional.PACE_LIMIT, 0., 0.],
                           conditional.ROAD_LIMIT])
    torch.testing.assert_close(residuals.abs(), (limits * math.tanh(.3))[None, :, None].expand_as(residuals))
    assert (residuals[:, 0, :, 0] < 0).all() and (residuals[:, 1, :, 0] > 0).all()
    factual = residuals.clone()
    loss = repair.quiet_loss(factual, residuals, residuals, torch.tensor([False, True, True]))
    expected = torch.cat((factual[:1], residuals, residuals)).square().mean()
    torch.testing.assert_close(loss, expected)
    gradients = torch.autograd.grad(loss, [factual, *(expert.output[-1].bias for expert in experts),
                                           network.conditional_repair.router[-1].bias], allow_unused=True)
    assert torch.count_nonzero(gradients[0][1:]) == 0
    assert all(torch.count_nonzero(gradient) for gradient in gradients[1:-1])
    assert gradients[-1] is None
    with torch.no_grad():
        for expert in experts:
            expert.output[-1].bias.mul_(1000.)
        _, saturated = network(*vector_inputs(1), return_residuals=True)
        torch.testing.assert_close(saturated.abs(), limits[None, :, None].expand_as(saturated), atol=0., rtol=0.)


def test_zero_residual_decoder_damps_initial_frenet_error():
    model = VectorTransformer()
    d0, yaw0, speed, offset = .58, .21, 5., 1.31
    ego = torch.zeros(1, 11)
    ego[:, [0, 8, 9, 10]] = torch.tensor([speed, d0, yaw0, offset])
    direction = torch.tensor([math.cos(yaw0), -math.sin(yaw0)])
    normal = torch.stack((-direction[1], direction[0]))
    center = torch.tensor([offset, 0.])
    route = torch.zeros(1, len(STATIONS), 8)
    route[..., :2] = center - d0 * normal + torch.as_tensor(STATIONS, dtype=torch.float32)[:, None] * direction
    route[..., 2:4] = direction

    predicted = model.decode(route, ego, torch.zeros(1, 20, 3))[0]
    position = predicted[:, :2] + offset * predicted[:, 2:4]
    time = torch.arange(1, 81) / 10.
    yaw = torch.atan2(predicted[:, 3], predicted[:, 2]) + yaw0
    torch.testing.assert_close((position - center) @ normal + d0, d0 * (-time / TAU).exp(), atol=5e-6, rtol=0.)
    torch.testing.assert_close(yaw, yaw0 * (-time / TAU).exp(), atol=1e-6, rtol=0.)


def test_quintic_joins_measured_position_velocity_and_heading():
    delta, yaw, speed_delta = LIMITS
    params = torch.tensor([[0., delta, yaw, 7., 0., delta, 1.25, speed_delta, -.25]], dtype=torch.float64)
    time = torch.tensor([0., 1.e-5, 1.25, 1.3], dtype=torch.float64)
    position, heading = motion_adjustment(params, time)
    np.testing.assert_allclose(position[0, 0], [0., delta])
    assert heading[0, 0] == yaw
    np.testing.assert_allclose((position[0, 1] - position[0, 0]) / time[1], [speed_delta, -.25], atol=1.e-7)
    torch.testing.assert_close(position[0, 2:], torch.zeros_like(position[0, 2:]), atol=0., rtol=0.)
    torch.testing.assert_close(heading[0, 2:], torch.zeros_like(heading[0, 2:]), atol=0., rtol=0.)


def test_candidate_admission_is_paired_by_window_and_maneuver():
    base = pd.DataFrame({"task": ["through"] * 7, "site_id": [1] * 7, "offroad": [True] * 7})
    candidate = base.assign(offroad=False)
    pairs = pair_offroad(base, candidate)
    assert pairs == dict(before=7, after=0, eliminated=7, added=0, one_sided_p=1. / 128.)
    with pytest.raises(ValueError, match="do not pair"):
        pair_offroad(base, candidate.assign(site_id=2))


@pytest.mark.parametrize(
    ("violation", "site_3_right", "fallbacks", "expected"),
    [
        (24, 0, 0, True),
        (24, 1, 0, True),
        (25, 0, 0, False),
        (24, 2, 0, False),
        (24, 0, 1, False),
    ],
)
def test_base_admission_gate_checks_all_four_criteria(violation, site_3_right, fallbacks, expected):
    rows = pd.DataFrame(dict(
        site_id=[3] * 8 + [1] * 88,
        task=["right"] * 32 + ["through"] * 32 + ["left"] * 32,
        offroad=False,
        violation=False,
        official_fallbacks=0,
    ))
    rows.loc[:site_3_right - 1, "offroad"] = True
    rows.loc[:violation - 1, "violation"] = True
    if fallbacks:
        rows.loc[0, "official_fallbacks"] = fallbacks
    progress = {side: {"unconstrained_metric": {"passed": True}} for side in ("right", "through", "left")}
    assert all(checks(rows, progress).values()) is expected


def test_geometry_witness_tries_zero_first_and_replays_on_the_frozen_prefix(monkeypatch):
    failed = SimpleNamespace(trace=np.zeros((11, 1, 6)), present=np.ones((11, 1), dtype=bool),
                             commands=np.zeros((10, 1, 2)))
    attempts = []

    def execute(entry, assets, tracker, prefix, response):
        np.testing.assert_array_equal(prefix, failed.commands[:5, 0])
        attempts.append(response.preferred)
        return SimpleNamespace(**vars(failed), frame=10, safe=response.preferred == .5), []

    monkeypatch.setattr(search, "execute", execute)
    monkeypatch.setattr(search, "verified_world", lambda world: world.safe)
    found, _, rows, cost = search.geometry_witness(None, None, failed, search.WITNESS_CAP, frames=(5,))

    assert search.GEOMETRY_ACCEL == (0., -.5, .5, -1.4, -3.)
    assert attempts == [0., -.5, .5, .5]
    assert found["geometry"][0] == 5
    assert [row["replay_steps"] for row in rows] == [0, 0, 10]
    assert cost == 40


@pytest.mark.parametrize("field", ("root_sha256", "exogenous_sha256"))
def test_development_identity_isolation_checks_each_key_independently(field):
    row = dict(root_sha256="a" * 64, exogenous_sha256="b" * 64)
    excluded = set(), set()
    panels.add_exclusions([row], excluded)
    different = dict(root_sha256="c" * 64, exogenous_sha256="d" * 64)
    with pytest.raises(ValueError, match="held root or exogenous stream"):
        panels.add_exclusions([dict(different, **{field: row[field]})], excluded)
    before = pd.DataFrame([row], index=["same_instance"])
    after = before.assign(**{field: different[field]})
    with pytest.raises(ValueError, match="identical root and exogenous"):
        development.align(before, after, "tail")


def test_repair_arms_apply_identical_train_and_keep_anchors(monkeypatch):
    def factual_loss(plan, batch, active, assets):
        return [(plan - .8).square()] * len(repair.train.WEIGHTS)

    monkeypatch.setattr(repair.train, "costs", factual_loss)

    def executed_loss(plan, batch, assets, *, per_anchor=False):
        losses = (plan - batch["target"]).square().mean((1, 2))
        return losses if per_anchor else losses.mean()

    monkeypatch.setattr(repair, "executed_loss", executed_loss)
    original = repair.constrain_step
    projections = []

    def constrain_step(group, before, gradients):
        assert len(gradients) == 3
        report = original(group, before, gradients)
        assert max(report["actual_normalized_dots"]) <= 1.e-9
        projections.append(report)
        return report

    monkeypatch.setattr(repair, "constrain_step", constrain_step)
    inputs = dict(zip(repair.model.FIELDS, vector_inputs(1), strict=True))
    factual = dict(inputs, base_plan=torch.zeros(1, 15, 4))
    natural = dict(inputs, base_plan=torch.full((1, 15, 4), .05), target=.8)
    tail_safe = dict(inputs, base_plan=torch.full((1, 15, 4), .10), target=.6)
    base = VectorTransformer()

    def update(tail):
        torch.manual_seed(9)
        network = conditional.ConditionalVectorTransformer.from_base(base)
        groups = repair.parameter_groups(network)
        parameters = [value for group in groups.values() for value in group]
        optimizer = torch.optim.AdamW(parameters, lr=repair.SHARED_LR)
        metrics = repair.repair_update(network, groups, optimizer, factual, natural, tail_safe, tail, torch.tensor([False]),
                                       None, repair.Settings())
        trainable = {name: value.shape for name, value in network.named_parameters() if value.requires_grad}
        assert sum(value.numel() for value in parameters) == sum(shape.numel() for shape in trainable.values())
        return groups["shared"], trainable, metrics

    keep, keep_names, keep_metrics = update(None)
    repaired, repair_names, repair_metrics = update((dict(inputs, target=1.4), torch.ones(1), torch.tensor([1])))
    assert keep_names == repair_names
    torch.testing.assert_close(keep, repaired, rtol=0., atol=0.)
    assert repair_metrics["tail_loss"] > 0.
    assert len(projections) == 6
    for key in ("train_base_anchor", "keep_base_anchor", "tail_safe_base_anchor", "tail_safe_loss"):
        assert keep_metrics[key] == repair_metrics[key] > 0.


def test_retention_batches_match_maneuvers_and_cover_low_speed_in_both_banks():
    table = pd.DataFrame(dict(task=np.repeat(repair.train.TASKS, 3), site_id=1,
                              max_preview_curvature_per_m=0.))
    ego = np.zeros((9, 11))
    ego[:, 0] = [0., 1.5, 8.] * 3
    for rows in (table, table[["task"]]):
        draws = repair.retention_schedule(rows, ego, 24, 42, 6)
        np.testing.assert_array_equal((ego[draws, 0] < 1.5).sum(axis=1), 8)
        for k, task in enumerate(repair.train.TASKS):
            group = draws[:, k * 8:(k + 1) * 8]
            assert rows.task.to_numpy()[group].tolist() == [[task] * 8] * 6
            assert (ego[group, 0] < 1.5).sum() == 16
        draws = repair.retention_schedule(rows, ego, 16, 42, 6)
        assert (draws >= 0).all() and (draws < len(rows)).all()
        assert (ego[draws, 0] < 1.5).sum() == 32
        for task in repair.train.TASKS:
            np.testing.assert_array_equal((rows.task.to_numpy()[draws] == task).sum(axis=1).min(), 5)
            assert (rows.task.to_numpy()[draws] == task).sum() == 32


def test_tail_batches_balance_contact_sectors_and_exclude_stopped_road_anchors():
    rows = pd.DataFrame(dict(instance_id=["rear", "front", "side", "mild", "corner", "stopped"],
                             collision=[True] * 3 + [False] * 3, frame=0, onset=0,
                             preferred_acceleration_mps2=[np.nan] * 3 + [-.5, -1.4, -.5]))
    physical = np.zeros((len(rows), 5, 4))
    physical[:, -1, 3] = [0., 0., 0., .5, 1., .499]
    sectors = pd.Series(dict(rear="rear", front="front", side="side", mild="none", corner="none", stopped="none"))
    draws, ledger = repair.tail_schedule(rows, dict(physical=physical), sectors, 42, 5)
    np.testing.assert_array_equal(draws, np.tile(np.repeat([3, 4, 0, 1, 2], (11, 5, 2, 9, 5)), (5, 1)))
    assert ledger["excluded_stopped_road_anchors"] == 1
    assert repair.MILD_ACCELERATION == -.5


def test_retention_schedule_doubles_weight_for_front_occupied_train_anchors():
    table = pd.DataFrame(dict(task=np.repeat(repair.train.TASKS, 4), site_id=1, max_preview_curvature_per_m=0.))
    ego = np.zeros((12, 11), dtype=np.float32)
    ego[:, 0] = [0., 0., 4., 4.] * 3
    neighbors = np.zeros((12, 2, 3, 11), dtype=np.float32)
    neighbors[0::2, 0, -1, 0] = 7.
    neighbors[0::2, 0, -1, 8] = 1.
    draws = repair.retention_schedule(table, ego, 24, 42, 40, neighbors=neighbors)
    assert (draws % 2 == 0).mean() > .62


def test_conditional_calibration_settings_are_bounded():
    assert repair.Settings() == repair.Settings(expert_lr=3.e-4, neutral_weight=.65, anchor_weight=.16,
                                                tail_weight=1., quiet_weight=.05)
    repair.Settings(expert_lr=2.5e-4, neutral_weight=.75, anchor_weight=.20, quiet_weight=.10)
    repair.Settings(expert_lr=4.e-4, neutral_weight=.58, tail_weight=1.4, quiet_weight=.03)
    for fields in ({"expert_lr": 4.01e-4}, {"expert_lr": 2.49e-4}, {"neutral_weight": .57}, {"anchor_weight": .21},
                   {"tail_weight": 1.41}, {"quiet_weight": .029}, {"quiet_weight": .101}):
        with pytest.raises(ValueError, match="calibration bounds"):
            repair.Settings(**fields)


def test_independent_exclusions_reserve_the_entire_tail_safe_panel(monkeypatch):
    def row(number):
        return {"root_sha256": f"{number:064x}", "exogenous_sha256": f"{number + 1000:064x}"}

    sources = {
        independent.search.ROOT / "verification.json": dict(base_decision_sha256="hash", excluded_identity_overlap=0,
                                                              pool_gate_passed=True, ledgers={}),
        independent.isolation.REGISTRY: {"identities": [row(1)]},
        independent.PRIOR_PANEL: {"panels": {"tail": [row(2)]}},
    }
    dev = [row(7)]
    cohorts = {"keep": {"natural": [row(5)]}, "tail_keep": {"tail": [row(6), row(8)]},
               "development": {"tail": dev}}
    monkeypatch.setattr(independent, "sha256", lambda _: "hash")
    monkeypatch.setattr(independent.data, "read", sources.__getitem__)
    monkeypatch.setattr(independent, "historical_executions", lambda _: [row(3)])
    monkeypatch.setattr(independent.pd, "read_csv", lambda *_args, **_kwargs: pd.DataFrame([row(4)]))
    monkeypatch.setattr(panels, "panel_rows", lambda folder: cohorts[folder.name])
    monkeypatch.setattr(panels, "KEEP_SIZE", 2)
    files, identities = independent.exclusion_history([row(0)])
    assert panels.REPAIR / "tail_keep/panel.json" in files
    assert identities == independent.isolation.identity_sets([row(number) for number in range(9)])
    dev.append(row(8))
    with pytest.raises(ValueError, match="repeats a held root"):
        independent.exclusion_history([row(0)])


def test_sector_consistent_tail_preserves_every_case_and_alignment():
    table = pd.DataFrame(dict(instance_id=["f", "f", "f", "s", "s", "r", "r", "only", "road"],
                              collision=[True] * 8 + [False], frame=[0, 0, 5, 0, 0, 0, 0, 0, 0], onset=0,
                              family=["yield", "clear", "clear", "yield", "clear", "yield", "clear", "clear", "geometry"]))
    sectors = pd.Series(dict(f="front", s="side", r="rear", only="front"))
    kept, arrays, audit = repair.sector_consistent_tail(table, {"commands": np.arange(len(table))}, sectors)
    assert kept.instance_id.tolist() == ["f", "s", "r", "only", "road"]
    assert kept.family.tolist() == ["yield", "yield", "clear", "clear", "geometry"]
    np.testing.assert_array_equal(arrays["commands"], [0, 3, 6, 7, 8])
    assert audit["front"] == dict(cases=2, before={"yield": 1, "clear": 3},
                                  after={"yield": 1, "clear": 1}, removed_anchors=2)
    assert audit["rear"]["removed_anchors"] == audit["side"]["removed_anchors"] == 1


@pytest.mark.parametrize("before,after,shift,checks,progress,expected", [
    (7, 7, .05, True, (-.50, -.50), True),
    (7, 6, .05, True, (-.40, -.50), True),
    (7, 8, .05, True, (-.50, -.50), False),
    (8, 8, .05, True, (-.50, -.50), False),
    (7, 7, .05001, True, (-.50, -.50), False),
    (7, 7, .05, False, (-.50, -.50), False),
    (7, 7, .05, True, (-.50001, -.50), False),
    (7, 7, .05, True, (-.50, -.50001), False),
    (7, 7, .05, True, (-.50, None), False),
])
def test_val_gate_requires_no_net_collision_increase_and_paired_progress(before, after, shift, checks, progress, expected):
    collision = {"after": after, "difference_after_minus_before": (after - before) / 96}
    statistics = {repair.ARMS[0]: {"val": {"collision": collision}}}
    by_arm = {arm: {"difference_m": delta} for arm, delta in zip(repair.ARMS[:2], progress, strict=True)}
    assert development.val_gate({"original_checks": checks}, shift, statistics, by_arm) is expected


def test_causal_filter_uses_current_presence_and_keeps_all_geometry_targets():
    table = pd.DataFrame(dict(instance_id=["blind", "paired", "paired", "road"], frame=[0, 0, 5, 0],
                              collision=[True, True, True, False], family=["clear", "yield", "yield", "geometry"]))
    neighbors = np.zeros((4, 2, 3, 11))
    neighbors[:2, 0, -2, 8] = 1.
    neighbors[2, 1, -1, 8] = 1.
    commands = np.arange(40).reshape(4, 5, 2)
    rows, arrays, ledger = repair.causal_tail(table, dict(neighbors=neighbors, commands=commands))
    assert rows.instance_id.tolist() == ["paired", "road"]
    assert rows.onset.tolist() == [0, 0]
    np.testing.assert_array_equal(arrays["commands"], commands[2:])
    assert ledger["excluded_cases"] == 1
    assert ledger["excluded_anchors"] == 2


def test_causal_filter_with_sectors_drops_noncausal_rear_and_blocked_front():
    table = pd.DataFrame(dict(
        instance_id=["r_ok", "r_no_rear", "r_slow_rear", "r_blocked_front", "f_ok", "road"],
        frame=[0] * 6,
        collision=[True] * 5 + [False],
        family=["clear"] * 4 + ["yield", "geometry"],
    ))
    sectors = pd.Series(dict(r_ok="rear", r_no_rear="rear", r_slow_rear="rear", r_blocked_front="rear", f_ok="front"))
    ego = np.zeros((6, 11), dtype=np.float32)
    ego[:, 0] = 2.
    neighbors = np.zeros((6, 2, 3, 11), dtype=np.float32)
    # r_ok: closing rear actor + clear front
    neighbors[0, 0, -1, :9] = [-8., 0., 1., 0., 6., 0., 2., 4.5, 1.]
    # r_no_rear: only distant side actor
    neighbors[1, 0, -1, :9] = [5., 10., 1., 0., 5., 0., 2., 4.5, 1.]
    # r_slow_rear: rear actor slower than ego (vx <= ego_vx)
    neighbors[2, 0, -1, :9] = [-8., 0., 1., 0., 1., 0., 2., 4.5, 1.]
    # r_blocked_front: closing rear actor BUT blocking car 7m ahead
    neighbors[3, 0, -1, :9] = [-8., 0., 1., 0., 6., 0., 2., 4.5, 1.]
    neighbors[3, 1, -1, :9] = [7., 0., 1., 0., 0., 0., 2., 4.5, 1.]
    # f_ok: visible actor
    neighbors[4, 0, -1, :9] = [9., 0., 1., 0., 0., 0., 2., 4.5, 1.]
    rows, arrays, ledger = repair.causal_tail(table, dict(ego=ego, neighbors=neighbors), sectors)
    assert rows.instance_id.tolist() == ["r_ok", "f_ok", "road"]
    assert len(arrays["ego"]) == 3
    assert ledger["rear_causal_filter"] == dict(before_cases=4, before_anchors=4, after_cases=1, after_anchors=1)


def test_executed_loss_penalizes_longitudinal_and_lateral_error_on_each_physical_step(monkeypatch):
    assets = SimpleNamespace(control=None, speed_limit=16.)
    plan = torch.zeros(2, 15, 4)
    plan[:, :, 2] = 1.
    batch = dict(ego=torch.zeros(2, 11), commands=torch.zeros(2, 5, 2), physical=torch.zeros(2, 5, 4),
                 target=torch.zeros(2, 15, 3), valid=torch.ones(2, 15))
    monkeypatch.setattr(repair, "flow_commands", lambda plan, *args: plan[:, :5, :2])
    monkeypatch.setattr(repair, "advance", lambda pos, yaw, speed, a, steer, *args: (pos, yaw, speed))
    for key in ("commands", "physical"):
        for step in range(5):
            for column in range(2):
                batch[key][0, step, column] = 1.
                losses = repair.executed_loss(plan, batch, assets, per_anchor=True)
                assert losses[0] > losses[1] == 0.
                batch[key][0, step, column] = 0.


def test_tail_gates_require_composite_power_and_strict_collision_improvement():
    base, keep = repair.ARMS[:2]
    statistics = {arm: {"tail": {"violation": {"repaired": 15, "added": 5},
                                "collision": {"repaired": 3, "added": 2}}} for arm in (base, keep)}
    powers = {arm: {"violation": {"power": .80}, "collision": {"power": .01}} for arm in (base, keep)}
    attribution = {arm: {"common_safe_progress_difference_m": -.50} for arm in (base, keep)}
    assert development.tail_gates(statistics, powers, attribution) == dict(tail=True, power=True)
    powers[keep]["violation"]["power"] = .79
    statistics[base]["tail"]["collision"]["added"] = 3
    assert development.tail_gates(statistics, powers, attribution) == dict(tail=False, power=False)
    statistics[base]["tail"]["collision"]["added"] = 2
    statistics[keep]["tail"]["violation"].update(repaired=31, added=21)
    assert not development.tail_gates(statistics, powers, attribution)["tail"]


@pytest.mark.parametrize("delta", [-.50001, None])
def test_tail_gate_checks_progress_against_each_comparator(delta):
    statistics = {arm: {"tail": {"violation": {"repaired": 15, "added": 5},
                                "collision": {"repaired": 3, "added": 2}}} for arm in repair.ARMS[:2]}
    powers = {arm: {"violation": {"power": .80}} for arm in repair.ARMS[:2]}
    for failing in repair.ARMS[:2]:
        attribution = {arm: {"common_safe_progress_difference_m": delta if arm == failing else -.50}
                       for arm in repair.ARMS[:2]}
        assert development.tail_gates(statistics, powers, attribution) == dict(tail=False, power=True)


# Intersection training examples


@pytest.mark.parametrize("safe_family", ["yield", "clear"])
def test_single_direction_requires_completed_opposite_variants_and_counts_replay(monkeypatch, safe_family):
    state = np.zeros((14, 1, 6))
    mask = np.ones((14, 1), bool)
    commands = np.zeros((13, 1, 2))
    base = SimpleNamespace(trace=state, present=mask, commands=commands, first_violation=5)
    monkeypatch.setattr(witness, "rear_closing", lambda *_: [])
    monkeypatch.setattr(
        witness,
        "assess_world",
        lambda *_: dict(collision_sector="side", collision_mechanism="transverse_crossing"),
    )

    def execute(_, __, ___, prefix, response):
        safe = response.kind == safe_family
        return SimpleNamespace(
            trace=state,
            present=mask,
            commands=commands,
            first_violation=None if safe else 5,
            frame=13 if safe else 5,
            complete=safe,
            offroad=np.array([not safe]),
            collision_pairs=[],
        ), []

    monkeypatch.setattr(witness, "execute", execute)
    found, kind, attempts, spent = witness.find(None, None, base, 2400)
    assert list(found) == [safe_family] and kind == "single_direction_verified"
    assert len([a for a in attempts if a["family"] != safe_family]) == len(witness.RESPONSE_FAMILIES["yield"])
    assert spent == sum(x["steps"] + x["replay_steps"] for x in attempts) == 51
    assert witness.find(None, None, base, 5) == ({}, None, [], 0)


def test_executed_target_rotates_each_axle_before_interpolation_and_masks_short_end():
    states = np.zeros((5, 1, 6))
    states[1:, 0, 2] = [0.0, np.pi / 2, np.pi, 1.1]
    states[:, 0, 0] = [0.0, 0.0, 1.0, 2.0, 3.0]
    size = np.array([[4., 2.]])
    offset = rear_offset(size)
    world = SimpleNamespace(frame=4, trace=states, size=size, commands=np.zeros((4, 1, 2)))
    observed = dict(offset=offset, heading=0., position=states[0, 0, :2])
    (label,) = execution_labels(world, [(0, observed, None)])
    # 0.10 s falls halfway between the 0.08 and 0.12 s axle positions.
    np.testing.assert_allclose(label["target"][0, :2], [1.5 + 1.5 * offset, -.5 * offset], atol=1e-6)
    assert label["valid"].sum() == 1 and label["valid"][0]
