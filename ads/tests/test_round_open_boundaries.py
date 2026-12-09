import numpy as np

from normalizing_flow.rounD.conditions import Scene
from process_dataset.rounD.config import N
from ads.flow_planner.rounD.planner import build_observation, protective_acceleration
from hierarchical_world_model.rounD.reference_feasibility import preview_actor
from process_dataset.rounD.road import Route
from hierarchical_world_model.rounD.world import Control, DT, FORECAST, NPC, World, WorldAssets, controls_forecast


def test_late_actor_enters_road_and_causal_history_at_its_boundary():
    path = Route(np.array([[0., 0.], [100., 0.]]), [1], [100.])

    class StraightRoad:
        circulating = frozenset()
        lanes = {}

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
from process_dataset.scripts import calibrate_multi_topology_evt as evt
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
