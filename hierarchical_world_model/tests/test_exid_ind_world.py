"""Curved exiD/inD world model tests."""


import numpy as np
import pytest
import shapely
from shapely.geometry import box

from hierarchical_world_model.exid_ind.curved_evaluation import (
    disjoint_reference_corridors,
    replay_ego_corridor,
)
from hierarchical_world_model.exid_ind.curved_support import advance, corridor_control
from hierarchical_world_model.exid_ind.curved_world import (
    DT,
    FORECAST,
    IND_CORRIDOR_CLEARANCE,
    NPC,
    Assets,
    Control,
    CurvedWorld,
    newly_constrained,
)
from hierarchical_world_model.exid_ind.replay.map_audit import exit_check
from normalizing_flow.exid_ind.curved_conditions import Scene
from process_dataset.shared.geometry import corners
from process_dataset.exid_ind.lanelet_graph import Route, load_graph, recording_map


def test_changed_following_stimulus_has_full_empirical_support():
    expected = np.zeros((16, len(FORECAST), 3))
    expected[..., 0] = 18.
    actual = expected.copy()
    actual[:, -1, 0] = 4.
    following = np.zeros_like(actual)
    size = np.array([4.5, 2.])
    detected, nominal_gap = newly_constrained(actual, expected, following, size, size, 22.)
    assert detected.all()
    assert (nominal_gap > 0.).all()
    no_change, _ = newly_constrained(expected, expected, following, size, size, 22.)
    assert not no_change.any()


def test_assets_require_16_complete_forecast_error_draws():
    npc = NPC(27., 1.5, 2., 1.1, 1., 2.)
    error = np.zeros((15, 2, len(FORECAST), 3))
    with pytest.raises(ValueError):
        Assets("exiD", (npc, npc), error, 50., 1., 1., 60.)


def test_spatial_control_excludes_crossing_routes_even_when_arrival_times_differ():
    ego = np.array([[-10., 0.], [0., 0.], [10., 0.]])
    crossing = np.array([[0., -20.], [0., -10.], [0., 3.]])
    separate = np.array([[0., -20.], [0., -20.], [0., -20.]])
    size = np.array([4.5, 2.])
    assert not disjoint_reference_corridors(ego, crossing, size, size)
    assert disjoint_reference_corridors(ego, separate, size, size)


def test_spatial_control_checks_swept_box_radius_when_heading_can_change():
    ego = np.array([[0., 0.], [5., 0.], [10., 0.]])
    nearby = ego + [0., 4.]
    size = np.array([6., 2.])
    assert disjoint_reference_corridors(ego, nearby, size, size)
    assert not disjoint_reference_corridors(ego, nearby, size, size, any_heading=True)


def test_switched_npc_previews_a_stop_before_an_open_road_edge():
    class Strip:
        def on_road(self, poses, size):
            return shapely.covers(box(0., -1.7, 10., 1.7), shapely.polygons(corners(poses, size)))

    route = Route(np.array([[0., 0.], [10., 0.]]), (1,), (10.,))
    state = np.array([7., 0., 0., 5., 0., 0.])
    size = np.array([2., 1.7])
    result = corridor_control(Strip(), route, state, size, np.zeros(2), Control())
    assert result[0] < 0.
    assert abs(result[1]) < .15


def test_ind_corridor_checks_every_euler_pose_and_pads_the_search_envelope():
    class Gap:
        def __init__(self):
            self.queries = []

        def on_road(self, poses, dimensions):
            self.queries.append((poses.copy(), dimensions.copy()))
            return (abs(poses[..., 0] - .08) > 1e-10) | (abs(poses[..., 1]) > .01)

    graph = Gap()
    route = Route(np.array([[0., 0.], [10., 0.]]), (1,), (10.,))
    requested = np.zeros(2)
    state = np.array([0., 0., 0., 1., 0., 0.])
    size = np.array([2., 1.7])
    legacy = corridor_control(graph, route, state, size, requested, Control())
    assert legacy is requested
    np.testing.assert_array_equal(graph.queries[0][1], size)
    np.testing.assert_allclose(graph.queries[0][0][:, 0], [DT, .12, .24, .36, .48, .56])

    result = corridor_control(graph, route, state, size, requested, Control(), clearance=IND_CORRIDOR_CLEARANCE)
    assert not np.array_equal(result, requested)
    np.testing.assert_allclose(graph.queries[1][0][:, 0], DT * np.arange(1, 15))
    assert graph.queries[2][0].shape[1] == 14
    for _, envelope in graph.queries[1:3]:
        np.testing.assert_array_equal(envelope, size + IND_CORRIDOR_CLEARANCE)


def test_ind_corridor_held_control_matches_euler_steering_and_stopping():
    from hierarchical_world_model.exid_ind.curved_support import discrete_forecast

    state = np.array([10., 20., .5, 1.3, 0., 0.])
    length = 4.5
    command = np.array([-4., .47])
    x, heading, speed = state[None, :2], state[None, 2], state[None, 3]
    poses = []
    for _ in range(14):
        x, heading, speed = advance(x, heading, speed, *command, length)
        poses.append(np.r_[x[0], heading[0]])
    np.testing.assert_allclose(discrete_forecast(state, length, command), poses, rtol=0., atol=2e-14)
    assert speed[0] == 0.


def test_legal_exit_retires_ego_after_rear_clearance_in_highway_env():
    graph = load_graph(recording_map("inD", 1, 11, revised_geometry=True))
    terminal = 1723
    path = graph.route((terminal,))
    size = np.array([[4.5, 1.8]])
    progress = path.s[-1] - 4. + np.arange(150) * .04 * 6.
    poses = path.from_frenet(progress)
    reference = np.column_stack((poses, np.full(150, 6.), progress, np.zeros(150)))[None]
    scene = Scene(graph, 0, (f"{terminal}:",), np.array([0]), np.array([[0, 149]]), np.array([0]), size,
                  np.array([[0., 0., 0., 6.]]), np.zeros((1, 6)))
    world = CurvedWorld(scene, reference, mode="reference", speed_limit=20.)
    while not world.complete:
        assert world.step((0., 0.), external=True)
    assert 0 < world.exit_frames[0] == world.frame < 149
    assert not world.offroad[0]
    legal, measured_exit = replay_ego_corridor(graph, path, poses, size[0])
    assert legal.all()
    assert abs(measured_exit - world.frame) <= 1
    world.step()
    assert not world.present[world.frame, 0]
    gate = graph.exits[terminal]
    off_axis = path.from_frenet(path.s[-1] + 4., 2.)
    assert not gate.state(off_axis, size[0])[0]
    confluence = load_graph(recording_map("exiD", 0, 5, revised_geometry=True))
    assert all(confluence.lanes[key].role != "onramp" for key in confluence.exits)


@pytest.mark.parametrize(("site", "recording", "lane"), [(3, 30, 1120), (4, 4, 1026)])
def test_distant_road_boundaries_do_not_close_valid_short_map_exits(site, recording, lane):
    graph = load_graph(recording_map("inD", site, recording, revised_geometry=True))
    gate = graph.exits[lane]
    assert not gate.outside_obstacles.is_empty
    clearance = exit_check(graph, lane, gate)
    assert clearance["passed"]
    assert clearance["clearance_frame"] > 0
    assert min(clearance["left_offroad_frame"], clearance["right_offroad_frame"]) > 0
