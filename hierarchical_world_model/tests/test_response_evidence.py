"""Numerical scoring and frozen-evaluation contracts."""

import numpy as np

from hierarchical_world_model.src.evaluation.response.data import episode_first
from hierarchical_world_model.src.evaluation.response.execution import controls, draw_arrays
from hierarchical_world_model.src.evaluation.response.metrics import crps, road_geometry_scores, score


def test_crps_matches_all_ordered_pairs():
    samples = np.array([[-1., 2.], [0., 4.], [3., 5.]])
    truth = np.array([.5, 3.])
    direct = abs(samples-truth).mean(0) - .5*abs(samples[:, None]-samples[None]).mean((0, 1))
    np.testing.assert_allclose(crps(samples, truth), direct)
    np.testing.assert_allclose(crps(samples[:1], truth), abs(samples[0]-truth))


def test_ensemble_mean_mse_is_not_mean_sample_mse():
    values = score(np.array([[-1., 1.], [1., -1.]]), np.zeros(2))
    assert values["mse"] == 0
    assert values["crps"] == .5


def test_projected_control_rotated_state():
    heading, speed, acceleration, rate = .2, 25., -2., .01
    vx, vy = speed*np.cos(heading), speed*np.sin(heading)
    ax = acceleration*np.cos(heading)-speed*rate*np.sin(heading)
    ay = acceleration*np.sin(heading)+speed*rate*np.cos(heading)
    np.testing.assert_allclose(controls(np.array([0, 0, vx, vy, ax, ay])), [acceleration, rate], atol=1e-7)


def test_empty_and_distinct_source_episodes():
    assert len(episode_first(np.zeros(100, bool))) == 0
    mask = np.zeros(200, bool)
    mask[10:30] = True; mask[150:160] = True
    np.testing.assert_array_equal(episode_first(mask), [10, 150])


def test_random_realizations_identity_and_protocol_reuse():
    left, right = draw_arrays("physical_a", 2, 5), draw_arrays("physical_a", 2, 5)
    other = draw_arrays("physical_b", 2, 5)
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
        assert not np.array_equal(left[key], other[key])
    assert left["policy"].shape == (32, 5, 2, 2)


def test_internal_unequal_lane_boundary_is_not_road_departure():
    maps = np.zeros((3, 2, 6), np.float32)
    maps[..., 0] = [-1000, 1000]
    maps[..., 1] = np.array([15.06, 18.795, 22.485])[:, None]
    maps[..., 4] = np.array([3.82, 3.65, 3.73])[:, None]
    source = {"map_polylines": maps, "map_polyline_valid": np.ones((3,2), bool),
              "dimensions": np.array([[1,1],[4.8,1.9]])}
    departure, clearance = road_geometry_scores(source, np.array([[0,16.961,26.62,-.589,0,0]]))
    assert not departure.any() and clearance.min() > 0


def test_rotated_body_can_cross_road_edge_with_center_inside():
    maps = np.zeros((1, 2, 6), np.float32)
    maps[..., 0] = [-1000, 1000]
    maps[..., 4] = 4
    source = {"map_polylines": maps, "map_polyline_valid": np.ones((1,2), bool),
              "dimensions": np.array([[1,1],[4.8,1.9]])}
    departure, clearance = road_geometry_scores(source, np.array([[0,1.5,20,2,0,0]]))
    assert departure.all() and clearance.max() < 0
