"""Check highD scene, neighbor and lane-pair denominators without fitted assets."""

import numpy as np

from normalizing_flow.highD.tail_consistency import (
    Conditions,
    bin_masses,
    initial_intrusion,
    spatial_density,
)


def test_empty_slots_and_out_of_range_neighbors_stay_in_scene_denominators():
    mask = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1]], bool)
    relative = np.zeros((3, 6, 4))
    relative[1, 0, 0] = 150
    relative[2, :, 0] = [12, -20, 151, 0, 25, -160]
    group = Conditions(mask, relative, np.zeros((3, 6, 6)), np.zeros(3))
    np.testing.assert_array_equal(group.second_distance, [np.inf, np.inf, 20])
    cells, outside = bin_masses(group, "positions")
    np.testing.assert_allclose(outside, [1 / 6, 1 / 6])
    np.testing.assert_allclose(cells.sum(), 4 / 6)
    np.testing.assert_allclose(spatial_density(group).sum() * 0.05 * 0.5, 100 * 4 / 6)


def test_pair_contraction_uses_the_initial_lane_and_rear_minus_front_travel():
    mask = np.array([[1, 1, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0]], bool)
    relative = np.zeros((2, 6, 4))
    relative[0, :, 2] = [-1, 3, 0, -5, 2, -1]
    knots = np.zeros((2, 6, 6))
    knots[0, :, 4] = [100, 112, 0, 97, 120, 110]
    knots[0, 1, 5] = 3.5
    group = Conditions(mask, relative, knots, np.zeros(2))
    np.testing.assert_array_equal(group.leader[0], [1, 0])
    np.testing.assert_array_equal(group.pairs, [[4, -3], [12, -10]])
    np.testing.assert_array_equal(group.paired_lanes.sum(axis=1), [2, 0])


def test_initial_intrusion_ignores_absent_slots_in_the_smooth_maximum():
    mask = np.zeros((3, 6), bool)
    mask[1:, 0] = True
    mask[2, 1] = True
    c0 = np.zeros((3, 26), np.float32)
    c0[:, 0] = 30
    c0[:, 2] = 15
    c0[:, 6] = -135
    sizes = np.broadcast_to([4.5, 1.8], (3, 7, 2))
    empty, close, close_and_distant = initial_intrusion(c0, mask, sizes)
    assert empty == 0 < close_and_distant < close
