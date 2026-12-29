"""Check common geometry conventions without loading fitted models."""

import numpy as np

from normalizing_flow.shared.curved_consistency import Traffic, pair_motion
from normalizing_flow.shared.plot_curved_consistency import spatial


def test_radial_speed_is_symmetric_and_positive_on_approach():
    first = np.array([[0, 0, 0, 4, 0], [0, 0, 0, 3, 0]])
    second = np.array([[3, 4, 0, 0, -2], [0, 4, 0, 0, 1]])
    for a, b in ((first, second), (second, first)):
        closing, distance = pair_motion(a, b)
        np.testing.assert_allclose(distance, [5, 4])
        np.testing.assert_allclose(closing, [4, -1])


def test_visible_neighbors_and_zero_neighbor_scene_are_counted_separately():
    states = np.zeros((2, 4, 5))
    states[0, 0, 2] = np.pi / 2
    states[0, 1, 0] = -5
    states[0, 2, 1] = 110
    states[0, 3, 0] = 1
    active = np.array([[1, 1, 1, 0], [1, 0, 0, 0]], bool)
    traffic = Traffic(states, np.broadcast_to([4.0, 2.0], (2, 4, 2)), active)
    np.testing.assert_allclose(traffic.positions, [[5, 0], [0, 110]], atol=1e-10)
    np.testing.assert_allclose(traffic.second_distance, [110, np.inf])
    assert len(traffic.pairs[0]) == len(traffic.nearest[0]) == 1
    assert len(traffic.intrusion) == 2 and traffic.intrusion[1] == 0
    density, outside = spatial(traffic, (60, 80))
    assert outside == 1
    np.testing.assert_allclose(0.25 * 0.5 * density.sum(), 50)
