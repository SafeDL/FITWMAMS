"""Coordinate, participant and pre-contact metric invariants."""

import numpy as np

from ads.search.trajectory_diversity import cover_order, distance, representation


def test_translation_and_npc_permutation_do_not_create_diversity():
    states = np.zeros((21, 4, 6))
    states[:, :, 0] = np.arange(21)[:, None] + [0, 10, -20, 30]
    states[:, :, 1] = [0, 3.6, 0, -3.6]
    valid = np.ones(4, bool)
    shifted = states[:, [0, 3, 1, 2]].copy()
    shifted[..., :2] += [100, -40]
    assert distance(representation(states, valid), representation(shifted, valid)) < 1e-12
    changed = shifted.copy()
    changed[:, 1, 0] += 5
    assert distance(representation(states, valid), representation(changed, valid)) > 1


def test_lengths_and_actor_counts_remain_visible():
    states = np.zeros((21, 2, 6))
    states[:, 0, 0] = np.linspace(0, 10, 21)
    states[:, 1, 0] = states[:, 0, 0] + 10
    a = representation(states, [True, True])
    long = np.repeat(states, 2, axis=0)
    b = representation(long, [True, True])
    assert distance(a, b) >= 2 * abs(a['duration_s'] - b['duration_s'])
    assert np.isinf(distance(a, representation(states, [True, False])))


def test_cover_is_radius_cover_and_separated_representatives():
    x = np.array([0, .1, 1, 3, 8])
    matrix = abs(x[:, None] - x[None, :])
    order, radii = cover_order(matrix, list('abcde'))
    for radius in (.25, 1., 4.):
        chosen = [i for i, r in zip(order, radii) if r > radius]
        assert (matrix[chosen].min(0) <= radius).all()
        if len(chosen) > 1:
            pairwise = matrix[np.ix_(chosen, chosen)]
            assert (pairwise[np.triu_indices(len(chosen), 1)] > radius).all()
