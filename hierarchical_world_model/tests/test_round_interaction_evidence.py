from types import SimpleNamespace

import numpy as np

from hierarchical_world_model.rounD.interaction_evaluation import known_context, presence_collision
from process_dataset.rounD.road import Route


def test_unobserved_late_actor_is_not_classified_as_no_neighbor():
    path = Route(np.array([[0., 0.], [100., 0.]]), [7], [100.])
    graph = SimpleNamespace(circulating=(), classify=lambda _lane: 1)
    scene = SimpleNamespace(graph=graph, paths=[path, path], size=np.array([[4., 2.], [4., 2.]]),
                            activity=np.array([[0, 149], [20, 149]]))
    trace = np.array([[[20., 0., 0., 5., 0., 0.], [30., 0., 0., 4., 0., 0.]]])
    missing = known_context(SimpleNamespace(omitted_context=0, topology=1), scene, trace,
                            np.array([[True, False]]), 0)
    assert missing["context"] == "omitted_or_not_entered"
    assert not missing["observed_front"]
    visible = known_context(SimpleNamespace(omitted_context=0, topology=1), scene, trace,
                            np.array([[True, True]]), 0)
    assert visible["context"] == "front_only"
    assert visible["observed_front"]


def test_log_contact_is_restricted_to_co_observed_actors():
    trace = np.zeros((2, 2, 6))
    sizes = np.array([[4., 2.], [4., 2.]])
    visible = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(presence_collision(trace, visible, sizes), [[False, False], [False, True]])
