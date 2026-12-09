import numpy as np

from hierarchical_world_model.rounD.qualification import certified_early_collision, early_focal_support, qualify, swept_pair_gap
from hierarchical_world_model.rounD.world import DT, Control, tangent
from highway_env.utils import are_polygons_intersecting
from normalizing_flow.rounD.conditions import DIM, Scene
from process_dataset.rounD.config import N
from process_dataset.rounD.road import Route
from process_dataset.src.geometry import corners


class RoadFixture:
    def __init__(self):
        self.paths = {i: Route(np.array([[0., y], [50., y], [100., y]]), [i], [100.])
                      for i, y in enumerate((0., 4.))}

    def route(self, ids):
        return self.paths[ids[0]]

    def on_road(self, pose, size):
        points = corners(pose, size)
        return ((points[..., 0] >= 0.) & (points[..., 0] <= 100.) &
                (points[..., 1] >= -3.) & (points[..., 1] <= 8.)).all(axis=-1)


def test_prediction_matches_backend_even_for_stationary_rotated_vehicles():
    rng = np.random.default_rng(20260926)
    a = np.column_stack((np.zeros((25, 2)), rng.uniform(-.5, .5, 25)))
    b = np.column_stack((rng.uniform(-4., 4., (25, 2)), rng.uniform(-2., 2., 25)))
    sa = np.zeros(len(a))
    sb = rng.uniform(2., 12., len(b))
    size_a = np.broadcast_to([4.1, 1.8], (len(a), 2))
    size_b = np.broadcast_to([4.7, 1.9], (len(b), 2))
    polygons_a, polygons_b = corners(a, size_a), corners(b, size_b)
    expected = [are_polygons_intersecting(np.r_[p, p[:1]], np.r_[q, q[:1]],
                                          DT * v * tangent(ya), DT * w * tangent(yb))[1]
                for p, q, v, w, ya, yb in zip(polygons_a, polygons_b, sa, sb, a[:, 2], b[:, 2], strict=True)]
    np.testing.assert_array_equal(swept_pair_gap(a, size_a, sa, b, size_b, sb) <= 0., expected)


def test_qualification_does_not_consult_future_focal_reference():
    graph = RoadFixture()
    values = np.zeros((2, DIM), np.float32)
    values[:, :6] = [[.15, 0., 0., 5., 4., 2.], [.20, 0., 0., 5., 4., 2.]]
    scene = Scene(((0,), (1,)), np.array([0, 1]), values, graph, np.array([[0, N - 1]] * 2))
    t = np.arange(N) * DT
    ref = np.zeros((2, N, 6))
    ref[:, :, 0] = np.array([15., 20.])[:, None] + 5. * t
    ref[1, :, 1] = 4.
    ref[:, :, 3] = 5.
    ref[:, :, 4] = ref[:, :, 0]
    control = Control()
    before = qualify(scene, ref, control, diagnostics=True)
    ref[0, 25:] = ref[1, 25:]
    after = qualify(scene, ref, control, diagnostics=True)
    assert before == after
    assert after["qualified"] and after["physical_steps"] == N - 1


def test_first_step_certificate_requires_overlap_for_all_controls():
    graph = RoadFixture()
    values = np.zeros((2, DIM), np.float32)
    values[:, :6] = [[.15, 0., 0., 2., 4., 2.], [.20, 0., 0., 0., 4., 2.]]
    scene = Scene(((0,), (1,)), np.array([0, 1]), values, graph, np.array([[0, N - 1]] * 2))
    trace = np.zeros((6, 2, 6))
    present = np.ones((6, 2), bool)
    trace[0, 1, :3] = [20., 0., 0.]
    trace[1:, 1, :3] = [16., 0., 0.]
    assert certified_early_collision(scene, trace, present, Control(), 5) == 1
    assert not early_focal_support(scene, trace, present, Control(), 5)["first_window_feasible"]
    trace[1:, 1, 1] = 5.
    assert certified_early_collision(scene, trace, present, Control(), 5) is None
