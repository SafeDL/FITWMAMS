import numpy as np
import pytest
import torch

from normalizing_flow.rounD.conditions import DIM, Scene, legal
from normalizing_flow.rounD.staged_flow import C0_DIM, K_DIM, SLOTS, ScenarioSampler, StagedFlow, project_initial, tensor_inputs
from process_dataset.rounD.road import Route
from process_dataset.src.geometry import corners


class TwoRoutes:
    def __init__(self):
        self.paths = {i: Route(np.array([[0., y], [50., y], [100., y]]), [i], [100.])
                      for i, y in enumerate((0., 5.5))}

    def route(self, identifiers):
        return self.paths[identifiers[0]]

    def classify(self, lane):
        return 1

    def on_road(self, pose, size):
        polygon = corners(pose, size)
        return ((np.abs(polygon[..., 1] - 3.) <= 5.) & (polygon[..., 0] >= 0.) & (polygon[..., 0] <= 100.)).all(axis=-1)


@pytest.fixture
def sampler(tmp_path):
    graph = TwoRoutes()
    physical = np.zeros((2, DIM), np.float32)
    physical[:, :6] = [.22, 0., .03, 5., 4.2, 1.8]
    scene = Scene(((0,), (1,)), np.array([0, 1]), physical, graph, np.array([[0, 149], [0, 149]]))
    model = StagedFlow()
    model.initial.mean.copy_(torch.tensor([.22, 0., .03, 5.]))
    model.initial.scale.fill_(.035)
    model.knots.mean.copy_(torch.tensor([8., 8., 8., 0., 0., 0.]))
    model.knots.scale.fill_(.8)
    for tensor in model.parameters():
        tensor.data.zero_()
    dimensions = np.pad(scene.size[None], ((0, 0), (0, SLOTS - 2), (0, 0)))
    path = tmp_path / "example.pt"
    torch.save(dict(state=model.state_dict(), contexts=scene.context()[None], topology=np.array([1]),
                    routes=[scene.routes], anchors=[scene.anchors], activity=[scene.activity],
                    bank_context=scene.context()[None], bank_sizes=dimensions), path)
    return ScenarioSampler("tail", graph, "cpu", checkpoint=path), scene


def test_fixed_legal_c0_can_sample_distinct_knots(sampler, monkeypatch):
    flow, raw = sampler
    raw.physical[0, 1] = -4.
    assert not legal(raw)
    scene, supported = project_initial(raw)
    assert supported
    with pytest.raises(ValueError, match="legal projected"):
        flow.sample_knots([raw], np.zeros((1, SLOTS * K_DIM), np.float32))
    original = flow.model.knots.decode
    captured = []

    def capture(noise, active, context):
        captured.append(context.clone())
        return original(noise, active, context)

    monkeypatch.setattr(flow.model.knots, "decode", capture)
    noise = np.random.default_rng(31).standard_normal((2, SLOTS * K_DIM), dtype=np.float32)
    first, second = flow.sample_knots([scene, scene], noise)
    context = np.stack([scene.context(), scene.context()])
    c0 = np.pad(np.stack([scene.physical[:, :C0_DIM]] * 2), ((0, 0), (0, SLOTS - 2), (0, 0)))
    active, condition, values = tensor_inputs(context, c0, "cpu")
    torch.testing.assert_close(captured[0], flow.model.knot_context(condition, values, active), rtol=0, atol=0)
    for candidate in (first, second):
        np.testing.assert_array_equal(candidate.physical[:, :6], scene.physical[:, :6])
        np.testing.assert_array_equal(candidate.activity, scene.activity)
        np.testing.assert_array_equal(candidate.anchors, scene.anchors)
        assert candidate.routes == scene.routes
    assert not np.array_equal(first.physical[:, 6:], second.physical[:, 6:])


def test_full_staged_decode_is_reproducible(sampler):
    flow, _ = sampler
    first, second = [flow.draw(8, np.random.default_rng(20260926), topology=1) for _ in range(2)]
    for (raw_a, fixed_a), (raw_b, fixed_b) in zip(first, second, strict=True):
        assert legal(fixed_a) and legal(fixed_b)
        assert fixed_a.routes == fixed_b.routes
        np.testing.assert_array_equal(fixed_a.activity, fixed_b.activity)
        np.testing.assert_array_equal(raw_a.physical, raw_b.physical)
        np.testing.assert_array_equal(fixed_a.physical, fixed_b.physical)
