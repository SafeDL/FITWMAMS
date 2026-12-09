import numpy as np
import torch

from normalizing_flow.src.curved_conditions import C0_DIM, K_DIM, Scene, legal, project_initial
from normalizing_flow.src.curved_flow import ScenarioSampler, StagedFlow
from normalizing_flow.src.relational_coordinates import decode_start, encode_start
from normalizing_flow.src.scene_structure import SceneStructure
from process_dataset.src.curved_slots import SLOTS
from process_dataset.src.lanelet_graph import load_graph, recording_map


def test_structure_draw_matches_seed_and_never_reactivates_slots():
    model = SceneStructure(12, 3)
    uniforms = torch.rand((64, SLOTS, 4), generator=torch.Generator().manual_seed(20260926))
    first, second = model.decode(uniforms), model.decode(uniforms)
    np.testing.assert_array_equal(first, second)
    mask = first[..., 0] > 0
    assert mask[:, 0].all() and np.all(mask[:, 1:] <= mask[:, :-1])
    assert np.all(first[..., 3][mask] - first[..., 2][mask] >= 9)


def test_k_is_resampled_with_the_same_projected_c0_and_dimensions():
    graph = load_graph(recording_map("exiD", 0, 0))
    lane = max(graph.lanes.values(), key=lambda item: item.path.s[-1])
    lane_key = f"{lane.identifier}:"
    base = Scene(graph, 0, (lane_key,), np.asarray([0]), np.asarray([[0, 149]]), np.asarray([0]),
                 np.asarray([[4.6, 1.8]], np.float32), np.asarray([[.48, .1, .02, 24.]], np.float32),
                 np.zeros((1, K_DIM), np.float32))
    fixed = project_initial(base, speed_limit=53.)
    assert fixed is not None and legal(fixed)
    sampler = ScenarioSampler.__new__(ScenarioSampler)
    sampler.count, sampler.device = 1, "cpu"
    sampler.flows = StagedFlow(1).eval()
    rng = np.random.default_rng(20)
    noise = rng.normal(size=(1, SLOTS * K_DIM)).astype(np.float32)
    one, = sampler.sample_knots([fixed], noise)
    repeat, = sampler.sample_knots([fixed], noise)
    other, = sampler.sample_knots([fixed], -noise)
    np.testing.assert_array_equal(one.k, repeat.k)
    assert not np.array_equal(one.k, other.k)
    for example in (one, other):
        assert example.c0.shape[-1] == C0_DIM
        np.testing.assert_array_equal(example.c0, fixed.c0)
        np.testing.assert_array_equal(example.size, fixed.size)
        np.testing.assert_array_equal(example.knots()[:, 0], fixed.knots()[:, 0])


def test_relative_c0_preserves_direction_and_actors_entering_later():
    graph = load_graph(recording_map("exiD", 0, 0))
    lane = max(graph.lanes.values(), key=lambda item: item.path.s[-1])
    initial = np.asarray([[.48, .1, .02, 24.], [.50, -.15, -.01, 19.]], np.float32)
    baseline = Scene(graph, 0, (f"{lane.identifier}:",) * 2, np.asarray([0, 0]),
                     np.asarray([[0, 149], [30, 130]]), np.asarray([0, 2]),
                     np.asarray([[4.6, 1.8], [9.5, 2.5]], np.float32), initial,
                     np.zeros((2, K_DIM), np.float32))
    encoded = encode_start(baseline, initial)
    np.testing.assert_array_equal(encoded[0], initial[0])
    assert encoded[1, 3] == -5.
    assert encoded[1, 0] < 0.
    np.testing.assert_allclose(decode_start(baseline, encoded), initial, atol=1e-6)
