"""Scenario-condition Flow, training, curved-domain, and rounD staged tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from normalizing_flow.exid_ind.curved_conditions import (
    C0_DIM,
    K_DIM,
    Scene,
    legal,
    project_initial,
)
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler, StagedFlow
from normalizing_flow.exid_ind.relational_coordinates import decode_start, encode_start
from normalizing_flow.exid_ind.scene_structure import SceneStructure
from normalizing_flow.highD import train
from normalizing_flow.highD.constraints import (
    constraint_from_model_coordinates,
    constraint_to_model_coordinates,
)
from normalizing_flow.highD.features import (
    SLOT_NAMES,
    build_feature_schema,
    feature_index,
)
from normalizing_flow.highD.metrics import physical_validity_flags
from normalizing_flow.highD.scenario import (
    DirectScenarioFlow,
    project_constraint,
    project_physical_c0,
)
from normalizing_flow.highD.train import _fold_coordinates, _mask_log_prob
from normalizing_flow.nflows.neural_networks import ResidualNet
from normalizing_flow.rounD import parameter_matched_flow as matched_flow
from normalizing_flow.rounD.conditions import DIM
from normalizing_flow.rounD.conditions import Scene as RoundScene
from normalizing_flow.rounD.conditions import legal as round_legal
from normalizing_flow.rounD.staged_flow import (
    C0_DIM as ROUND_C0_DIM,
)
from normalizing_flow.rounD.staged_flow import (
    K_DIM as ROUND_K_DIM,
)
from normalizing_flow.rounD.staged_flow import (
    SLOTS as ROUND_SLOTS,
)
from normalizing_flow.rounD.staged_flow import (
    ScenarioSampler as RoundScenarioSampler,
)
from normalizing_flow.rounD.staged_flow import (
    StagedFlow as RoundStagedFlow,
)
from normalizing_flow.rounD.staged_flow import (
    project_initial as round_project_initial,
)
from normalizing_flow.rounD.staged_flow import (
    tensor_inputs,
)
from normalizing_flow.shared.model import build_coupling_flow
from process_dataset.exid_ind.curved_slots import SLOTS
from process_dataset.exid_ind.lanelet_graph import load_graph, recording_map
from process_dataset.rounD.road import Route
from process_dataset.shared.geometry import corners

# Scenario conditions and sampling

class _GaussianFlow(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def log_prob(self, values, context=None):
        del context
        return -0.5 * values.square().sum(dim=1) + self.bias


def _model() -> DirectScenarioFlow:
    dimensions = np.zeros((2, 7, 2), np.float32)
    dimensions[..., 0] = 4.8
    dimensions[..., 1] = 1.8
    return DirectScenarioFlow(
        c0_flow=_GaussianFlow(),
        constraint_flow=_GaussianFlow(),
        mask_log_prob=torch.tensor([0.0] + [float("-inf")] * 63, dtype=torch.float32),
        dimension_bank=torch.from_numpy(dimensions),
        dimension_pattern=torch.zeros(2, dtype=torch.long),
        schema={"feature_names": list(build_feature_schema().feature_names)},
    )


def test_compact_contract_dimensions() -> None:
    assert len(build_feature_schema().feature_names) == 26


def test_bundled_networks_do_not_shadow_an_external_nflows(monkeypatch):
    external = object()
    monkeypatch.setitem(sys.modules, "nflows", external)
    original_path = sys.path.copy()
    flow = build_coupling_flow(4, 2, Path(__file__).resolve().parents[2], widths=(8,))
    assert any(isinstance(layer, ResidualNet) for layer in flow.modules())
    assert sys.modules["nflows"] is external and sys.path == original_path


def test_joint_log_prob_is_sum_of_factors() -> None:
    model = _model()
    terms = model.log_prob_tensors(
        c0_normalized=torch.zeros(2, 26),
        slot_mask=torch.zeros(2, 6, dtype=torch.bool),
        constraint_normalized=torch.zeros(2, 6, 6),
    )
    torch.testing.assert_close(
        terms["joint_log_prob"],
        terms["mask_log_prob"] + terms["c0_log_prob"] + terms["k_log_prob"],
    )


def test_future_constraint_does_not_change_initial_factor() -> None:
    model = _model()
    arguments = {
        "c0_normalized": torch.randn(3, 26),
        "slot_mask": torch.zeros(3, 6, dtype=torch.bool),
    }
    first = model.log_prob_tensors(
        **arguments, constraint_normalized=torch.zeros(3, 6, 6)
    )
    second = model.log_prob_tensors(
        **arguments, constraint_normalized=torch.ones(3, 6, 6)
    )
    torch.testing.assert_close(first["c0_log_prob"], second["c0_log_prob"])
    assert not torch.equal(first["k_log_prob"], second["k_log_prob"])


def test_speed_change_coordinates_round_trip() -> None:
    c0 = np.zeros((2, 26), np.float32)
    c0[:, feature_index(None, "ego_vx_mps")] = [20.0, 30.0]
    for name in SLOT_NAMES:
        c0[:, feature_index(name, "rel_vx_mps")] = 1.0
    values = np.zeros((2, 6, 6), np.float32)
    values[..., (0, 2, 4)] = (42.0, 86.0, 130.0)
    values[..., (1, 3, 5)] = (0.1, 0.2, 0.3)
    model = constraint_to_model_coordinates(values, c0)
    restored = constraint_from_model_coordinates(model, c0)
    np.testing.assert_allclose(restored, values, atol=1.0e-5)


def test_position_projection_produces_legal_interval_speeds() -> None:
    c0 = np.zeros((1, 26), np.float32)
    c0[:, feature_index(None, "ego_vx_mps")] = 20.0
    values = np.zeros((1, 6, 6), np.float32)
    values[..., (0, 2, 4)] = (100.0, 20.0, -5.0)
    slots = np.ones((1, 6), bool)
    projected = project_constraint(values, slots, c0)
    positions = np.concatenate(
        (np.zeros((1, 6, 1)), projected[..., (0, 2, 4)]), axis=-1
    )
    speed = np.diff(positions, axis=-1) / np.diff((0.0, 2.0, 4.0, 5.96))
    assert ((speed >= 0.0) & (speed <= 70.0)).all()


def test_empirical_dimensions_follow_sampled_mask() -> None:
    model = _model()
    slots, dimensions = model._structure_from_uniform(np.asarray([0.25, 0.75]))
    assert not slots.any()
    np.testing.assert_allclose(dimensions[..., 0], 4.8)
    np.testing.assert_allclose(dimensions[..., 1], 1.8)


def test_dimension_metrics_ignore_empty_slots() -> None:
    from types import SimpleNamespace

    from normalizing_flow.highD.evaluation import _dimension_metrics

    slots = np.ones((4, 6), bool)
    slots[0] = False
    dimensions = np.broadcast_to([4.8, 1.8], (4, 7, 2)).copy()
    generated = dimensions.copy()
    dimensions[0, 1:] = 0.0
    generated[0, 1:] = 100.0
    metrics = _dimension_metrics(
        {"vehicle_dimensions": dimensions, "slot_mask": slots},
        np.arange(4),
        SimpleNamespace(vehicle_dimensions=generated, slot_mask=slots),
    )
    assert len(metrics["per_feature"]) == 14
    assert metrics["mean_ks"] == metrics["mean_wasserstein"] == 0.0


def test_empirical_dimensions_use_the_matching_mask_bank() -> None:
    dimensions = np.zeros((2, 7, 2), np.float32)
    dimensions[0] = (4.0, 1.7)
    dimensions[1] = (5.0, 2.0)
    model = DirectScenarioFlow(
        c0_flow=_GaussianFlow(),
        constraint_flow=_GaussianFlow(),
        mask_log_prob=torch.tensor(
            [float("-inf"), np.log(0.5), float("-inf"), np.log(0.5)]
            + [float("-inf")] * 60,
            dtype=torch.float32,
        ),
        dimension_bank=torch.from_numpy(dimensions),
        dimension_pattern=torch.tensor([1, 3]),
        schema={"feature_names": list(build_feature_schema().feature_names)},
    )
    slots, sampled = model._structure_from_uniform(np.asarray([0.0, 0.75]))
    assert slots.tolist() == [
        [True, False, False, False, False, False],
        [True, True, False, False, False, False],
    ]
    np.testing.assert_allclose(sampled[:, 0, 0], [4.0, 5.0])


def test_initial_overlap_checks_npc_pairs() -> None:
    c0 = np.zeros((1, 26), np.float32)
    c0[:, feature_index(None, "ego_vx_mps")] = 25.0
    slots = np.zeros((1, 6), bool)
    for name, x in (("left_front", 2.0), ("left_rear", -2.0)):
        slots[:, SLOT_NAMES.index(name)] = True
        c0[:, feature_index(name, "rel_x_m")] = x
        c0[:, feature_index(name, "rel_y_left_m")] = 3.6
    dimensions = np.tile([4.8, 1.8], (1, 7, 1)).astype(np.float32)
    invalid, reasons, _ = physical_validity_flags(c0, slots, dimensions)
    assert invalid.item()
    assert reasons["npc_pair_box_overlap"] == 1


def test_oriented_long_trucks_are_detected_and_projected_without_changing_motion():
    c0 = np.zeros((1, 26), np.float32)
    c0[:, :2] = (23.345184, -0.114539)
    mask = np.zeros((1, 6), bool)
    dims = np.tile([4.8, 1.8], (1, 7, 1)).astype(np.float32)
    for name, position, velocity, size in (
        ("right_front", (2.860913, -3.939039), (21.527462, 0.225147), (16.98, 2.5)),
        ("right_rear", (-11.654087, -3.808035), (18.685223, -0.089593), (12.03, 2.83)),
    ):
        slot = SLOT_NAMES.index(name)
        mask[:, slot] = True
        offset = feature_index(name, "rel_x_m")
        c0[:, offset : offset + 2] = position
        c0[:, offset + 2 : offset + 4] = np.asarray(velocity) - c0[:, :2]
        dims[:, slot + 1] = size
    invalid, reasons, _ = physical_validity_flags(c0, mask, dims)
    assert invalid.item() and reasons["npc_pair_box_overlap"] == 1
    projected = project_physical_c0(c0, mask, dims)
    assert not physical_validity_flags(projected, mask, dims)[0].any()
    changed = np.abs(projected - c0) > 1e-6
    assert changed.sum() == 1
    assert changed[0, feature_index("right_rear", "rel_x_m")]
    assert np.abs(projected - c0).max() < 0.1
    np.testing.assert_array_equal(project_physical_c0(projected, mask, dims), projected)


def test_projection_clears_multiple_pairs_and_preserves_slot_directions():
    c0 = np.zeros((1, 26), np.float32)
    c0[:, 0] = 20
    mask = np.ones((1, 6), bool)
    dims = np.tile([12.0, 2.5], (1, 7, 1)).astype(np.float32)
    for name in SLOT_NAMES:
        c0[:, feature_index(name, "rel_x_m")] = 0.1 if "front" in name else -0.1
        c0[:, feature_index(name, "rel_y_left_m")] = (
            3.0 if name.startswith("left") else -3.0 if name.startswith("right") else 0
        )
        c0[:, feature_index(name, "rel_vy_left_mps")] = 1.0
    projected = project_physical_c0(c0, mask, dims)
    assert not physical_validity_flags(projected, mask, dims)[0].any()
    for name in SLOT_NAMES:
        assert (projected[0, feature_index(name, "rel_x_m")] > 0) == ("front" in name)


def test_road_projection_uses_rotated_footprints_and_rechecks_collisions():
    from hierarchical_world_model.src.scene_geometry import (
        SceneGeometry,
        initial_state_geometry,
    )
    from normalizing_flow.highD.features import initial_states_from_c0

    c0 = np.zeros((1, 26), np.float32)
    c0[:, 0] = 20
    mask = np.zeros((1, 6), bool)
    mask[:, 4:] = True
    for name, x in (("right_front", 3), ("right_rear", -3)):
        c0[:, feature_index(name, "rel_x_m")] = x
        c0[:, feature_index(name, "rel_y_left_m")] = -5.5
        c0[:, feature_index(name, "rel_vy_left_mps")] = 0.2
    dims = np.tile([16.0, 2.5], (1, 7, 1)).astype(np.float32)
    fixed = project_physical_c0(c0, mask, dims, road_lateral_bounds=(-6, 6))
    geometry = SceneGeometry.straight_template(
        lane_centers_y=np.array([-4, 0, 4]), lane_widths=4
    )
    valid = np.column_stack((np.ones(1, bool), mask))
    assert not initial_state_geometry(
        initial_states_from_c0(fixed, mask), valid, dims, geometry
    ).any()
    np.testing.assert_array_equal(
        project_physical_c0(fixed, mask, dims, road_lateral_bounds=(-6, 6)), fixed
    )
    with pytest.raises(ValueError, match="cannot fit"):
        project_physical_c0(c0, mask, dims, road_lateral_bounds=(-0.5, 0.5))


# Flow training

def test_mask_density_uses_tail_support_and_selected_counts() -> None:
    arrays = {
        "mask_pattern": np.asarray([1, 1, 2, 3, 3, 4]),
        "is_evt_tail": np.asarray([True, True, True, True, True, False]),
    }
    value = _mask_log_prob(arrays, np.asarray([0, 2, 3]))
    probability = value.exp().numpy()
    assert np.isclose(probability[[1, 2, 3]].sum(), 1.0)
    assert torch.isneginf(value[4])


def test_mask_density_changes_when_selected_tail_counts_change() -> None:
    arrays = {
        "mask_pattern": np.asarray([1, 1, 2, 2]),
        "is_evt_tail": np.ones(4, bool),
    }
    balanced = _mask_log_prob(arrays, np.asarray([0, 2]))
    skewed = _mask_log_prob(arrays, np.asarray([0, 1, 2]))
    assert skewed[1] > balanced[1]
    assert skewed[2] < balanced[2]


def test_cross_validation_normalization_uses_only_fit_rows() -> None:
    names = build_feature_schema().feature_names
    features = np.zeros((3, len(names)), np.float32)
    features[:, 0] = (1.0, 3.0, 100.0)
    valid = np.zeros_like(features, bool)
    valid[:, :2] = True
    arrays = {
        "features": features,
        "feature_valid": valid,
        "trajectory_constraint": np.zeros((3, 6, 6), np.float32),
        "trajectory_constraint_valid": np.zeros((3, 6, 6), bool),
    }
    schema = {
        "feature_names": list(names),
        "normalization": {},
        "long_horizon_constraint": {},
    }
    transformed, fold_schema = _fold_coordinates(arrays, schema, np.asarray([0, 1]))
    assert fold_schema["normalization"]["mean"][0] == 2.0
    assert transformed["features_normalized"][2, 0] == 98.0


def test_natural_population_keeps_tail_and_non_tail_train_val_events():
    names = build_feature_schema().feature_names
    features = np.ones((4, len(names)), np.float32)
    arrays = {
        "features": features,
        "feature_valid": np.ones_like(features, bool),
        "trajectory_constraint": np.zeros((4, 6, 6), np.float32),
        "trajectory_constraint_valid": np.ones((4, 6, 6), bool),
        "split_index": np.array([0, 0, 1, 2]),
        "segment_id": np.array(["train_tail", "train_body", "val_tail", "test_tail"]),
        "is_evt_tail": np.array([True, False, True, True]),
    }
    schema = {
        "feature_names": list(names),
        "normalization": {},
        "long_horizon_constraint": {},
    }
    _, fitted, rows = train.natural_fit_population(arrays, schema)
    assert rows.tolist() == [0, 1, 2]
    assert fitted["fit_event_ids"] == ["train_tail", "train_body", "val_tail"]


def test_natural_training_honors_configured_epochs(tmp_path, monkeypatch):
    features = np.random.default_rng(7).uniform(0.1, 1.0, (4, 26)).astype(np.float32)
    arrays = {
        "features": features,
        "feature_valid": np.ones_like(features, bool),
        "trajectory_constraint": np.zeros((4, 6, 6), np.float32),
        "trajectory_constraint_valid": np.ones((4, 6, 6), bool),
        "slot_mask": np.ones((4, 6), bool),
        "mask_pattern": np.full(4, 63),
        "vehicle_dimensions": np.full((4, 7, 2), (4.8, 1.8), np.float32),
        "split_index": np.array([0, 0, 1, 2]),
        "segment_id": np.array(["train_a", "train_b", "val", "test"]),
        "recording_id": np.array([1, 1, 2, 3]),
    }
    schema = {
        "feature_names": list(build_feature_schema().feature_names),
        "normalization": {},
        "long_horizon_constraint": {},
    }
    monkeypatch.setattr(train, "load_scenario_dataset", lambda path: (arrays, schema))
    flow_config = {
        "num_layers": 1,
        "hidden_features": 4,
        "num_bins": 2,
        "tail_bound": 4.0,
        "num_blocks": 1,
        "dropout_probability": 0.0,
    }
    config = {
        "seed": 7,
        "device": "cpu",
        "paths": {"dataset_dir": ".", "output_dir": "results/normalizing_flow/highD/natural"},
        "model": {"c0_flow": flow_config, "constraint_flow": flow_config},
        "training": {
            "epochs": 2,
            "batch_size": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "grad_clip": 5.0,
        },
    }
    tail_checkpoint = tmp_path / "results/normalizing_flow/highD/checkpoints/scenario_flow.pt"
    tail_checkpoint.parent.mkdir(parents=True)
    tail_checkpoint.write_bytes(b"frozen tail model")
    flow_dir = tmp_path / "normalizing_flow"
    flow_dir.mkdir()
    (flow_dir / "nflows").symlink_to(
        Path(__file__).resolve().parents[1] / "nflows",
        target_is_directory=True,
    )
    train.train_natural_flow(config, config_dir=tmp_path, repo_root=tmp_path)
    assert tail_checkpoint.read_bytes() == b"frozen tail model"
    output = tmp_path / "results/normalizing_flow/highD/natural"
    assert pd.read_csv(output / "reports/training_history.csv").epoch.tolist() == [1, 2]
    checkpoint = torch.load(output / "checkpoints/scenario_flow.pt", weights_only=False)
    assert checkpoint["metrics"]["epochs"] == 2
    assert checkpoint["metrics"]["num_fit_events"] == 3
    assert checkpoint["schema"]["fit_event_ids"] == ["train_a", "train_b", "val"]


@pytest.mark.parametrize("linked_checkpoint", [False, True])
def test_natural_training_cannot_overwrite_tail(tmp_path, linked_checkpoint):
    tail = tmp_path / "results/normalizing_flow/highD"
    checkpoint = tail / "checkpoints/scenario_flow.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"frozen tail model")
    output = tail
    if linked_checkpoint:
        output = tail / "natural"
        output.mkdir()
        (output / "checkpoints").symlink_to(checkpoint.parent)
    config = {"paths": {"output_dir": str(output)}}
    with pytest.raises(ValueError, match="separate from tail assets"):
        train.train_natural_flow(config, config_dir=tmp_path, repo_root=tmp_path)
    assert checkpoint.read_bytes() == b"frozen tail model"


# exiD and inD scene conditions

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


# rounD staged and joint flows


def test_equal_flow_budget():
    joint = matched_flow.ConditionalStage(
        matched_flow.SLOTS,
        matched_flow.DIM,
        matched_flow.M_DIM,
        matched_flow.ROOT,
        widths=matched_flow.WIDTHS,
    )
    assert sum(p.numel() for p in joint.parameters()) == sum(
        p.numel() for p in RoundStagedFlow().parameters()
    )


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
    scene = RoundScene(((0,), (1,)), np.array([0, 1]), physical, graph, np.array([[0, 149], [0, 149]]))
    model = RoundStagedFlow()
    model.initial.mean.copy_(torch.tensor([.22, 0., .03, 5.]))
    model.initial.scale.fill_(.035)
    model.knots.mean.copy_(torch.tensor([8., 8., 8., 0., 0., 0.]))
    model.knots.scale.fill_(.8)
    for tensor in model.parameters():
        tensor.data.zero_()
    dimensions = np.pad(scene.size[None], ((0, 0), (0, ROUND_SLOTS - 2), (0, 0)))
    path = tmp_path / "example.pt"
    torch.save(dict(state=model.state_dict(), contexts=scene.context()[None], topology=np.array([1]),
                    routes=[scene.routes], anchors=[scene.anchors], activity=[scene.activity],
                    bank_context=scene.context()[None], bank_sizes=dimensions), path)
    return RoundScenarioSampler("tail", graph, "cpu", checkpoint=path), scene


def test_fixed_legal_c0_can_sample_distinct_knots(sampler, monkeypatch):
    flow, raw = sampler
    raw.physical[0, 1] = -4.
    assert not round_legal(raw)
    scene, supported = round_project_initial(raw)
    assert supported
    with pytest.raises(ValueError, match="legal projected"):
        flow.sample_knots([raw], np.zeros((1, ROUND_SLOTS * ROUND_K_DIM), np.float32))
    original = flow.model.knots.decode
    captured = []

    def capture(noise, active, context):
        captured.append(context.clone())
        return original(noise, active, context)

    monkeypatch.setattr(flow.model.knots, "decode", capture)
    noise = np.random.default_rng(31).standard_normal((2, ROUND_SLOTS * ROUND_K_DIM), dtype=np.float32)
    first, second = flow.sample_knots([scene, scene], noise)
    context = np.stack([scene.context(), scene.context()])
    c0 = np.pad(np.stack([scene.physical[:, :ROUND_C0_DIM]] * 2), ((0, 0), (0, ROUND_SLOTS - 2), (0, 0)))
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
        assert round_legal(fixed_a) and round_legal(fixed_b)
        assert fixed_a.routes == fixed_b.routes
        np.testing.assert_array_equal(fixed_a.activity, fixed_b.activity)
        np.testing.assert_array_equal(raw_a.physical, raw_b.physical)
        np.testing.assert_array_equal(fixed_a.physical, fixed_b.physical)
