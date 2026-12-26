"""Stochastic driver policy, lane execution, IDM, MOBIL, and history tests."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from hierarchical_world_model.src.core.dynamics import (
    HIGHD_INTEGRATION_SPEED_MAX_MPS,
    DynamicsConfig,
    KinematicTrafficDynamics,
)
from hierarchical_world_model.src.influence_graph import (
    build_dynamic_interaction_relations,
)
from hierarchical_world_model.src.npc_experiments.residual import (
    autoregression_parameters,
)
from hierarchical_world_model.src.npc_experiments.road import neighbors
from hierarchical_world_model.src.stochastic_drivers import lane_fit as fitting
from hierarchical_world_model.src.stochastic_drivers import raw_data, response_data
from hierarchical_world_model.src.stochastic_drivers.driver_policy import (
    corrected_acceleration,
    exclusive_lane_probabilities,
    lane_frame_probabilities,
    physical_leader_observation,
    response_history_features,
    sample_lane_choice,
)
from hierarchical_world_model.src.stochastic_drivers.idm_population import (
    fit_parameters,
    idm_acceleration,
    sample_theta,
    torch_idm,
)
from hierarchical_world_model.src.stochastic_drivers.lane_choice import (
    lane_choice_features,
)
from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
    MODEL_PATH,
    LearnedLaneTrajectory,
    frenet_feedback,
    limit_realized_lateral_acceleration,
    path_at,
    path_coefficients,
)
from hierarchical_world_model.src.stochastic_drivers.mobil_response import (
    evaluate_mobil_candidates,
)
from hierarchical_world_model.src.stochastic_drivers.raw_data import (
    canonical_lateral,
    extract_complete_events,
    lane_labels,
    nearest_neighbors,
    recording_splits,
)
from process_dataset.highD.loader import HighDRecording

# Driver control and observation limits

def correction():
    return {
        "longitudinal": {
            "feature_mean": [0] * 13,
            "feature_std": [1] * 13,
            "mean_coef": [0] * 14,
            "variance_coef": [0] * 14,
            "autoregression": autoregression_parameters([1.8, -0.85]),
            "mean_strength": 1,
            "noise_strength": 1,
        },
        "response_blend": 0.5,
        "trajectory": {"log_duration_scale": 0, "shape_shift": [0, 0]},
    }


def test_exclusive_ties_and_one_second_hazard_are_consistent():
    probability = exclusive_lane_probabilities(
        torch.zeros(2, 2),
        torch.tensor([[True, True], [False, True]]),
        {"bias": 0, "slope": 0},
    )
    torch.testing.assert_close(
        probability, torch.tensor([[0.25, 0.5, 0.25], [0.5, 0, 0.5]])
    )
    frame = lane_frame_probabilities(probability)
    torch.testing.assert_close(frame.sum(-1), torch.ones(2))
    torch.testing.assert_close(
        frame[:, 0] ** 25, probability[:, 0], atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(frame[0, 1] / frame[0, 2], torch.tensor(2.0))
    assert sample_lane_choice(probability, torch.tensor([0.98, 0.999])).tolist() == [
        -1,
        1,
    ]


def test_driver_residual_restores_and_cannot_relax_immediate_braking():
    speed = torch.tensor([20.0])
    theta = torch.tensor([[32.0, 2, 1.2, 1, 2]])
    parameters = correction()
    parameters["longitudinal"]["mean_coef"][0] = 5
    first, state = corrected_acceleration(
        torch.tensor([100.0]),
        speed,
        speed,
        theta,
        correction=parameters,
        innovation=torch.tensor([0.2]),
    )
    _, state2 = corrected_acceleration(
        torch.tensor([100.0]),
        speed,
        speed,
        theta,
        correction=parameters,
        residual_state=state.clone(),
        innovation=torch.tensor([-0.4]),
    )
    _, replay = corrected_acceleration(
        torch.tensor([100.0]),
        speed,
        speed,
        theta,
        correction=parameters,
        residual_state=state.clone(),
        innovation=torch.tensor([-0.4]),
    )
    torch.testing.assert_close(state2, replay)
    torch.testing.assert_close(state[..., 0], torch.tensor([0.2]))
    brake, _ = corrected_acceleration(
        torch.tensor([-0.5]),
        speed,
        speed,
        theta,
        correction=parameters,
        innovation=torch.tensor([10.0]),
    )
    assert brake.item() == -8
    assert torch.isfinite(first).all()


def test_actual_oriented_body_detects_vehicle_before_lane_center_switch():
    states = torch.tensor(
        [[0, 0, 20, 0, 0, 0], [12, 2.1, 10, -0.3, 0, 0], [50, 0, 20, 0, 0, 0]],
        dtype=torch.float32,
    )
    dimensions = torch.tensor([[4.8, 1.8], [12, 2.6], [4.8, 1.8]])
    gap, _, _, leader = physical_leader_observation(
        states, torch.ones(3, dtype=torch.bool), dimensions
    )
    assert leader[0].item() == 1
    angle = np.arctan2(-0.3, 10.0)
    expected = 12 - 2.4 - 0.5 * (12 * abs(np.cos(angle)) + 2.6 * abs(np.sin(angle)))
    assert abs(gap[0].item() - expected) < 1e-5


def test_residual_cannot_cancel_braking_while_approaching_a_leader():
    theta = torch.tensor([[32.0, 2.0, 1.2, 1.0, 2.0]])
    gap, speed, front = torch.tensor([40.0]), torch.tensor([25.0]), torch.tensor([20.0])
    baseline, _ = corrected_acceleration(gap, speed, front, theta)
    fit = correction()
    fit["longitudinal"]["mean_coef"][0] = 10.0
    fit["longitudinal"]["noise_strength"] = 0.0
    learned, _ = corrected_acceleration(
        gap, speed, front, theta, correction=fit, innovation=torch.zeros(1)
    )
    assert baseline.item() < 0
    torch.testing.assert_close(learned, baseline)


def test_conditional_lane_correction_preserves_unsafe_side():
    model = {
        "lane": {
            "feature_mean": [0] * 8,
            "feature_std": [1] * 8,
            "coef": [5] + [0] * 8,
            "strength": 1,
        }
    }
    probability = exclusive_lane_probabilities(
        torch.zeros(1, 2),
        torch.tensor([[False, True]]),
        {"bias": -4, "slope": 0},
        features=torch.zeros(1, 2, 8),
        correction=model,
    )
    assert probability[0, 1].item() == 0
    assert probability[0, 2].item() > 0.5
    assert np.isclose(probability.sum().item(), 1)


def test_zero_probability_correction_is_exactly_the_original_physical_prior():
    incentive = torch.tensor([[0.0, 1.0], [-2.0, 3.0]])
    safe = torch.tensor([[False, True], [True, False]])
    parameters = {"bias": -3.0, "slope": 0.2}
    baseline = exclusive_lane_probabilities(incentive, safe, parameters)
    learned = {
        "lane": {
            "feature_mean": [0] * 8,
            "feature_std": [1] * 8,
            "coef": [2] + [0.1] * 8,
            "strength": 0.0,
        }
    }
    actual = exclusive_lane_probabilities(
        incentive,
        safe,
        parameters,
        features=torch.ones(2, 2, 8),
        correction=learned,
    )
    assert torch.equal(actual, baseline)


def test_persistent_lane_style_changes_intent_without_changing_feasibility():
    incentive = torch.zeros(3, 2)
    safe = torch.tensor([[True, True], [False, True], [False, False]])
    probability = exclusive_lane_probabilities(
        incentive,
        safe,
        {"bias": -4, "slope": 0.1},
        style_offset=torch.tensor([-2.0, 2.0, 10.0]),
    )
    torch.testing.assert_close(probability.sum(-1), torch.ones(3))
    assert probability[1, 1] == 0
    assert probability[2, 0] == 1
    assert probability[1, 2] > probability[0, 2]


def test_online_driver_residual_snapshot_replays_explicit_innovations():
    from hierarchical_world_model.src.takeover import TakeoverController
    from hierarchical_world_model.tests.traffic_context import (
        THETA,
    )
    from hierarchical_world_model.tests.traffic_context import (
        context as traffic_context,
    )

    geometry = torch.zeros(1, 3, 2, 5)
    geometry[0, :, :, 1] = torch.tensor([-4.0, 0.0, 4.0])[:, None]
    geometry[0, :, 1, 0] = 200
    geometry[..., 4] = 4
    original = traffic_context()
    current = original.current.clone()
    current[:, 0, 0] = 10
    current[:, 0, 2] = 10
    context = replace(
        original,
        current=current,
        history=current[:, None],
        policy_standard_normal=torch.full((1, 6, 2), 0.2),
        map_polylines=geometry,
        map_polyline_valid=torch.ones(1, 3, 2, dtype=torch.bool),
    )
    controller = TakeoverController(THETA, driver_correction=correction())
    controller(context)
    snapshot = controller.snapshot_runtime()
    assert "driver_residual_state" in snapshot
    next_context = replace(context, policy_standard_normal=torch.full((1, 6, 2), -0.4))
    first = controller(next_context)
    restored = TakeoverController(THETA, driver_correction=correction())
    restored.restore_runtime(snapshot)
    replay = restored(next_context)
    torch.testing.assert_close(first.actions, replay.actions)
    torch.testing.assert_close(
        controller._driver_residual_state, restored._driver_residual_state
    )


def test_lane_only_model_cannot_activate_longitudinal_residual_overrides():
    from hierarchical_world_model.src.takeover import TakeoverController
    from hierarchical_world_model.tests.traffic_context import (
        THETA,
    )
    from hierarchical_world_model.tests.traffic_context import (
        context as traffic_context,
    )

    context = traffic_context()
    history = context.current[:, None].repeat(1, 6, 1, 1)
    history[:, 0, 0, 2] += 0.2
    context = replace(
        context,
        history=history,
        history_valid=context.current_valid[:, None].repeat(1, 6, 1),
    )
    baseline = TakeoverController(THETA)(context)
    lane_only = {
        "response_blend": 1.0,
        "trajectory": {
            "log_duration_scale": -0.075,
            "shape_shift": [0.0, 0.0],
        },
    }
    controller = TakeoverController(THETA, driver_correction=lane_only)
    actual = controller(context)
    torch.testing.assert_close(actual.actions[..., 0], baseline.actions[..., 0])
    assert controller._driver_residual_state is None
    assert controller._driver_source_y is None


# Recorded lane changes

def test_lane_path_matches_current_motion_and_settles_at_target():
    state = torch.tensor([12.0, 0.5, 25.0, 0.2, 0.2, 0.1])
    distance = torch.tensor(100.0)
    coefficients = path_coefficients(
        state, torch.tensor(3.9), distance, torch.tensor([0.08, -0.04])
    )
    start = path_at(coefficients, state[0], distance, state[0])
    finish = path_at(coefficients, state[0], distance, state[0] + distance)
    torch.testing.assert_close(start[0], state[1])
    torch.testing.assert_close(start[1], state[3] / state[2])
    torch.testing.assert_close(
        start[2], (state[5] * state[2] - state[3] * state[4]) / state[2] ** 3
    )
    torch.testing.assert_close(finish[0], torch.tensor(3.9), atol=2e-5, rtol=0)
    assert abs(float(finish[1])) < 1e-6
    assert abs(float(finish[2])) < 1e-6


def test_explicit_lane_model_does_not_read_the_published_file(tmp_path):
    report = json.loads(MODEL_PATH.read_text())
    loaded = LearnedLaneTrajectory(model=report, path=tmp_path / "absent.json")
    expected = LearnedLaneTrajectory()
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


@pytest.mark.parametrize(
    "speed, acceleration", [(10.0, 4.0), (25.0, -8.0), (100.0, 4.0)]
)
def test_lane_yaw_bounds_actual_next_normal_acceleration(speed, acceleration):
    state = torch.tensor([0, 0, speed, 0, 0, 1.0])
    raw = frenet_feedback(
        state,
        torch.tensor(0.0),
        torch.tensor(0.0),
        torch.tensor(0.02),
        frequency=1.2,
        acceleration_limit=1.1,
        jerk_limit=2.0,
    )
    bounded = limit_realized_lateral_acceleration(
        state,
        raw,
        torch.tensor(acceleration),
        acceleration_limit=1.1,
        jerk_limit=2.0,
    )
    dynamics = KinematicTrafficDynamics(
        DynamicsConfig(speed_max_mps=HIGHD_INTEGRATION_SPEED_MAX_MPS)
    )
    actual = dynamics.step(
        state,
        torch.stack((torch.tensor(acceleration), bounded)),
        torch.tensor(True),
        0.04,
    )
    heading = torch.atan2(actual[3], actual[2])
    normal = -actual[4] * heading.sin() + actual[5] * heading.cos()
    assert abs(float(normal)) <= 1.1 + 1e-6
    assert abs(float(normal - 1.0)) / 0.04 <= 2.0 + 1e-4


def test_stopped_lane_response_does_not_rotate_in_place():
    state = torch.zeros(6)
    yaw = limit_realized_lateral_acceleration(
        state,
        torch.tensor(1.0),
        torch.tensor(-8.0),
        acceleration_limit=1.1,
        jerk_limit=2.0,
    )
    assert yaw == 0


def test_style_is_persistent_stochastic_and_conditioned_on_dimensions():
    model = LearnedLaneTrajectory()
    state = torch.tensor([[0, 0, 25, 0, 0, 0]] * 3, dtype=torch.float32)
    dimensions = torch.tensor([[4.8, 1.8], [4.8, 1.8], [16, 2.5]])
    noise = torch.tensor([[-2.0, 0], [2.0, 0], [-2.0, 0]])
    first = model.parameters_for(state, dimensions, torch.full((3,), 3.6), noise)
    torch.testing.assert_close(
        first, model.parameters_for(state, dimensions, torch.full((3,), 3.6), noise)
    )
    assert not torch.allclose(first[0], first[1])
    assert not torch.allclose(first[0], first[2])


def test_spatial_path_slows_its_progress_with_longitudinal_braking():
    model = LearnedLaneTrajectory()
    state = torch.tensor([0, 0, 25, 0, 0, 0], dtype=torch.float32)
    coefficients, origin, distance = model.plan(
        state, torch.tensor([4.8, 1.8]), torch.tensor(3.6)
    )
    early = path_at(coefficients, origin, distance, distance * 0.1)[0]
    later = path_at(coefficients, origin, distance, distance * 0.6)[0]
    assert 0 <= early < later < 3.6
    stopped = state.clone()
    stopped[2] = 0
    assert abs(float(model.track(stopped, coefficients, origin, distance))) < 1e-6


def test_lane_shape_is_mirrored_for_left_and_right_motion():
    model = LearnedLaneTrajectory()
    state = torch.tensor([[0, 0, 25, 0.16, 0, 0.1], [0, 0, 25, -0.16, 0, -0.1]])
    dimensions = torch.tensor([[4.8, 1.8]] * 2)
    coefficients, _, distance = model.plan(state, dimensions, torch.tensor([3.6, -3.6]))
    torch.testing.assert_close(distance[0], distance[1])
    torch.testing.assert_close(coefficients[0], -coefficients[1])


def test_fitted_asset_uses_shared_train_events_and_val_selection():
    from tools.artifact_paths import resolve_artifact_path

    report = json.loads(MODEL_PATH.read_text())
    assert report["train_events"] == len(report["fit"]["residuals"])
    assert (
        "natural_dataset/highD/prepared/driver_behavior/coverage.json"
        in str(resolve_artifact_path(report["source"]))
    )
    assert report["test_used_for_parameter_selection"] is False
    assert report["validation_selection"]["selected"]["execution"]["events"] > 0


def lane_training_example():
    count, speed = 151, 25.0
    distance = (count - 1) * speed * 0.04
    state = torch.tensor([0, 0, speed, 0, 0, 0], dtype=torch.float64)
    shape = torch.tensor([0.08, -0.06], dtype=torch.float64)
    coefficients = path_coefficients(
        state, torch.tensor(3.6), torch.tensor(distance), shape
    ).numpy()
    polynomial = np.polynomial.polynomial
    u = np.linspace(0, 1, count)
    values = np.column_stack(
        (
            polynomial.polyval(u, coefficients),
            np.full(count, speed),
            polynomial.polyval(u, polynomial.polyder(coefficients)) * speed / distance,
            polynomial.polyval(u, polynomial.polyder(coefficients, 2))
            * speed**2
            / distance**2,
        )
    )
    states = np.pad(values, ((25, 25), (0, 0)), mode="edge")
    events = pd.DataFrame(
        [
            {
                "trajectory_index": 0,
                "target_y_m": float(torch.tensor(3.6)),
                "source_y_m": 0,
                "length_m": 4.8,
                "width_m": 1.8,
                "duration_s": count * 0.04,
            }
        ]
    )
    return (
        events,
        {"states": states, "offsets": np.array([0, len(states)])},
        shape.numpy(),
    )


def test_joint_shape_fit_recovers_runtime_path_and_derivatives():
    events, observations, shape = lane_training_example()
    features, parameters, _, _ = fitting.training_parameters(events, observations)
    np.testing.assert_allclose(parameters[0, 1:], shape, atol=1e-7)
    np.testing.assert_allclose(parameters[0, 0], np.log(6.0), atol=1e-7)
    np.testing.assert_allclose(features[0, [0, 4, 5]], [25, 0, 0])


@pytest.mark.parametrize("column, delta", [(2, 0.1), (3, 0.02)])
def test_joint_shape_fit_uses_velocity_and_acceleration_not_only_position(
    column, delta
):
    events, observations, _ = lane_training_example()
    original = fitting.training_parameters(events, observations)[1]
    observations["states"][75:125, column] += delta
    changed = fitting.training_parameters(events, observations)[1]
    np.testing.assert_array_equal(original[:, 0], changed[:, 0])
    assert not np.allclose(original[:, 1:], changed[:, 1:], atol=1e-6, rtol=1e-6)


# Driver observations and recording splits

def test_frozen_recording_splits_cover_all_sixty_without_overlap():
    splits = recording_splits()
    assert [len(splits[name]) for name in ("train", "val", "test")] == [42, 9, 9]
    recordings = [recording for values in splits.values() for recording in values]
    assert sorted(recordings) == list(range(1, 61))


@pytest.mark.parametrize("inconsistent", [False, True])
def test_recording_splits_come_from_shared_data_without_npc_assets(
    tmp_path, monkeypatch, inconsistent
):
    monkeypatch.setattr(raw_data, "ROOT", tmp_path)
    config = tmp_path / "process_dataset/highD/config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("paths:\n  flow_schema: ../../shared/dataset_schema.json\n")
    shared = tmp_path / "shared"
    shared.mkdir()
    np.savez(
        shared / "dataset.npz",
        recording_id=[1, 1, 2, 3],
        split_index=[0, 2 if inconsistent else 0, 1, 2],
    )
    if inconsistent:
        with pytest.raises(ValueError, match="multiple splits"):
            recording_splits()
    else:
        assert recording_splits() == {"train": [1], "val": [2], "test": [3]}


@pytest.mark.parametrize(
    "loader",
    [raw_data.load_group, raw_data.load_lane_events, response_data.load_response],
)
def test_behavior_loaders_reject_a_different_recording_partition(
    tmp_path, monkeypatch, loader
):
    monkeypatch.setattr(
        raw_data, "recording_splits", lambda: {"train": [1], "val": [2], "test": [3]}
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"split_recordings": {"train": [3], "val": [2], "test": [1]}})
    )
    with pytest.raises(ValueError, match="canonical highD"):
        loader(tmp_path, splits=("train",))


def test_complete_response_cache_cannot_bypass_shared_partition(tmp_path, monkeypatch):
    monkeypatch.setattr(response_data, "RESPONSE_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        raw_data, "recording_splits", lambda: {"train": [1], "val": [2], "test": [3]}
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "complete": True,
                "split_recordings": {"train": [3], "val": [2], "test": [1]},
            }
        )
    )
    with pytest.raises(ValueError, match="canonical highD"):
        response_data.prepare_response_data()


def test_response_checkpoints_survive_failed_publication(tmp_path, monkeypatch):
    splits = {"train": [1], "val": [2], "test": [3]}
    monkeypatch.setattr(response_data, "RESPONSE_DATA_DIR", tmp_path)
    monkeypatch.setattr(raw_data, "recording_splits", lambda: splits)
    monkeypatch.setattr(response_data, "recording_splits", lambda: splits)
    folder = tmp_path / "recordings"
    folder.mkdir()
    expected = []
    for split, (recording,) in splits.items():
        report = {"recording": recording, "split": split, "response_states": 1}
        expected.append(report)
        np.savez(folder / f"{recording:02d}.npz", recording=[recording])
        (folder / f"{recording:02d}.json").write_text(json.dumps(report))

    def fail_write(payload, path):
        raise OSError("manifest write failed")

    with monkeypatch.context() as patch:
        patch.setattr(response_data, "save_json", fail_write)
        with pytest.raises(OSError, match="manifest write failed"):
            response_data.prepare_response_data()
    assert len(list(folder.glob("*.json"))) == 3
    assert response_data.prepare_response_data() == expected
    assert not list(folder.glob("*.json"))
    assert len(list(folder.glob("*.npz"))) == 3
    assert response_data.prepare_response_data() == expected
    (folder / "02.npz").unlink()
    with pytest.raises(FileNotFoundError, match="02.npz"):
        response_data.prepare_response_data()


@pytest.mark.parametrize(
    "split, recordings, expected_error",
    [
        ("test", [1], "recording and split"),
        ("train", [2], "samples do not match"),
        ("train", [1, 1], "samples do not match"),
    ],
)
def test_response_checkpoint_rejects_mismatch(
    tmp_path, monkeypatch, split, recordings, expected_error
):
    monkeypatch.setattr(response_data, "RESPONSE_DATA_DIR", tmp_path)
    monkeypatch.setattr(response_data, "recording_splits", lambda: {"train": [1]})
    folder = tmp_path / "recordings"
    folder.mkdir()
    np.savez(folder / "01.npz", recording=recordings)
    checkpoint = folder / "01.json"
    report = {"recording": 1, "split": split, "response_states": 1}
    checkpoint.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=expected_error):
        response_data.prepare_response_data()
    assert checkpoint.exists()
    assert not (tmp_path / "manifest.json").exists()


def test_physical_neighbors_cover_full_scene_and_separate_direction_and_frame():
    states = pd.DataFrame(
        {
            "x": [10, 30, 20, 5, 35, 25, 12],
            "lane": [0, 0, 0, 1, 1, 0, 0],
            "frame": [5, 5, 5, 5, 5, 5, 10],
            "direction": [1, 1, 1, 1, 1, 2, 1],
        }
    )
    front, rear, target_front, target_rear, available = nearest_neighbors(
        states, {1: np.array([2, 6]), 2: np.array([10, 14])}
    )
    assert front.tolist() == [2, -1, 1, 4, -1, -1, -1]
    assert rear[2] == 0
    assert target_front[2, 1] == 4
    assert target_rear[2, 1] == 3
    assert available[0].tolist() == [False, True]
    assert available[3].tolist() == [True, False]
    assert target_front[6, 1] == -1


def label_track(onset):
    frames = np.arange(350)
    velocity = np.where((frames >= onset) & (frames < onset + 90), 1.0, 0.0)
    y = 1.8 + np.cumsum(velocity) * 0.04
    return pd.DataFrame(
        {
            "y": y,
            "yVelocity": velocity,
            "laneId": np.where(y < 3.6, 2, 3),
            "_abnormal": False,
        },
        index=frames,
    )


def test_one_second_onset_uses_extra_frames_for_confirmation_only():
    labels, observed, _ = lane_labels(label_track(25), {2: 1.8, 3: 5.4})
    assert observed[0]
    assert labels[0] == 2
    labels, _, _ = lane_labels(label_track(26), {2: 1.8, 3: 5.4})
    assert labels[0] == 0
    track = label_track(10)
    track.loc[17, "_abnormal"] = True
    _, observed, _ = lane_labels(track, {2: 1.8, 3: 5.4})
    assert not observed[0]


def test_centering_episode_is_keep_even_when_later_real_change_has_same_direction():
    track = label_track(100)
    track.loc[10:19, "yVelocity"] = 1.0
    track["y"] = 1.8 + np.cumsum(track.yVelocity) * 0.04
    track["laneId"] = np.where(track.y < 3.6, 2, 3)
    labels, observed, audit = lane_labels(track, {2: 1.8, 3: 5.4})
    assert observed[0] and labels[0] == 0
    assert audit["onset_cues"][0] and audit["no_cross"][0]
    assert not audit["cross_confirmed"][0]


def test_confirmed_lane_start_matches_both_canonical_driving_directions():
    for sign, expected in ((1, 2), (-1, 1)):
        track = label_track(10)
        track[["y", "yVelocity"]] *= sign
        labels, observed, audit = lane_labels(track, {2: sign * 1.8, 3: sign * 5.4})
        assert observed[0] and labels[0] == expected
        assert audit["cross_confirmed"][0]


def test_unconfirmed_truncated_or_discontinuous_episode_is_censored():
    track = label_track(10)
    labels, observed, audit = lane_labels(track.iloc[:40], {2: 1.8, 3: 5.4})
    assert labels[0] == 0 and not observed[0] and audit["truncated_future"][0]
    for removed in ([40], np.arange(40, 261)):
        labels, observed, audit = lane_labels(track.drop(removed), {2: 1.8, 3: 5.4})
        assert labels[0] == 0 and not observed[0] and audit["observation_gap"][0]
    quiet = track.iloc[:35].copy()
    quiet["yVelocity"] = 0
    quiet["y"] = 1.8
    labels, observed, _ = lane_labels(quiet, {2: 1.8, 3: 5.4})
    assert observed[0] and labels[0] == 0


def test_first_opposite_crossing_cannot_be_confirmed_by_later_return():
    track = label_track(350)
    track["yVelocity"] = 0.0
    track.loc[10:19, "yVelocity"] = 1.0
    track.loc[60:149, "yVelocity"] = -1.0
    track.loc[160:249, "yVelocity"] = 1.0
    track["y"] = 5.4 + np.cumsum(track.yVelocity) * 0.04
    track["laneId"] = np.floor(track.y / 3.6).astype(int) + 2
    labels, observed, audit = lane_labels(track, {2: 1.8, 3: 5.4, 4: 9.0})
    assert observed[0] and labels[0] == 0
    assert audit["opposite_cross"][0] and audit["multiple_crosses"][0]


def test_first_aligned_crossing_stays_valid_with_multiple_later_changes():
    track = label_track(10)
    track.loc[160:249, "yVelocity"] = -1.0
    track["y"] = 1.8 + np.cumsum(track.yVelocity) * 0.04
    track["laneId"] = np.floor(track.y / 3.6).astype(int) + 2
    labels, observed, audit = lane_labels(track, {2: 1.8, 3: 5.4})
    assert observed[0] and labels[0] == 2 and audit["multiple_crosses"][0]


def test_nonadjacent_or_unmapped_transition_is_not_a_lane_choice():
    for target, centers in ((4, {2: 1.8, 3: 5.4, 4: 9.0}), (3, {2: 1.8})):
        track = label_track(10)
        track.loc[track.laneId == 3, "laneId"] = target
        labels, observed, audit = lane_labels(track, centers)
        assert labels[0] == 0 and not observed[0] and audit["nonadjacent_transition"][0]


def test_episode_unfinished_at_ten_second_horizon_is_not_a_keep_label():
    track = label_track(350)
    track.loc[10:280, "yVelocity"] = 0.16
    track["y"] = 1.8 + np.cumsum(track.yVelocity) * 0.04
    track["laneId"] = np.where(track.y < 3.6, 2, 3)
    labels, observed, audit = lane_labels(track, {2: 1.8, 3: 5.4})
    assert labels[0] == 0 and not observed[0]
    assert audit["horizon_unresolved"][0]
    assert not audit["truncated_future"][0]


def complete_recording(gap=False):
    frames = np.arange(1, 276)
    u = np.clip((frames - 50) / 150, 0, 1)
    y = 1.8 + 3.6 * (10 * u**3 - 15 * u**4 + 6 * u**5)
    vy = np.gradient(y, 0.04)
    ay = np.gradient(vy, 0.04)
    track = pd.DataFrame(
        {
            "id": 7,
            "frame": frames,
            "y": y,
            "xVelocity": 25.0,
            "yVelocity": vy,
            "yAcceleration": ay,
            "_abnormal": False,
        }
    )
    if gap:
        track = track[track.frame != 75]
    track = track.set_index(["id", "frame"])
    meta = pd.DataFrame(
        {
            "id": [7],
            "drivingDirection": [2],
            "class": ["Car"],
            "width": [4.5],
            "height": [1.8],
        }
    ).set_index("id")
    return HighDRecording(1, track, meta, {"frameRate": 25})


def test_complete_raw_event_retains_pre_post_history_and_does_not_bridge_gaps():
    geometry = {
        "direction_2_lanes": [2, 3],
        "lanes": {2: {"center": 1.8}, 3: {"center": 5.4}},
    }
    events, states, offsets, _ = extract_complete_events(
        complete_recording(), "val", geometry
    )
    assert len(events) == 1
    event = events.iloc[0]
    assert event.recording_id == 1 and event.vehicle_id == 7 and event.split == "val"
    assert offsets[-1] == event.end_frame - event.start_frame + 51
    assert len(states) == offsets[-1]
    assert len(states) * 0.04 > 5.96
    assert event.start_frame < event.cross_frame < event.end_frame
    broken, _, _, _ = extract_complete_events(
        complete_recording(gap=True), "val", geometry
    )
    assert len(broken) == 0


def test_direction_two_mirroring_matches_world_lateral_actions():
    recording = complete_recording()
    geometry = {
        "direction_2_lanes": [2, 3],
        "lanes": {2: {"center": 1.8}, 3: {"center": 5.4}},
    }
    original = recording.tracks.copy()
    canonical_lateral(recording, geometry)
    np.testing.assert_allclose(recording.tracks.y, -original.y)
    np.testing.assert_allclose(recording.tracks.yVelocity, -original.yVelocity)
    events, states, _, _ = extract_complete_events(recording, "val", geometry)
    assert events.iloc[0].direction == -1
    assert events.iloc[0].target_y_m < events.iloc[0].source_y_m
    assert states[len(states) // 2, 2] < 0


# MOBIL lane changes

THETA = torch.tensor([33.0, 2.0, 1.2, 1.4, 2.0]).view(1, 1, 5).expand(1, 6, 5)


def _map() -> tuple[torch.Tensor, torch.Tensor]:
    maps = torch.zeros(1, 3, 5, 6)
    maps[..., 0] = torch.linspace(-100.0, 100.0, 5)
    maps[0, :, :, 1] = torch.tensor((-3.6, 0.0, 3.6))[:, None]
    maps[..., 2] = 1.0
    maps[..., 4] = 3.6
    return maps, torch.ones(1, 3, 5, dtype=torch.bool)


def test_mobil_selects_clear_side_for_persistent_slow_leader() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[0, 1:5] = True
    states[0, 1, :3] = torch.tensor((0.0, 0.0, 25.0))
    states[0, 2, :3] = torch.tensor((14.0, 0.0, 10.0))
    states[0, 3, :3] = torch.tensor((35.0, 3.6, 25.0))
    # A fast, close rear vehicle makes the +y target fail MOBIL safety.
    states[0, 4, :3] = torch.tensor((-4.0, 3.6, 36.0))
    maps, map_valid = _map()
    relations = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    decision = evaluate_mobil_candidates(states, valid, THETA, relations)
    assert decision.selected[0, 0]
    assert decision.best_side[0, 0].item() == -1
    assert decision.safe[0, 0, 0]
    assert not decision.safe[0, 0, 1]


def test_mobil_rejects_target_that_forces_excess_rear_braking() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[0, 1:5] = True
    states[0, 1, :3] = torch.tensor((0.0, 0.0, 20.0))
    states[0, 2, :3] = torch.tensor((20.0, 0.0, 8.0))
    states[0, 3, :3] = torch.tensor((-2.0, -3.6, 38.0))
    states[0, 4, :3] = torch.tensor((-2.0, 3.6, 38.0))
    maps, map_valid = _map()
    relations = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    decision = evaluate_mobil_candidates(
        states, valid, THETA, relations, safe_braking_mps2=3.0
    )
    assert not decision.safe[0, 0].any()
    assert not decision.selected[0, 0]


def test_mobil_accepts_actor_local_tensor_parameters() -> None:
    states = torch.zeros(1, 7, 6)
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[0, 1:4] = True
    states[0, 1, :3] = torch.tensor((0.0, 0.0, 25.0))
    states[0, 2, :3] = torch.tensor((14.0, 0.0, 10.0))
    states[0, 3, :3] = torch.tensor((35.0, -3.6, 25.0))
    maps, map_valid = _map()
    relations = build_dynamic_interaction_relations(states, valid, maps, map_valid)
    low_threshold = evaluate_mobil_candidates(
        states,
        valid,
        THETA,
        relations,
        minimum_incentive_mps2=torch.zeros(1, 6),
    )
    high_threshold = evaluate_mobil_candidates(
        states,
        valid,
        THETA,
        relations,
        minimum_incentive_mps2=torch.full((1, 6), 1.0e4),
    )
    assert low_threshold.selected[0, 0]
    assert not high_threshold.selected.any()


# Shared IDM parameters

def test_torch_and_numpy_idm_agree_and_do_not_brake_for_a_receding_leader():
    theta = np.asarray([35.0, 2.0, 1.0, 1.0, 2.0])
    gap = np.asarray([20.0, 60.0])
    speed = np.asarray([20.0, 25.0])
    leaders = np.asarray([40.0, 20.0])
    expected = idm_acceleration(gap, speed, leaders, theta)
    actual = torch_idm(*(torch.from_numpy(x) for x in (gap, speed, leaders, theta)))
    np.testing.assert_allclose(actual.numpy(), expected)
    assert expected[0] > 0.0


def test_parameter_fit_reconstructs_an_identifiable_synthetic_driver():
    rng = np.random.default_rng(1)
    data = {
        "gap": rng.uniform(15.0, 150.0, 200),
        "speed": rng.uniform(8.0, 35.0, 200),
        "leader_speed": rng.uniform(8.0, 35.0, 200),
    }
    theta = np.asarray([36.0, 2.0, 1.2, 1.1, 2.2])
    data["acceleration"] = idm_acceleration(**data, theta=theta)
    fitted = fit_parameters(data)
    np.testing.assert_allclose(np.exp(fitted), theta, rtol=0.01)


def test_float32_cache_observations_do_not_zero_the_optimizer_jacobian():
    rng = np.random.default_rng(2)
    data = {
        "gap": rng.uniform(20.0, 150.0, 400).astype(np.float32),
        "speed": rng.uniform(10.0, 35.0, 400).astype(np.float32),
        "leader_speed": rng.uniform(10.0, 35.0, 400).astype(np.float32),
    }
    theta = np.asarray([38.0, 2.5, 1.3, 1.3, 2.4])
    data["acceleration"] = idm_acceleration(**data, theta=theta).astype(np.float32)
    fitted = fit_parameters(data)
    np.testing.assert_allclose(np.exp(fitted), theta, rtol=0.01)


def test_parameter_draws_replay_the_same_episode_latents():
    population = {"log_mean": np.log([33, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.02}
    latent = np.random.default_rng(3).standard_normal((2, 6, 5))
    np.testing.assert_array_equal(
        sample_theta(population, latent), sample_theta(population, latent)
    )
    assert not np.array_equal(
        sample_theta(population, latent), sample_theta(population, -latent)
    )


def test_leader_assignment_uses_lane_and_actual_vehicle_lengths():
    states = np.zeros((1, 7, 6), np.float32)
    states[0, :, 0] = [0, 10, 30, 20, 5, 40, 50]
    states[0, 3, 1] = 3.6
    valid = np.ones((1, 7), bool)
    dimensions = np.tile([4.8, 1.8], (1, 7, 1)).astype(np.float32)
    dimensions[0, 2, 0] = 10.0
    _, leader, gap, _, _ = neighbors(states, valid, dimensions[0], np.array([0.0, 3.6]))
    assert leader[0, 1] == 2
    np.testing.assert_allclose(gap[0, 1], 12.6)
    assert leader[0, 3] == -1


# Lane choice

def test_no_current_leader_does_not_use_an_unrelated_ego_speed():
    states = torch.zeros(1, 7, 6)
    states[0, 0, :4] = torch.tensor([10.0, 3.6, 5.0, 0.0])
    states[0, 1, :4] = torch.tensor([0.0, 0.0, 20.0, 0.0])
    valid = torch.zeros(1, 7, dtype=torch.bool)
    valid[:, :2] = True
    maps = torch.zeros(1, 3, 8, 6)
    maps[..., 1] = torch.tensor([-3.6, 0.0, 3.6])[None, :, None]
    maps[..., 4] = 3.6
    relation = build_dynamic_interaction_relations(
        states,
        valid,
        maps,
        torch.ones(1, 3, 8, dtype=torch.bool),
    )
    features = lane_choice_features(states, torch.full((1, 7), 4.8), relation)
    assert relation.leader_index[0, 1] == -1
    torch.testing.assert_close(features[0, 0, :, 3], torch.zeros(2))


# Observation history

def test_own_acceleration_cannot_reenter_the_driver_correction():
    current = torch.zeros(2, 2, 6)
    current[:, 1, 2] = 20
    history = current[:, None].repeat(1, 6, 1, 1)
    history[:, 0, 1, 4] = torch.tensor([-5.0, 4.0])
    valid = torch.zeros(2, 6, 2, dtype=torch.bool)
    valid[:, :, 1] = True
    features = response_history_features(
        current,
        history,
        valid,
        torch.full((2, 1), -1),
        torch.tensor([4.8, 1.8]).expand(2, 2, 2),
    )
    torch.testing.assert_close(features, torch.zeros(2, 1, 2), atol=1e-6, rtol=0)


def test_raw_history_never_joins_gaps_or_changed_leaders(monkeypatch):
    d = {
        "recording": np.ones(4, int),
        "vehicle": np.ones(4, int),
        "frame": np.array([0, 5, 15, 20]),
        "free": np.zeros(4, bool),
        "leader_vehicle": np.array([2, 2, 2, 3]),
        "acceleration": np.array([0.1, 0.2, 0.3, 0.4]),
        "leader_speed": np.array([20.0, 19.8, 19.5, 25.0]),
        "speed": np.full(4, 21.0),
        "gap": np.full(4, 30.0),
    }
    monkeypatch.setattr(
        raw_data,
        "load_group",
        lambda *args: {"train": {key: value.copy() for key, value in d.items()}},
    )
    result = raw_data.load_following()["train"]
    np.testing.assert_array_equal(
        result["leader_history_available"], [False, True, False, False]
    )
    np.testing.assert_allclose(result["leader_acceleration"], [0, -1, 0, 0])
    assert "past_acceleration" not in result
