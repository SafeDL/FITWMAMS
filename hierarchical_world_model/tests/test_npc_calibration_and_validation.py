"""NPC calibration, lateral/residual models, and physical traffic validation tests."""


import numpy as np
import pytest
import torch

from hierarchical_world_model.highD.render_bridge_playbacks import vehicle_polygons
from hierarchical_world_model.src.highway import _highway_classes
from hierarchical_world_model.src.npc_experiments import calibration
from hierarchical_world_model.src.npc_experiments import road as traffic
from hierarchical_world_model.src.npc_experiments.calibration import (
    compact_mobil,
    conditional_predictions,
    lane_probabilities,
    longitudinal_design,
)
from hierarchical_world_model.src.npc_experiments.lateral import (
    distance,
    event_histograms,
    lane_events,
    lateral_protocol,
)
from hierarchical_world_model.src.npc_experiments.metrics import (
    diagnostic_states,
    hellinger,
)
from hierarchical_world_model.src.npc_experiments.residual import (
    autoregression_parameters,
    driver_residuals,
    residual_correlations,
)
from hierarchical_world_model.src.npc_experiments.road import (
    entry_lane_intent,
    neighbors,
    packed_candidates,
    rectangular_contacts,
    simulate_road,
    traffic_statistics,
)
from hierarchical_world_model.src.stochastic_drivers.driver_policy import (
    causal_maneuver_features,
    corrected_acceleration,
    exclusive_lane_probabilities,
    longitudinal_features,
)
from hierarchical_world_model.src.stochastic_drivers.idm_population import (
    idm_acceleration,
    torch_idm,
)
from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
    LearnedLaneTrajectory,
)
from hierarchical_world_model.src.stochastic_drivers.mobil_response import (
    evaluate_mobil_candidates,
)

# --- test_npc_calibration ---

def _population():
    return {
        "log_mean": np.log([33, 2, 1.2, 1.0, 2.0]),
        "log_cov": np.zeros((5, 5)),
    }


@pytest.mark.parametrize("with_correction", [False, True])
def test_lane_calibration_probabilities_match_executed_competing_choices(
    with_correction,
):
    rng = np.random.default_rng(17)
    count = 200
    own = rng.uniform(-30, 30, (count, 2)).astype(np.float32)
    social = rng.uniform(-15, 15, (count, 2)).astype(np.float32)
    safe = rng.random((count, 2)) > 0.3
    safe[:2] = [[False, False], [True, True]]
    own[1], social[1] = [2, 2], [0, 0]  # Double-choice ties always go to lower-y.
    features = rng.normal(size=(count, 2, 8)).astype(np.float32)
    mobil = {"politeness": 0.3, "bias": -3, "slope": 0.2}
    if with_correction:
        mobil["correction"] = {
            "lane": {
                "feature_mean": rng.normal(size=8).tolist(),
                "feature_std": rng.uniform(0.2, 2, 8).tolist(),
                "coef": rng.normal(scale=0.15, size=9).tolist(),
                "strength": 0.75,
            }
        }
    numpy_probability = lane_probabilities(
        {"features": features, "available": safe},
        _population(),
        mobil,
        inputs=(own, social, safe),
    )
    executed = exclusive_lane_probabilities(
        torch.from_numpy(own + mobil["politeness"] * social),
        torch.from_numpy(safe),
        mobil,
        features=torch.from_numpy(features),
        correction=mobil.get("correction"),
    ).numpy()
    np.testing.assert_allclose(numpy_probability, executed, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(numpy_probability.sum(-1), 1, atol=1e-7)
    assert np.all(numpy_probability[:, 1:][~safe] == 0)
    assert numpy_probability[1, 1] > numpy_probability[1, 2]


def _following():
    gap = np.array([-1, 0, 1, 5, 20, 1e6], np.float32)
    data = {
        "gap": gap,
        "entry_features": np.array(
            [
                [0, 0, 0, 0],
                [1, 0.3, -2, 3],
                [1, 0.5, 4, 2],
                [0, 0, 0, 0],
                [1, 1.0, 8, -1],
                [1, 0.7, 6, 1],
            ],
            np.float32,
        ),
        "speed": np.array([15, 15, 15, 15, 25, 35], np.float32),
        "leader_speed": np.array([20, 20, 20, 20, 28, 35], np.float32),
        "free": gap >= 1e5,
        "recording": np.array([1, 1, 1, 2, 2, 2]),
        "vehicle": np.arange(6),
        "changing": np.array([0, 1, 1, 0, 1, 0], np.float32),
        "progress": np.linspace(0, 1, 6, dtype=np.float32),
        "lateral_speed": np.array([0, 0.2, 0.4, 0, 0.6, 0.1], np.float32),
        "past_acceleration": np.array([0, 0.2, -0.1, 0, 0.4, 0], np.float32),
        "leader_acceleration": np.array([0, 0.5, -0.3, 0, 0.2, 0], np.float32),
        "history_available": np.array([False, True, True, False, True, False]),
        "leader_history_available": np.array([False, True, True, False, True, False]),
    }
    for name in ("gap", "speed", "leader_speed"):
        data["past_" + name] = data[name].copy()
    past = idm_acceleration(
        data["past_gap"],
        data["past_speed"],
        data["past_leader_speed"],
        np.exp(_population()["log_mean"]),
    ).clip(-8, 4)
    data["past_residual"] = np.where(
        data["history_available"], data["past_acceleration"] - past, 0
    )
    return data


def test_longitudinal_normalization_matches_runtime_physical_features():
    data = _following()
    design, mean, std = longitudinal_design(data)
    torch_features = longitudinal_features(
        *[torch.from_numpy(data[key]) for key in ("gap", "speed", "leader_speed")],
        history_features=torch.from_numpy(
            np.column_stack(
                [
                    data[key]
                    for key in (
                        "leader_acceleration",
                        "leader_history_available",
                    )
                ]
            )
        ),
        entry_features=torch.from_numpy(data["entry_features"]),
        maneuver_features=torch.from_numpy(
            np.column_stack(
                [data[key] for key in ("changing", "progress", "lateral_speed")]
            )
        ),
    ).numpy()
    np.testing.assert_allclose(design[:, 1:], (torch_features - mean) / std, atol=2e-6)
    np.testing.assert_allclose(design[:, 1:].mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(design[:, 1:].std(0), 1, atol=1e-6)
    reused, reused_mean, reused_std = longitudinal_design(data, mean, std)
    np.testing.assert_array_equal(design, reused)
    np.testing.assert_array_equal(mean, reused_mean)
    np.testing.assert_array_equal(std, reused_std)


def test_longitudinal_design_excludes_own_realized_action_history():
    data = _following()
    first, _, _ = longitudinal_design(data)
    data["past_acceleration"][:] = 1e4
    data["past_residual"][:] = -1e4
    data["history_available"][:] = ~data["history_available"]
    second, _, _ = longitudinal_design(data)
    np.testing.assert_array_equal(first, second)


def test_publication_removes_inactive_residuals_without_changing_actions():
    data, population = _following(), _population()
    _, mean, std = longitudinal_design(data)
    model = {
        "correction": {
            "longitudinal": {
                "feature_mean": mean.tolist(),
                "feature_std": std.tolist(),
                "mean_coef": [0.0] * 14,
                "variance_coef": [0.0] * 14,
                "mean_strength": 0.0,
                "noise_strength": 0.0,
            },
            "diagnostics": {"fit": 1},
            "ridge": 0.1,
            "response_blend": 1.0,
        }
    }
    deployed = compact_mobil(model)
    assert "longitudinal" not in deployed["correction"]
    assert "longitudinal" in model["correction"]
    assert deployed["correction"] == {"response_blend": 1.0}
    np.testing.assert_array_equal(
        conditional_predictions(data, population, model),
        conditional_predictions(data, population, deployed),
    )


def test_finite_idm_actions_agree_for_zero_and_negative_gaps():
    data = _following()
    theta = np.exp(_population()["log_mean"])
    numpy_action = idm_acceleration(
        data["gap"].astype(np.float64),
        data["speed"].astype(np.float64),
        data["leader_speed"].astype(np.float64),
        theta,
    )
    executed = torch_idm(
        *[
            torch.from_numpy(data[key]).double()
            for key in ("gap", "speed", "leader_speed")
        ],
        torch.from_numpy(theta),
    ).numpy()
    assert np.isfinite(numpy_action).all() and np.isfinite(executed).all()
    np.testing.assert_allclose(numpy_action, executed, rtol=1e-7, atol=2e-7)


def test_conditional_acceleration_distribution_matches_stationary_runtime_correction():
    data, population = _following(), _population()
    _, mean, std = longitudinal_design(data)
    correction = {
        "longitudinal": {
            "feature_mean": mean.tolist(),
            "feature_std": std.tolist(),
            "mean_coef": [
                0.2,
                0.05,
                -0.1,
                0.03,
                0.02,
                -0.02,
                0,
                0,
                0,
                0,
                0.1,
                0.05,
                -0.03,
                0.02,
            ],
            "variance_coef": [-2, 0.02, -0.1, 0.03, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "autoregression": autoregression_parameters([1.8, -0.85]),
            "mean_strength": 0.5,
            "noise_strength": 0.5,
        }
    }
    samples, seed = 16, 11
    calibrated = conditional_predictions(
        data, population, {"correction": correction}, samples, seed
    )
    innovations = (
        np.random.default_rng([seed, 21])
        .standard_normal((samples, len(data["gap"])))
        .astype(np.float32)
    )
    executed, state = corrected_acceleration(
        *[
            torch.from_numpy(data[key])[None].expand(samples, -1)
            for key in ("gap", "speed", "leader_speed")
        ],
        torch.tensor(np.exp(population["log_mean"]), dtype=torch.float32).expand(
            samples, len(data["gap"]), -1
        ),
        correction=correction,
        entry_features=torch.from_numpy(data["entry_features"])[None].expand(
            samples, -1, -1
        ),
        innovation=torch.from_numpy(innovations),
        history_features=torch.from_numpy(
            np.column_stack(
                [
                    data[key]
                    for key in (
                        "leader_acceleration",
                        "leader_history_available",
                    )
                ]
            )
        )[None].expand(samples, -1, -1),
        maneuver_features=torch.from_numpy(
            np.column_stack(
                [data[key] for key in ("changing", "progress", "lateral_speed")]
            )
        )[None].expand(samples, -1, -1),
    )
    np.testing.assert_allclose(calibrated, executed.numpy(), rtol=3e-6, atol=3e-6)
    np.testing.assert_array_equal(state[..., 0].numpy(), innovations)
    assert np.isfinite(calibrated).all()
    assert calibrated.min() >= -8 and calibrated.max() <= 4


def test_conditional_lane_gradient_matches_finite_difference_with_impossible_labels(
    monkeypatch,
):
    from types import SimpleNamespace

    population, data = _population(), _following()
    data["acceleration"] = np.linspace(-0.2, 0.2, 6)
    data["frame"] = np.arange(6) * 5
    population["driver_keys"] = np.column_stack((data["recording"], data["vehicle"]))
    population["driver_log_parameters"] = np.tile(population["log_mean"], (6, 1))
    lane = {
        "label": np.array([1, 1, 0]),
        "features": np.random.default_rng(3).normal(size=(3, 2, 8)),
    }
    safe = np.array([[False, False], [True, False], [True, True]])
    lane["available"] = safe
    own = np.array([[0, 0], [2, 1], [1, -1]], dtype=np.float32)
    monkeypatch.setattr(
        calibration, "lane_inputs", lambda *args: (own, np.zeros_like(own), safe)
    )
    evaluated = []

    def minimize(objective, initial, **kwargs):
        point = np.linspace(-0.2, 0.3, 8)
        loss, gradient = objective(point)
        numeric = np.zeros(8)
        for coordinate in range(8):
            delta = np.zeros(8)
            delta[coordinate] = 1e-5
            numeric[coordinate] = (
                objective(point + delta)[0] - objective(point - delta)[0]
            ) / 2e-5
        np.testing.assert_allclose(gradient, numeric, rtol=2e-6, atol=2e-7)
        assert np.isfinite(loss) and np.isfinite(gradient).all()
        evaluated.append((loss, gradient))
        return SimpleNamespace(success=True, x=point)

    monkeypatch.setattr(calibration, "minimize", minimize)
    mobil = {"politeness": 0.3, "bias": -3, "slope": 0.1}
    calibration.fit_correction(data, lane, population, mobil, 0.1)
    lane["label"][
        0
    ] = 2  # Both impossible choices contribute the same constant clipped loss.
    calibration.fit_correction(data, lane, population, mobil, 0.1)
    assert evaluated[0][0] == evaluated[1][0]
    np.testing.assert_array_equal(evaluated[0][1], evaluated[1][1])


def test_lane_marginalization_reuses_physical_driver_traits_across_neighbor_roles(
    monkeypatch,
):
    population = _population()
    population["log_cov"] = np.eye(5) * 0.03
    data = {
        "recording": np.array([4, 4, 4]),
        "vehicle": np.array([10, 10, 11]),
        "current_rear_vehicle": np.array([11, 11, 10]),
        "target_rear_vehicle": np.array([[12, 13], [12, 13], [10, 12]]),
        "features": np.zeros((3, 2, 8)),
    }
    sampled_traits = []

    def inputs(data, population, parameters):
        codes = data["vehicle"]
        focal_index = {
            int(actor): int(np.flatnonzero(codes == actor)[0])
            for actor in np.unique(codes)
        }
        for position, rear in enumerate(data["current_rear_vehicle"]):
            if int(rear) in focal_index:
                np.testing.assert_array_equal(
                    parameters["current_rear"][position],
                    parameters["own"][focal_index[int(rear)]],
                )
        for position, actor in enumerate(codes):
            np.testing.assert_array_equal(
                parameters["own"][position], parameters["own"][focal_index[int(actor)]]
            )
        sampled_traits.append(parameters["own"].copy())
        own = np.column_stack(
            (parameters["own"][:, 0] - 33, 5 * (parameters["own"][:, 3] - 1))
        )
        return own, np.zeros_like(own), np.ones_like(own, bool)

    monkeypatch.setattr(calibration, "lane_inputs", inputs)
    mobil = {"politeness": 0.3, "bias": -3, "slope": 0.2}
    probability = calibration.sampled_lane_probabilities(
        data, population, mobil, samples=16
    )
    traits = np.stack(sampled_traits)
    assert np.std(traits[:, 0, 0]) > 0.1
    np.testing.assert_array_equal(probability[0], probability[1])
    sampled_traits.clear()
    order = np.array([2, 1, 0])
    reordered = calibration.sampled_lane_probabilities(
        {key: value[order] for key, value in data.items()},
        population,
        mobil,
        samples=16,
    )
    np.testing.assert_allclose(probability[order], reordered, atol=1e-12)


def test_acceptance_intervals_can_be_recomputed_from_saved_recording_histograms(
    monkeypatch, tmp_path
):
    from hierarchical_world_model.src.npc_experiments.metrics import hellinger

    closing = np.tile([-6, -4, -2, 0, 2, 4, 6, 0], 2)
    free = np.tile([False] * 7 + [True], 2)
    data = {
        "speed": np.full(16, 20.0),
        "leader_speed": 20.0 - closing,
        "gap": np.where(free, 1e6, 15),
        "free": free,
        "acceleration": -0.05 * closing,
        "recording": np.repeat([1, 2], 8),
        "changing": np.tile([False, True], 8),
    }
    rear_gap = np.tile([10, 20, 40, 80], 2)
    lane = {
        "recording": np.repeat([1, 2], 4),
        "label": np.array([1, 0, 2, 0, 0, 1, 0, 2]),
        "available": np.ones((8, 2), bool),
        "target_rear_gap": np.column_stack((rear_gap, rear_gap + 3)),
        "target_front_gap": np.column_stack((rear_gap + 5, rear_gap + 10)),
    }
    probability = np.tile(
        [[0.8, 0.15, 0.05], [0.7, 0.1, 0.2], [0.6, 0.3, 0.1], [0.9, 0.05, 0.05]],
        (2, 1),
    )
    monkeypatch.setattr(
        calibration,
        "conditional_predictions",
        lambda *args: np.stack(
            (data["acceleration"] + 0.05, data["acceleration"] - 0.02)
        ),
    )
    monkeypatch.setattr(
        calibration, "sampled_lane_probabilities", lambda *args: probability
    )
    samples = 64
    report, numeric = calibration.conditional_metrics(
        data, lane, _population(), {}, bootstrap=samples
    )
    path = tmp_path / "statistics.npz"
    np.savez_compressed(path, **numeric)
    with np.load(path) as saved:
        for row in report["acceleration"]:
            count = saved[row["group"] + "_real"].sum()
            squared_error = saved[row["group"] + "_squared_error_recording_sums"].sum()
            np.testing.assert_allclose(
                np.sqrt(squared_error / count), row["mean_RMSE_mps2"]
            )
        recordings = saved["lane_recordings"]
        draws = np.random.default_rng(calibration.SEED).integers(
            len(recordings), size=(samples, len(recordings))
        )
        for index, variable in enumerate(("target_rear_gap", "target_front_gap")):
            real = saved[variable + "_real_recording"]
            model = saved[variable + "_model_recording"]
            np.testing.assert_allclose(real.sum(0), saved[variable + "_real"])
            np.testing.assert_allclose(model.sum(0), saved[variable + "_model"])
            values = hellinger(real[draws].sum(1), model[draws].sum(1))
            assert values.std(ddof=1) > 0
            np.testing.assert_allclose(
                values.std(ddof=1), report["lane"]["acceptance_SE"][index]
            )
            np.testing.assert_allclose(
                np.quantile(values, [0.025, 0.975]),
                report["lane"]["acceptance_CI95"][index],
            )


# --- test_npc_lateral ---

def lane_trace():
    t = np.arange(301) * 0.04
    phase = ((t - 1.5) / 7).clip(0, 1)
    y = 4 * (10 * phase**3 - 15 * phase**4 + 6 * phase**5)
    state = np.zeros((len(t), 1, 6), np.float32)
    state[:, 0, 0] = 20 * t
    state[:, 0, 1] = y
    state[:, 0, 2] = 20
    state[:, 0, 3] = np.gradient(y, 0.04)
    state[:, 0, 5] = np.gradient(state[:, 0, 3], 0.04)
    return state


def test_common_event_definition_counts_real_and_simulated_motion_identically():
    import pandas as pd

    states = lane_trace()
    valid = np.ones(states.shape[:2], bool)
    events, completed, curves = lane_events(
        states, valid, [0, 4, 8], np.array([[4.5, 1.8]])
    )
    complete = [row for row in events if row["observed_complete"]]
    assert len(complete) == completed.sum() == 1
    assert complete[0]["direction"] == 1
    assert curves.shape == (1, 2, 101)
    # No-neighbor categories survive; finite gaps supplied only for bin fitting.
    train = pd.DataFrame(complete * 20)
    train["front_gap"] = np.linspace(10, 60, 20)
    train["rear_gap"] = np.linspace(15, 70, 20)
    train["front_relative_speed"] = np.linspace(-3, 3, 20)
    train["rear_relative_speed"] = np.linspace(-2, 2, 20)
    protocol = lateral_protocol(train)
    hist = event_histograms(events, protocol)
    assert hist["start_gap_joint"][-1, -1] == 1
    assert distance(hist["direction"], hist["direction"]) == 0


def test_truncated_observation_is_kept_as_censored_not_a_completed_event():
    states = lane_trace()[:120]
    events, completed, curves = lane_events(
        states, np.ones(states.shape[:2], bool), [0, 4, 8], np.array([[4.5, 1.8]])
    )
    assert any(row["status"] == "end_censored" for row in events)
    assert not completed.any()
    assert not len(curves)


def test_maneuver_anchor_uses_past_motion_and_changes_only_after_settling():
    source = torch.tensor(0.0)
    outputs = []
    for y, vy, centre in [(0, 0, 0), (1, 0.5, 0), (2.5, 0.5, 4), (4, 0, 4)]:
        current = torch.tensor([0.0, float(y), 20.0, float(vy), 0.0, 0.0])
        features, source = causal_maneuver_features(
            current, source, torch.tensor(float(centre)), torch.tensor(4.0)
        )
        outputs.append(features)
    torch.testing.assert_close(outputs[2], torch.tensor([1.0, 0.625, 0.5]))
    torch.testing.assert_close(outputs[3], torch.zeros(3))
    assert source == 4


def test_empty_event_distribution_is_not_silently_a_good_match():
    assert distance([0, 0], [0, 0]) == 0
    assert distance([0, 0], [1, 0]) == 1


def extract(y, valid=None):
    states = np.zeros((len(y), 1, 6))
    states[:, 0, 0] = np.arange(len(y))
    states[:, 0, 1] = y
    valid = np.ones(states.shape[:-1], bool) if valid is None else valid[:, None]
    return lane_events(states, valid, [-3.8, 0.0, 3.8], np.array([[4.8, 1.9]]))[0]


def test_early_motion_uses_lane_before_actual_crossing():
    y = np.r_[np.linspace(-0.45, 3.4, 110), np.full(40, 3.4)]
    events = extract(y)
    assert any(e["completed"] and e["direction"] == 1 for e in events)
    assert not any(e["observed_start"] for e in events)


def test_complete_observation_has_start_and_settling_margin():
    y = np.r_[np.zeros(25), np.linspace(0, 3.8, 90), np.full(35, 3.8)]
    assert any(e["observed_complete"] for e in extract(y))


def test_crossing_without_settling_is_retained_as_censored():
    y = np.linspace(-0.45, 3.4, 150)
    events = extract(y)
    assert any(e["cross_frame"] >= 0 for e in events)
    assert not any(e["completed"] for e in events)
    assert any(e["status"] == "end_censored" for e in events)


def test_multiple_crossings_are_not_completed():
    y = np.r_[np.full(20, -3.8), np.linspace(-3.8, 3.8, 100), np.full(30, 3.8)]
    assert not any(e["completed"] for e in extract(y))


def test_missing_source_tail_is_exit_censored():
    y = np.linspace(0, 3.8, 150)
    valid = np.arange(150) < 90
    events = extract(y, valid)
    assert any(e["status"] == "exit_censored" for e in events)


# --- test_npc_residual ---

def test_residual_correlations_do_not_join_gaps_or_physical_drivers():
    data = {
        "recording": np.array([1, 1, 1, 1, 2, 2]),
        "vehicle": np.array([1, 1, 1, 2, 1, 1]),
        "frame": np.array([0, 5, 15, 20, 0, 5]),
    }
    residual = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    centered, means = driver_residuals(data, residual)
    np.testing.assert_allclose(means, [2, 4, 5.5])
    np.testing.assert_allclose(centered, [-1, 0, 1, 0, -0.5, 0.5])
    assert residual_correlations(data, residual, lags=(1,))[0]["pairs"] == 2


@pytest.mark.parametrize("coefficients", [[1.88, -0.90], [0.92, 0.05]])
def test_ar2_has_stationary_variance_and_reproduces_serial_covariance(coefficients):
    parameters = autoregression_parameters(coefficients)
    a, b = parameters["coefficients"]
    rho = parameters["initial_correlation"]
    rng = np.random.default_rng(11)
    count = 12000
    noise = rng.standard_normal((180, count)).astype(np.float64)
    state = None
    speed = torch.full((count,), 20.0, dtype=torch.float64)
    theta = torch.tensor([33.0, 2.0, 1.2, 1.0, 2.0], dtype=torch.float64)
    correction = {
        "longitudinal": {
            "feature_mean": [0] * 13,
            "feature_std": [1] * 13,
            "mean_coef": [0] * 14,
            "variance_coef": [0] * 14,
            "autoregression": parameters,
            "mean_strength": 0.0,
            "noise_strength": 0.1,
        }
    }
    traces = []
    initial = torch.from_numpy(rng.standard_normal((count, 2)))
    from hierarchical_world_model.src.stochastic_drivers.idm_population import torch_idm

    base = torch_idm(torch.full_like(speed, 80), speed, speed, theta)
    for innovation in noise:
        action, state = corrected_acceleration(
            torch.full_like(speed, 80),
            speed,
            speed,
            theta,
            correction=correction,
            residual_state=state,
            innovation=torch.from_numpy(innovation),
            initial_innovation=initial,
        )
        traces.append(((action - base) / 0.1).numpy().copy())
    traces = np.asarray(traces)
    np.testing.assert_allclose(traces.var(axis=1), 1, atol=0.04)
    expected = [1.0, rho]
    for lag in range(2, 21):
        expected.append(a * expected[-1] + b * expected[-2])
    knots = traces[::5]
    for lag in (1, 2, 5, 10, 20):
        empirical = np.mean(knots[:-lag] * knots[lag:])
        assert abs(empirical - expected[lag]) < 0.035


def test_stationary_fit_recovers_ar_process_without_crossing_a_frame_gap():
    from hierarchical_world_model.src.npc_experiments.residual import fit_autoregression

    rng = np.random.default_rng(16)
    values = np.zeros(10000)
    noise = rng.standard_normal(len(values))
    for tick in range(2, len(values)):
        values[tick] = 0.7 * values[tick - 1] - 0.2 * values[tick - 2] + noise[tick]
    frames = np.arange(len(values)) * 5
    frames[5000:] += 100
    data = {
        "frame": frames,
        "vehicle": np.zeros(len(values), int),
        "recording": np.ones(len(values), int),
    }
    fitted, observed = fit_autoregression(data, values)
    np.testing.assert_allclose(fitted["coefficients"], [0.7, -0.2], atol=0.035)
    assert observed[0]["pairs"] == len(values) - 2
    assert np.max(abs(np.roots([1, *(-np.asarray(fitted["coefficients"]))]))) < 1


# --- test_behavior_validation ---

def _behavior_traffic():
    state = np.zeros((1, 7, 6), np.float32)
    state[0, :, 0] = [0, 60, -60, 30, -30, 30, -30]
    state[0, :, 1] = [0, 0, 0, 3.6, 3.6, -3.6, -3.6]
    state[..., 2] = 25
    valid = np.ones((1, 7), bool)
    dimensions = np.tile([4.8, 1.8], (1, 7, 1)).astype(np.float32)
    maps = np.zeros((1, 3, 8, 6), np.float32)
    maps[..., 0] = np.linspace(-200, 200, 8)
    maps[..., 1] = np.array([-3.6, 0, 3.6])[None, :, None]
    maps[..., 2] = 1
    maps[..., 4] = 3.6
    map_valid = np.ones((1, 3, 8), bool)
    return state, valid, dimensions, maps, map_valid


def test_hellinger_bounds_and_mass_not_density():
    assert hellinger([2, 8], [20, 80]) == pytest.approx(0)
    assert hellinger([1, 0], [0, 1]) == pytest.approx(1)
    assert hellinger([3, 7], [7, 3]) == hellinger([7, 3], [3, 7])


def test_empty_slots_do_not_become_gap_observations():
    state, valid, dimensions, maps, _ = _behavior_traffic()
    valid[:, 1] = False
    _, leader, gap, _, _ = neighbors(state, valid, dimensions[0], maps[0, :, 0, 1])
    assert leader[0, 1] == -1
    assert leader[0, 0] == -1
    assert leader[0, 2] == 0
    assert gap[0, 2] == pytest.approx(55.2, abs=1e-4)


def test_shared_motion_operator_preserves_positions_and_quadratic_dynamics():
    state, *_ = _behavior_traffic()
    states = np.repeat(state[:, None], 150, axis=1)
    time = np.arange(150) * 0.04
    states[..., 0] += (25 * time + 0.5 * 0.3 * time**2)[None, :, None]
    derived = diagnostic_states(states, 25)
    np.testing.assert_array_equal(derived[..., :2], states[..., :2])
    np.testing.assert_allclose(derived[0, :, 0, 2], 25 + 0.3 * time, atol=1e-3)
    np.testing.assert_allclose(derived[0, :, 0, 4], 0.3, atol=2e-3)


def test_overflow_and_negative_gap_are_not_silently_dropped():
    state, valid, dimensions, _maps, _map_valid = _behavior_traffic()
    state[0, 2, 0] = -1
    states = np.repeat(state[:, None], 150, axis=1)
    time = np.arange(150) * 0.04
    states[..., 0] += (70 * time + 0.5 * 5 * time**2)[None, :, None]
    states[..., 2] = (70 + 5 * time)[None, :, None]
    states[..., 4] = 5
    cohort = {
        "bounds": np.array([-200, 800]),
        "dimensions": dimensions[0],
        "lane_centers": np.array([-3.6, 0, 3.6]),
        "lane_widths": np.full(3, 3.6),
    }
    hist, exposure = traffic_statistics(
        states, np.repeat(valid[:, None], 150, axis=1), cohort
    )
    assert hist["speed"].sum() > 0
    assert hist["speed"][..., -1].sum() == hist["speed"].sum()
    assert hist["acceleration"][..., -1].sum() == hist["acceleration"].sum()
    assert hist["gap"][..., 0].sum() > 0
    assert exposure[..., 0].sum() > exposure[..., 5].sum()


def test_vehicle_render_preserves_physical_dimensions_and_heading():
    states = np.array([[10, 4, 30, 0, 0, 0], [20, 8, 0, 30, 0, 0]], float)
    dimensions = np.array([[5, 2], [12, 2.5]])
    polygons = vehicle_polygons(states, dimensions)
    np.testing.assert_allclose(polygons.mean(1), states[:, :2])
    np.testing.assert_allclose(
        np.linalg.norm(polygons[:, 1] - polygons[:, 0], axis=1), dimensions[:, 0]
    )
    np.testing.assert_allclose(
        np.linalg.norm(polygons[:, 2] - polygons[:, 1], axis=1), dimensions[:, 1]
    )
    np.testing.assert_allclose(polygons[1, 1] - polygons[1, 0], [0, 12], atol=1e-12)


# --- test_traffic_validation ---

def cohort():
    ticks, actors = 51, 3
    states = np.zeros((ticks, actors, 6), np.float32)
    states[..., 2] = 25
    states[:, :, 0] = np.asarray([-20, 30, -100]) + np.arange(ticks)[:, None]
    states[:, 2, 1] = 4
    entry_history = np.repeat(states[0, :, None], 25, axis=1)
    entry_history[..., 0] -= np.arange(25, 0, -1)[None] * 0.04 * entry_history[..., 2]
    return {
        "states": states,
        "valid": np.ones((ticks, actors), bool),
        "recording_id": np.asarray(4),
        "direction": np.asarray(2),
        "vehicle_ids": np.array([11, 12, 13]),
        "dimensions": np.tile([4.8, 1.8], (actors, 1)).astype(np.float32),
        "entry_ticks": np.array([0, 0, 10]),
        "entry_states": states[0].copy(),
        "entry_history": entry_history,
        "entry_history_valid": np.ones((actors, 25), bool),
        "lane_centers": np.array([-4, 0, 4], np.float32),
        "lane_widths": np.ones(3, np.float32) * 4,
        "bounds": np.array([-150, 500]),
    }


def test_neighbors_resolve_physical_leaders_and_ignore_inactive_actors():
    road = cohort()
    states = road["states"][0:1]
    present = np.array([[True, False, True]])
    _, leader, gap, _, _ = neighbors(
        states, present, road["dimensions"], road["lane_centers"]
    )
    assert leader[0, 0] == -1 and gap[0, 0] == 1e6


def test_packed_driver_equation_uses_the_focal_actor_and_real_sizes():
    road = cohort()
    inputs = packed_candidates(
        road["states"][0:1],
        road["valid"][0:1],
        road["dimensions"],
        road["lane_centers"],
        road["lane_widths"],
        np.tile([32, 2, 1.2, 1, 2], (1, 3, 1)),
    )
    current, present, sizes, theta, relation = inputs
    decision = evaluate_mobil_candidates(
        current, present, theta, relation, vehicle_lengths_m=sizes[..., 0]
    )
    assert current.shape == (3, 7, 6)
    np.testing.assert_array_equal(current[:, 1].numpy(), road["states"][0])
    assert decision.incentive_mps2.shape == (3, 6, 2)


def test_continuous_driver_probe_never_reads_interior_ground_truth():
    torch.set_num_threads(1)
    road = cohort()
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    mobil = {"politeness": 0, "bias": -4, "slope": 0.02}
    baseline, active, metadata = simulate_road(road, population, mobil, repeats=2)
    changed = {**road, "states": road["states"] + 1000}
    replay, replay_active, _ = simulate_road(changed, population, mobil, repeats=2)
    np.testing.assert_array_equal(baseline, replay)
    np.testing.assert_array_equal(active, replay_active)
    assert not active[:, :10, 2].any() and active[:, 10, 2].all()
    assert metadata["backend"] == "highway_env.road.road.Road.step"
    assert all(run["road_step_calls"] == 50 for run in metadata["runs"])


def test_boundary_demand_queues_instead_of_spawning_on_a_vehicle(monkeypatch):
    road = cohort()
    road["entry_ticks"] = np.array([0, 1000, 1])
    road["entry_states"][:, :4] = np.array(
        [[0, 0, 0, 0], [100, 0, 0, 0], [0, 0, 25, 0]]
    )
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    calls = []
    road_class = _highway_classes()[1]
    original = road_class.step

    def checked_step(self, dt):
        calls.append(len(self.vehicles))
        original(self, dt)

    monkeypatch.setattr(road_class, "step", checked_step)
    _, active, metadata = simulate_road(
        road, population, {"politeness": 0, "bias": -20, "slope": 0}, repeats=1
    )
    assert len(calls) == 50
    assert not active[0, :10, 2].any()
    assert metadata["runs"][0]["entry_wait_seconds"][2] > 0.2
    assert metadata["runs"][0]["queue_vehicles"].max() >= 1


def test_causal_ongoing_lane_change_continues_toward_the_next_center():
    state = np.array([0, 1.2, 25, 0.6, 0, 0], np.float32)
    history = np.repeat(state[None], 25, 0)
    history[:, 1] = state[1] - np.arange(25, 0, -1) * 0.04 * state[3]
    valid = np.ones(25, bool)
    target, moving, crossing = entry_lane_intent(
        state, history, valid, np.array([0, 4])
    )
    assert target == 4 and moving and crossing
    mirrored = state.copy()
    mirrored[[1, 3]] *= -1
    mirrored_history = history.copy()
    mirrored_history[:, [1, 3]] *= -1
    target, moving, crossing = entry_lane_intent(
        mirrored, mirrored_history, valid, np.array([-4, 0])
    )
    assert target == -4 and moving and crossing


def test_initial_ongoing_maneuver_uses_history_without_future_reading():
    road = cohort()
    road["entry_ticks"] = np.array([0, 1000, 1000])
    entry = road["entry_states"][0]
    entry[:] = [0, 1.2, 25, 0.6, 0, 0]
    history = np.repeat(entry[None], 25, 0)
    history[:, 0] -= np.arange(25, 0, -1) * 0.04 * 25
    history[:, 1] -= np.arange(25, 0, -1) * 0.04 * 0.6
    road["entry_history"][0] = history
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    mobil = {"politeness": 0, "bias": -20, "slope": 0}
    trajectory, present, _ = simulate_road(road, population, mobil, repeats=1)
    changed = {**road, "states": road["states"] + 1000}
    replay, active, _ = simulate_road(changed, population, mobil, repeats=1)
    np.testing.assert_array_equal(trajectory, replay)
    np.testing.assert_array_equal(present, active)
    assert trajectory[0, -1, 0, 1] > 2.0


def test_arrival_at_a_lane_center_does_not_start_a_second_change():
    state = np.array([0, 4.04, 25, 0.3, 0, 0], np.float32)
    history = np.repeat(state[None], 25, 0)
    history[:, 1] -= np.arange(25, 0, -1) * 0.04 * 0.3
    target, moving, crossing = entry_lane_intent(
        state, history, np.ones(25, bool), np.array([0, 4, 8])
    )
    assert target == 4 and moving and not crossing


def test_intersecting_vehicles_are_retained_and_observable():
    states = np.zeros((1, 2, 6))
    states[..., 2] = 25
    states[0, 1, 0] = 3
    sizes = np.tile([4.8, 1.8], (2, 1))
    contacts = rectangular_contacts(states, np.ones((1, 2), bool), sizes)
    assert contacts[0, 0, 1] and contacts[0, 1, 0]
    assert not contacts[0, 0, 0]


def test_statistics_expose_all_vehicles_and_filter_only_derivative_boundaries():
    road = cohort()
    hist, exposure = traffic_statistics(road["states"], road["valid"], road)
    assert exposure[..., 0].sum() == 6
    assert 0 < exposure[..., 5].sum() < exposure[..., 0].sum()
    np.testing.assert_allclose(hist["speed"].sum(), exposure[..., 5].sum() / 0.2)


def test_completion_in_last_partial_sampling_interval_is_counted():
    road = cohort()
    complete = np.zeros((1, *road["valid"].shape), bool)
    complete[0, -1, 0] = True
    _, exposure = traffic_statistics(
        road["states"], road["valid"], road, completed_changes=complete
    )
    assert exposure[..., 2].sum() == 1


def _assert_balanced_decisions(counts):
    assert counts["eligible_steps"] == sum(
        counts[name]
        for name in ("keep_choice_steps", "lower_choice_steps", "higher_choice_steps")
    )
    assert counts["requested_changes"] == sum(
        counts[name]
        for name in ("path_rejected", "reservation_rejected", "started_changes")
    )


def test_physical_vehicle_randomness_survives_actor_reordering_and_counters_balance():
    torch.set_num_threads(1)
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    states, valid, metadata = simulate_road(
        cohort(),
        population,
        {"politeness": 0, "bias": -20, "slope": 0},
        repeats=2,
        seed=20261201,
    )
    road = cohort()
    order = np.array([2, 0, 1])
    for field in (
        "dimensions",
        "vehicle_ids",
        "entry_ticks",
        "entry_states",
        "entry_history",
        "entry_history_valid",
    ):
        road[field] = road[field][order]
    road["states"] = road["states"][:, order]
    road["valid"] = road["valid"][:, order]
    replay, present, _ = simulate_road(
        road,
        population,
        {"politeness": 0, "bias": -20, "slope": 0},
        repeats=2,
        seed=20261201,
    )
    np.testing.assert_array_equal(replay, states[:, :, order])
    np.testing.assert_array_equal(present, valid[:, :, order])
    for run in metadata["runs"]:
        counts = run["lane_decision"]
        _assert_balanced_decisions(counts)
        assert counts["eligible_steps"] == 140
        assert counts["keep_choice_steps"] == 140


def test_no_target_lane_has_its_own_denominator():
    road = cohort()
    road["lane_centers"] = np.array([0], np.float32)
    road["lane_widths"] = np.array([4], np.float32)
    road["entry_states"][:, 1] = 0
    road["entry_history"][:, :, 1] = 0
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    _, _, metadata = simulate_road(
        road, population, {"politeness": 0, "bias": -4, "slope": 0.02}, repeats=1
    )
    counts = metadata["runs"][0]["lane_decision"]
    _assert_balanced_decisions(counts)
    assert counts["eligible_steps"] == 0
    assert counts["no_available_target_steps"] == 140


def _request_available_lane(probability, uniform, dt):
    return torch.where(
        probability[:, 1] > 0, -1, torch.where(probability[:, 2] > 0, 1, 0)
    )


def test_path_and_reservation_rejections_balance_actual_requests(monkeypatch):
    monkeypatch.setattr(traffic, "sample_lane_choice", _request_available_lane)
    original = LearnedLaneTrajectory.safe_plan

    def rejected_path(self, *args):
        planned, clear = original(self, *args)
        return planned, torch.zeros_like(clear)

    monkeypatch.setattr(LearnedLaneTrajectory, "safe_plan", rejected_path)
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    mobil = {"politeness": 0, "bias": -4, "slope": 0.02}
    _, _, metadata = simulate_road(cohort(), population, mobil, repeats=1)
    counts = metadata["runs"][0]["lane_decision"]
    _assert_balanced_decisions(counts)
    assert counts["path_rejected"] == counts["requested_changes"] > 0
    assert counts["started_changes"] == 0

    def cleared_path(self, *args):
        planned, clear = original(self, *args)
        return planned, torch.ones_like(clear)

    monkeypatch.setattr(LearnedLaneTrajectory, "safe_plan", cleared_path)
    road = cohort()
    road["entry_states"][1, 0] = -12
    _, _, metadata = simulate_road(road, population, mobil, repeats=1)
    counts = metadata["runs"][0]["lane_decision"]
    _assert_balanced_decisions(counts)
    assert counts["reservation_rejected"] > 0
    assert counts["started_changes"] > 0


def test_initial_continuation_is_retained_when_actor_exits_before_completion():
    road = cohort()
    road["entry_ticks"] = np.array([0, 1000, 1000])
    road["bounds"][1] = 10
    entry = road["entry_states"][0]
    entry[:] = [0, 1.2, 25, 0.6, 0, 0]
    history = np.repeat(entry[None], 25, 0)
    history[:, 0] -= np.arange(25, 0, -1) * 0.04 * 25
    history[:, 1] -= np.arange(25, 0, -1) * 0.04 * 0.6
    road["entry_history"][0] = history
    population = {"log_mean": np.log([32, 2, 1.2, 1, 2]), "log_cov": np.eye(5) * 0.01}
    _, _, metadata = simulate_road(
        road, population, {"politeness": 0, "bias": -20, "slope": 0}, repeats=1
    )
    counts = metadata["runs"][0]["lane_decision"]
    _assert_balanced_decisions(counts)
    assert counts["initial_continuations"] == 1
    assert counts["unfinished_on_exit"] == 1
    assert counts["unfinished_at_end"] == 0
