"""Fixed RSS values, role identity, temporal onset and finite-history limits."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from ads.common.rss import (
    DEFAULTS,
    audit,
    mu_lateral_velocity,
    pair_state,
    safe_lateral_distance,
    safe_longitudinal_distance,
)


def states(frames=70):
    s = np.zeros((frames, 7, 6), np.float64)
    s[:, :2, 2] = 20
    valid = np.zeros(7, bool)
    valid[:2] = True
    return s, valid, np.tile([4.8, 1.8], (7, 1))


def test_nine_documented_defaults_are_fixed():
    assert list(asdict(DEFAULTS).values()) == [
        1.0,
        2.0,
        3.5,
        4.0,
        8.0,
        3.0,
        0.8,
        0.2,
        0.1,
    ]


def test_stated_braking_closed_form_and_identity_asymmetry():
    assert safe_longitudinal_distance(20, 20, 0) == 65.78125
    assert safe_longitudinal_distance(20, 20, 1) == 113.125
    assert safe_longitudinal_distance(0, 100, 0) == 0
    assert safe_lateral_distance(0, 0, 0, 1) == pytest.approx(0.725)
    assert safe_lateral_distance(0, 0, 1, 2) == pytest.approx(1.1)
    assert safe_lateral_distance(1, -1, 0, 1) == 0.1


def test_longitudinal_distance_agrees_with_integrated_speed_profiles():
    # Independent numerical integration checks units, response identity and
    # braking signs rather than reusing the closed-form implementation.
    rng = np.random.default_rng(20260926)
    for actor in (0, 1):
        rho = 1 if actor == 0 else 2
        for rear, front in rng.uniform(0, 45, (12, 2)):
            step = 0.0005
            stop = rho + (rear + 3.5 * rho) / 4
            t = np.arange(0, max(stop, front / 8) + step, step)
            rear_v = np.where(
                t < rho, rear + 3.5 * t, np.maximum(0, rear + 3.5 * rho - 4 * (t - rho))
            )
            front_v = np.maximum(0, front - 8 * t)
            expected = max(0, float(np.trapz(rear_v - front_v, t)))
            assert safe_longitudinal_distance(rear, front, actor) == pytest.approx(
                expected, abs=0.001
            )


def test_safe_distance_equality_is_unsafe_like_intel_reference():
    s, _, dims = states(1)
    dims[:, 0] = 4.0
    s[0, 1, 0] = 65.78125 + 4.0
    r = pair_state(s[0], dims, 0, 1)
    assert r["longitudinal_gap_m"] == 65.78125
    assert not r["longitudinal_safe"]
    assert r["dangerous"]


@pytest.mark.parametrize("follower", [0, 1])
def test_response_deadline_uses_actor_identity_not_argument_or_front_order(follower):
    s, valid, dims = states()
    leader = 1 - follower
    s[0, leader, 0] = 1000
    s[1:, leader, 0] = 25
    result = audit(s, valid, dims)
    episode = result["pairs"][0]["episodes"][0]
    assert not episode["left_censored"]
    assert episode["longitudinal_required"]
    assert not episode["lateral_required"]
    deadline = 1.04 if follower == 0 else 2.04
    assert episode["response_deadlines_s"][str(follower)] == deadline
    checks = [x for x in result["response_checks"] if x["actor"] == follower]
    assert all(not x["violation"] for x in checks if not x["after_response"])
    assert all(x["violation"] for x in checks if x["after_response"])
    assert min(
        x["interval_start_s"] for x in checks if x["violation"]
    ) == pytest.approx(deadline)
    json.dumps(result, allow_nan=False)


def test_cold_danger_has_actions_but_no_fabricated_history_or_blame():
    s, valid, dims = states()
    s[:, 1, 0] = 25
    result = audit(s, valid, dims)
    assert result["summary"]["left_censored_episodes"] == 1
    assert result["summary"]["graded_response_intervals"] == 0
    assert result["pairs"][0]["episodes"][0]["response_deadlines_s"] is None
    assert result["pairs"][0]["samples"][0]["observed_accelerations_mps2"]
    assert not result["collision_responsibility_assigned"]


def test_laterally_entered_danger_requires_lateral_not_longitudinal_response():
    s, valid, dims = states()
    s[:, 1, 0] = 10  # longitudinally unsafe throughout
    s[0, 1, 1] = 10
    s[1:, 1, 1] = 2
    result = audit(s, valid, dims)
    episode = result["pairs"][0]["episodes"][0]
    assert episode["lateral_required"] and not episode["longitudinal_required"]
    assert {c["axis"] for c in result["response_checks"]} == {"lateral"}
    assert result["summary"]["censored_mu_response_intervals"] >= 1
    assert result["summary"]["response_violations"] == 0


def test_stop_does_not_require_negative_acceleration_after_velocity_is_zero():
    s, valid, dims = states()
    s[0, 1, 0], s[1:, 1, 0] = 1000, 25
    s[27:, 0, 2] = 0
    result = audit(s, valid, dims)
    checks = [
        c for c in result["response_checks"] if c["actor"] == 0 and c["after_response"]
    ]
    assert checks and not any(c["violation"] for c in checks)


def test_mu_velocity_distinguishes_return_exit_and_finite_future_censoring():
    values, status = mu_lateral_velocity([0, 0.02, -0.01, -0.02])
    assert values[0] == 0 and status[0] == "observed_return"
    values, status = mu_lateral_velocity(np.arange(10) * 0.04)
    assert values[0] == pytest.approx(1.0)
    assert status[0] == "observed_margin_exit"
    assert values[-1] is None
    values, status = mu_lateral_velocity([0, 0.001, 0.002])
    assert values[0] is None and status[0] == "finite_future_censored"


def test_opposite_direction_is_unknown_not_reported_compliant():
    s, valid, dims = states()
    s[:, 1, 2] = -10
    result = audit(s, valid, dims)
    assert not result["response_checks"]
    assert all(not x["applicable"] for x in result["pairs"][0]["samples"])
