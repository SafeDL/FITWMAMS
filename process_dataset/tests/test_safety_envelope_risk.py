from __future__ import annotations

from dataclasses import replace

import numpy as np

from process_dataset.src.safety_envelope_risk import (
    SEI_COMPONENT_NAMES,
    SafetyEnvelopeRiskOptions,
    oriented_box_gap,
    pairwise_safety_envelope_intrusion,
)


def _pair(*, other_x: float, other_y: float, other_vx: float, other_vy: float):
    zero = np.zeros(1, dtype=np.float32)
    return pairwise_safety_envelope_intrusion(
        ego_x=zero,
        ego_y=zero,
        ego_vx=np.asarray([25.0], dtype=np.float32),
        ego_vy=zero,
        ego_ax=zero,
        ego_ay=zero,
        other_x=np.asarray([other_x], dtype=np.float32),
        other_y=np.asarray([other_y], dtype=np.float32),
        other_vx=np.asarray([other_vx], dtype=np.float32),
        other_vy=np.asarray([other_vy], dtype=np.float32),
        other_ax=zero,
        other_ay=zero,
        ego_length=4.8,
        ego_width=1.8,
        other_length=4.8,
        other_width=1.8,
        valid=np.ones(1, dtype=bool),
        options=SafetyEnvelopeRiskOptions(),
    )


def test_longitudinal_closing_creates_longitudinal_risk() -> None:
    score, components = _pair(other_x=18.0, other_y=0.0, other_vx=10.0, other_vy=0.0)
    index = SEI_COMPONENT_NAMES.index("sei_longitudinal_deficit")
    assert score[0] > 0.0
    assert components[0, index] > 0.0


def test_lateral_closing_creates_lateral_risk() -> None:
    score, components = _pair(other_x=0.0, other_y=4.0, other_vx=25.0, other_vy=-2.0)
    index = SEI_COMPONENT_NAMES.index("sei_lateral_deficit")
    assert score[0] > 0.0
    assert components[0, index] > 0.0


def test_larger_vehicle_dimensions_raise_intrusion() -> None:
    zero = np.zeros(1, dtype=np.float32)
    common = {
        "ego_x": zero,
        "ego_y": zero,
        "ego_vx": np.asarray([25.0], dtype=np.float32),
        "ego_vy": zero,
        "ego_ax": zero,
        "ego_ay": zero,
        "other_x": np.asarray([25.0], dtype=np.float32),
        "other_y": zero,
        "other_vx": np.asarray([25.0], dtype=np.float32),
        "other_vy": zero,
        "other_ax": zero,
        "other_ay": zero,
        "ego_length": 4.8,
        "ego_width": 1.8,
        "other_width": 1.8,
        "valid": np.ones(1, dtype=bool),
        "options": SafetyEnvelopeRiskOptions(),
    }
    car, _ = pairwise_safety_envelope_intrusion(**common, other_length=4.8)
    truck, _ = pairwise_safety_envelope_intrusion(**common, other_length=16.0)
    assert truck[0] > car[0]


def test_parallel_oriented_risk_is_exactly_the_frozen_formula() -> None:
    rng = np.random.default_rng(927)
    n = 320
    arrays = {name: rng.normal(size=n) for name in (
        "ego_x", "ego_y", "ego_vx", "ego_vy", "ego_ax", "ego_ay",
        "other_x", "other_y", "other_vx", "other_vy", "other_ax", "other_ay",
    )}
    options = replace(SafetyEnvelopeRiskOptions(), prediction_use_acceleration=True)
    sizes = {"ego_length": 4.6, "ego_width": 1.9, "other_length": 6.2, "other_width": 2.25}
    valid = rng.uniform(size=n) > .15
    args = dict(**arrays, **sizes, valid=valid, options=options)
    baseline = pairwise_safety_envelope_intrusion(**args)
    same = pairwise_safety_envelope_intrusion(**args, ego_yaw=np.zeros(n), other_yaw=np.zeros(n))
    for old, new in zip(baseline, same):
        np.testing.assert_array_equal(old, new)

    yaw = .81
    for actor in ("ego", "other"):
        for x, y in (("x", "y"), ("vx", "vy"), ("ax", "ay")):
            i, j = f"{actor}_{x}", f"{actor}_{y}"
            args[i], args[j] = np.cos(yaw) * args[i] - np.sin(yaw) * args[j], np.sin(yaw) * args[i] + np.cos(yaw) * args[j]
    turned = pairwise_safety_envelope_intrusion(**args, ego_yaw=yaw, other_yaw=yaw)
    for old, new in zip(baseline, turned):
        np.testing.assert_allclose(old, new, atol=1e-8)


def test_sat_tests_the_neighbor_axes_as_well_as_ego_axes() -> None:
    ego = np.array([0., 0., 0.])
    size = np.array([4., 2.])
    other = np.array([[3.6, 2.5, -.5], [2.6, 0., -.5]])
    gap = oriented_box_gap(ego, size, other, size)
    assert gap[0] > 0
    assert gap[1] < 0
