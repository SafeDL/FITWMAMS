"""Independently verify actor identity, control timing and cohort denominators."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hierarchical_world_model.comparison.plot_selective_response import OUTPUT
from hierarchical_world_model.comparison.selective_response import (
    CSV,
    controls,
    measure,
)


def test_same_start_and_selective_handovers():
    data = pd.read_csv(CSV)
    t, states, starts, _, _ = measure(data)
    np.testing.assert_allclose(t, np.arange(75) * 0.04)
    assert data.window.unique().tolist() == ["nat_11_000480_003920"]
    assert starts == {
        "neutral": {},
        "braking": {2: (6, "conflict")},
        "cut_in": {2: (25, "release")},
        "acceleration": {1: (7, "conflict"), 2: (12, "following")},
    }
    assert data[data.scene_first_contact].frame.unique().tolist() == [99]
    for branch, trace in states.items():
        for vehicle in range(1, 5):
            event = starts[branch].get(vehicle)
            stop = event[0] + 1 if event else len(t)
            np.testing.assert_array_equal(
                trace[:stop, vehicle], states["neutral"][:stop, vehicle]
            )
            if event:
                assert not np.array_equal(
                    trace[stop:, vehicle], states["neutral"][stop:, vehicle]
                )
    assert abs(states["cut_in"][50, 0, 1] + 3.8) < 0.06


@pytest.mark.parametrize(
    "field, value", [("x_m", 0), ("time_from_onset_s", 0), ("autonomous", True)]
)
def test_corrupt_pairing_fails(field, value):
    data = pd.read_csv(CSV)
    row = (data.action == "braking") & (data.slot == 2) & (data.frame == 20)
    data.loc[row, field] = value
    with pytest.raises(AssertionError):
        measure(data)


def test_margin_and_spatial_controls_are_distinct():
    pairs, windows = controls()
    assert "highD" not in windows.index
    np.testing.assert_array_equal(pairs, [[4608, 0], [7240, 5], [540, 106], [268, 18]])
    np.testing.assert_array_equal(windows, [[804, 2, 9], [1130, 1, 38], [218, 0, 2]])


def test_double_column_png():
    with Image.open(OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
