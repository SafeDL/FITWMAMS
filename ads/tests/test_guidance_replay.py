"""Check one-decision CaRL handback, spatial correspondence, and strength ablation."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD import guidance_replay as study
from ads.comparison.highD import search_avoidability


@pytest.fixture(scope="module")
def data():
    table = pd.read_csv(study.CSV)
    study.validate(table)
    return table


def test_original_and_replay_start_identically(data):
    index, _, _, _, (base, _) = search_avoidability.paired_case()
    assert index == 291
    original = data[data.strength.eq(0)]
    np.testing.assert_allclose(original.clearance_m, base.gap, atol=1e-10)
    assert not original.guided.any()
    for weight, part in data.groupby("strength"):
        np.testing.assert_array_equal(part.ego_x_m[:66], original.ego_x_m[:66])
        np.testing.assert_array_equal(part.ego_y_m[:66], original.ego_y_m[:66])
        if weight:
            assert part[part.guided].frame.tolist() == [65, 66, 67, 68, 69]
            assert part.time_s.iloc[70] == 2.8
            assert part.command_mps2.iloc[65] < original.command_mps2.iloc[65]


def test_guide_weights_and_clearances(data):
    groups = data.groupby("strength")
    assert groups.outcome.first().to_list() == [
        "collision",
        "collision",
        "safe",
        "safe",
    ]
    np.testing.assert_allclose(groups.time_s.max(), [5.36, 5.48, 5.96, 5.96])
    assert groups.selected.all().to_list() == [False, False, True, False]
    chosen = data[data.selected]
    assert chosen.time_s.iloc[-1] - chosen.time_s.iloc[70] == pytest.approx(3.16)
    np.testing.assert_allclose(
        groups.clearance_m.min(), [0, 0, 0.21061527, 0.01258385], atol=1e-6
    )
    assert chosen.loc[chosen.clearance_m.idxmin(), "time_s"] == 5.44
    np.testing.assert_allclose(
        data[data.frame.eq(65)].command_mps2,
        [-1.9591765, -2.009766, -2.0603557, -2.161535],
        atol=1e-5,
    )


@pytest.mark.parametrize("column,value", [("guided", True), ("clearance_m", 1.0)])
def test_invalid_handback_or_clearance_rejected(data, column, value):
    wrong = data.copy()
    wrong.loc[wrong.selected & wrong.frame.eq(70), column] = value
    with pytest.raises(AssertionError):
        study.validate(wrong)
