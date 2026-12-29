"""Independent evidence checks for the highD matched replay and archived ADE panels."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from hierarchical_world_model.comparison import factual_preservation as evidence
from hierarchical_world_model.comparison.plot_factual_preservation import OUTPUT


@pytest.fixture(scope="module")
def windows():
    return evidence.paired_windows()


def test_factual_denominators_and_ade(windows):
    assert len(windows) == windows.index.nunique() == 9841
    np.testing.assert_allclose(
        windows[["tracking", "autonomous", "neutral"]].mean(),
        [0.04303855649, 1.76180451884, 0.04309047812],
        atol=1e-9,
    )
    different = windows.tracking.ne(windows.neutral)
    assert different.sum() == 5 and windows.switches.sum() == 6
    assert different.equals(windows.switches.gt(0))
    tail = windows[windows["tail"]]
    assert len(tail) == 330 and tail.switches.sum() == 0
    np.testing.assert_array_equal(tail.tracking, tail.neutral)


def test_five_car_case_and_exogenous_controls(windows):
    key, _ = evidence.example(windows)
    assert key == "nat_11_000497_004059"
    table = pd.read_csv(evidence.REPLAY)
    states, metrics, size, _, peak = evidence.measure(windows, table)
    idx = windows.at[key, "cache_index"]
    raw = evidence.cache("agent_states")[idx, 24:174][:, evidence.SLOTS]
    np.testing.assert_allclose(states["recorded"][:, :, :2], raw[:, :, :2], atol=1e-5)
    with np.load(evidence.EVT / "natural_risk_traces.npz") as bank:
        np.testing.assert_allclose(
            metrics["recorded"].score, bank["risk_trace"][idx], atol=2e-6
        )
    assert peak == 121
    assert [metrics[k].instant.idxmax() for k in evidence.MODES] == [121, 149, 12, 149]
    gaps = [
        poses[peak, 1, 0] - poses[peak, 0, 0] - size[:2, 0].sum() / 2
        for poses in states.values()
    ]
    np.testing.assert_allclose(gaps, [7.03, 7.32, 15.60, 7.32], atol=0.005)
    np.testing.assert_allclose(
        [metrics[k].score.iloc[-1] for k in evidence.MODES],
        [0.848, 0.828, 0.557, 0.828],
        atol=0.0005,
    )
    # The supplemental zero-latent example has its own trajectory. Keep the original ADE.
    assert not np.isclose(
        metrics["neutral"].error_m.iloc[1:].mean(), windows.at[key, "neutral"]
    )


def test_inconsistent_time_axis_is_rejected(windows):
    table = pd.read_csv(evidence.REPLAY)
    table.loc[1, "time_s"] = 0.0
    with pytest.raises(AssertionError):
        evidence.measure(windows, table)


def test_export_uses_double_column_width():
    with Image.open(OUTPUT) as image:
        assert image.width == 2148
        np.testing.assert_allclose(image.info["dpi"], 300, atol=0.1)
