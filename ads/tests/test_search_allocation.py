"""Check highD conditional proposal tables against the frozen attempt logs."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD import search_allocation as study


@pytest.mark.parametrize(
    "planner,n_progress,n_terminal,n_distinct",
    [("carl", 329, 559, 335), ("diffusion_planner", 96, 802, 660)],
)
def test_conditional_operator_history(planner, n_progress, n_terminal, n_distinct):
    data = study.attempts(planner)
    table = pd.read_csv(study.CSV)
    probs = table[table.planner == planner].copy()
    study.validate(probs, data)
    assert probs.phase.value_counts().to_dict() == {
        "progress": n_progress,
        "terminal": n_terminal,
    }
    assert data.new_failure.sum() == n_distinct
    for _, part in probs.groupby("phase"):
        np.testing.assert_allclose(
            part.iloc[0][list(study.CHOICES)].astype(float), [0.1] * 8 + [0.2]
        )
    np.testing.assert_array_equal(
        data.intake_at, data.physical_steps.cumsum() - data.physical_steps
    )
    probs.loc[probs.index[2], "joint"] = 0.19
    with pytest.raises(AssertionError):
        study.validate(probs, data)


def test_driver_latent_repeats_parent_outcomes_on_carl():
    data = study.attempts("carl")
    failed = data[data.operator.eq("driver_latent") & data.F]
    assert len(failed) == 23 and not failed.new_failure.any()
    np.testing.assert_array_equal(
        failed.outcome_sha256, data.loc[failed.parent_attempt, "outcome_sha256"]
    )


@pytest.mark.parametrize(
    "planner,steps,raw,new,driver_steps,probability",
    [
        ("carl", 382776, 397, 330, 11043, 2.365621),
        ("diffusion_planner", 382240, 655, 655, 43709, 11.026980),
    ],
)
def test_operator_totals_and_feedback(
    planner, steps, raw, new, driver_steps, probability
):
    data = study.attempts(planner)
    table = pd.read_csv(study.CSV)
    probs = table[table.planner == planner]
    heat, totals = study.summarize(probs, data)
    assert heat.iloc[:, 0].isna().all()
    np.testing.assert_allclose(heat.dropna(axis=1).sum(), 100)
    assert totals.physical_steps.sum() == steps
    assert totals.F.sum() == raw and totals.new_failure.sum() == new
    assert totals.repeat.sum() == raw - new
    trace, paid = study.terminal_feedback(probs, data)
    assert trace.probability.iloc[0] == pytest.approx(10)
    assert trace.probability.iloc[-1] == pytest.approx(probability)
    assert paid.cumulative.iloc[-1] == driver_steps
    assert paid.finished.is_monotonic_increasing and paid.finished.max() <= study.BUDGET
    before = trace.intake_at < paid.finished.iloc[0]
    np.testing.assert_allclose(trace.smoothed[before], study.PER / 149)
    stop = trace.intake_at.iloc[-1]
    prior = data[
        data.phase.eq("terminal")
        & data.operator.eq(study.DRIVER)
        & (data.intake_at + data.physical_steps <= stop)
    ].tail(32)
    expected = (
        study.PER * (1 + prior.new_failure.sum()) / (149 + prior.physical_steps.sum())
    )
    assert trace.smoothed.iloc[-1] == pytest.approx(expected)
