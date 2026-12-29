"""Check D2 supply membership, zero-gain accounting and highD curve denominators."""

import numpy as np
import pandas as pd
import pytest

from ads.comparison.highD import guidance_coverage as study


def test_complete_paths_and_three_run_totals():
    counts, _ = study.read()
    assert counts.sum(axis=1).to_dict() == {
        "carl": 1031,
        "diffusion_planner": 1605,
        "exiD": 575,
        "rounD": 840,
        "inD": 818,
    }
    assert counts.sum().to_dict() == {
        study.KEEP: 1898,
        study.ZERO: 2526,
        study.FAILED: 445,
    }
    assert (counts[study.ZERO] + counts[study.KEEP]).sum() == 4424
    assert counts.to_numpy().sum() == 4869
    data = pd.read_csv(study.CSV)
    one = data[(data.group == "carl") & (data.run == 0) & (data.attempt == 291)]
    assert one.outcome.item() == study.ZERO and one.gain.item() == 0


@pytest.mark.parametrize(
    "key,total,n,rank",
    [
        ("carl", 65.1621099427517, 348, 101),
        ("diffusion_planner", 50.78036009572757, 309, 76),
    ],
)
def test_ninety_percent_crossing_is_not_a_stopping_rule(key, total, n, rank):
    _, curves = study.read()
    increments = curves[key]
    assert len(increments) == n and np.all(increments > 0)
    assert increments.sum() == pytest.approx(total)
    assert increments[: rank - 1].sum() < 0.90 * total <= increments[:rank].sum()


def test_cannot_mix_unverified_and_zero_gain():
    data = pd.read_csv(study.CSV)
    data.loc[data.outcome.eq(study.FAILED), "gain"] = 0.0
    with pytest.raises(AssertionError):
        study.read(data)
