"""Check the C3 physical clock, repeat accounting and censored replays."""

import pandas as pd
import pytest

from ads.comparison.highD import search_efficiency as study


@pytest.fixture(scope="module")
def frame():
    data = pd.read_csv(study.CSV, dtype={"q_at": "Int64"})
    study.validate(data)
    return data


@pytest.mark.parametrize(
    "planner,raw,repeat,unverified,verified",
    [
        ("carl", [10, 25, 412, 402], [0, 0, 148, 67], [0, 1, 0, 0], [10, 24, 263, 335]),
        (
            "diffusion_planner",
            [26, 41, 714, 660],
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [25, 40, 713, 660],
        ),
    ],
)
def test_failure_composition(frame, planner, raw, repeat, unverified, verified):
    part = frame[frame.planner.eq(planner)]
    counts = pd.crosstab(part.method, part.outcome).reindex(
        index=study.METHODS,
        columns=["verified", "repeat", "unverified", "censored"],
        fill_value=0,
    )
    assert counts.sum(axis=1).tolist() == raw
    assert counts["repeat"].tolist() == repeat
    assert counts["verified"].tolist() == verified
    assert counts["unverified"].tolist() == unverified
    assert counts["censored"].tolist() == [0, 0, 1, 0]


def test_count_on_verification_not_detection(frame):
    part = frame[(frame.planner == "carl") & (frame.method == "cem")]
    assert part.f_at.le(150000).sum() == 119
    assert (part.f_at.le(150000) & part.outcome.ne("repeat")).sum() == 82
    assert (part.q_at.le(150000) & part.outcome.eq("verified")).sum() == 81
    bad = frame.copy()
    bad.loc[frame.outcome.eq("verified"), "q_at"] = frame.f_at
    with pytest.raises(AssertionError):
        study.validate(bad)


def test_events_follow_execution_order():
    trial = pd.DataFrame(
        {
            "attempt": [0, 1, 2, 3, 4],
            "F": [True, True, False, True, True],
            "f_at": [160, 80, None, 200, 300],
            "q_at": [180, 100, None, None, None],
            "Q": [True, True, False, False, False],
            "new_failure": [False, True, False, True, True],
            "censored_stage": [None, None, None, None, "witness"],
        }
    )
    result = study.events(trial)
    assert result.attempt.tolist() == [1, 0, 3, 4]
    assert result.outcome.tolist() == ["verified", "repeat", "unverified", "censored"]
