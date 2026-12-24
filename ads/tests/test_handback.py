from collections import Counter

import pytest

from ads.common.handback import HORIZON, Intervention, Result, Study, coarse

FRAMES = tuple(range(0, HORIZON, 5))


def test_local_success_without_full_teacher():
    calls = Counter()

    def run(spec):
        calls[spec] += 1
        success = spec.mode == "yield" and spec.count in (3, 4, 8)
        return Result(
            149 if success else 132,
            "safe" if success else "collision",
            -1 if spec.full else FRAMES[spec.start + spec.count],
            spec.strength**2 * spec.count,
            "same",
        )

    study = Study(FRAMES, 132, run).run()
    assert set(study.winners) == {"minimal", "fixed"}
    assert study.winners["minimal"][1].count == 3
    assert study.winners["minimal"][1].strength == 0.25
    assert not study.audit["first"] and not study.audit["last"]
    assert all(calls[k] == 1 + int(r["qualified"]) for k, r in study.records.items())
    assert study.cost == 132 + sum(
        r["steps"] + r["replay_steps"] for r in study.records.values()
    )


def test_return_requires_student_decision_and_reproducibility():
    invalid = Result(20, "safe", 20, 1.0, "early exit")
    for r in [
        invalid,
        Result(149, "safe", -1, 1.0, "missing"),
        Result(149, "safe", 10, 0.0, "unchanged"),
    ]:
        assert not r.eligible(Intervention(0, 1, "clear"))
    results = iter([Result(149, "safe", 5, 1.0, s) for s in ("a", "b")])
    with pytest.raises(ValueError, match="duplicate"):
        Study(FRAMES, 132, lambda _: next(results)).admit(
            Intervention(0, 1, "yield"), "coarse"
        )


def test_no_budget_no_label():
    study = Study(FRAMES, 132, None, 132 + 2 * HORIZON - 1).run()
    assert not study.winners and not study.records
    assert study.reason("minimal") == "budget_censored"


def test_native_boundaries_and_nonmonotonic_returns():
    frames = (0, 3, 5, 8, 10, 13)
    options = list(coarse(frames, 12))
    assert all(s.start == 0 and s.count < len(frames) for s in options)

    def run(s):
        safe = s.count in (0, 1)
        return Result(
            149 if safe else 12,
            "safe" if safe else "offroad",
            -1 if s.full else frames[s.start + s.count],
            1.0,
            "fixed",
        )

    study = Study(frames, 12, run).run()
    assert study.reason("fixed") == "post_handback_relapse"
    assert study.winners["minimal"][1].count == 1
