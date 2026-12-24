import numpy as np
import pytest

from hierarchical_world_model.src.paired_feasibility import CONTROLS, Rule, decide


def test_short_circuit_order_and_original_conflict():
    calls = []

    def check(branch, offset, part):
        calls.append((branch, offset))
        return np.full(16, branch == 0)[part]

    result = decide(Rule(), check)
    assert result.trigger and not result.preexisting
    assert calls[0] == (1, (0.0, 0.0)) and calls[-1] == (0, (0.0, 0.0))
    assert calls == sorted(calls, key=lambda x: -x[0])
    result = decide(Rule(), lambda b, u, p: np.ones(16, bool)[p])
    assert not result.trigger and result.controls == 1
    result = decide(
        Rule(), lambda b, u, p: np.full(16, u[0] == 0.1)[p], diagnose=True, audit=True
    )
    assert result.preexisting and not result.infeasible_both
    result = decide(
        Rule(), lambda b, u, p: np.zeros(16, bool)[p], diagnose=True, audit=True
    )
    assert result.preexisting and result.infeasible_both


@pytest.mark.parametrize("branch", ["single", "paired"])
def test_lazy_equals_exhaustive_including_ties(branch):
    rng = np.random.default_rng(20260926)
    for votes in (1, 8, 15, 16):
        for delta in (0, 0.025, 0.05, 0.1):
            for _ in range(20):
                cube = rng.random((2, len(CONTROLS), 16)) < rng.uniform()
                decide(
                    Rule(votes, delta, branch=branch),
                    lambda b, u, p: cube[b, CONTROLS.index(u), p],
                    diagnose=True,
                    audit=True,
                )
