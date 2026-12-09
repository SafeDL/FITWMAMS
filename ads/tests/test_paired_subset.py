"""Risk chains retain qualified states when feasibility/threshold checks reject."""

import numpy as np
import pytest

from ads.search.paired_subset import RiskSubsetPopulation


def test_subset_levels_use_empirical_elites_and_qualified_rejection_states():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation(elite_fraction=0.5)
    scores = {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4, "below": 0.01, "higher": 0.9}
    for key in ("a", "b", "c", "d"):
        pop.observe(key, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    assert pop.threshold == pytest.approx(0.25)
    assert set(pop.current) == {"c", "d"}
    parent = pop.parent()
    pop.observe(None, chain=True, scores=scores, rng=rng)
    assert pop.next_population[-1] == parent
    parent = pop.parent()
    pop.observe("below", chain=True, scores=scores, rng=rng)
    assert pop.threshold >= 0.25
    assert "below" not in pop.current
    pop.observe("higher", chain=True, scores=scores, rng=rng)
    assert "higher" in pop.current
    assert set(pop.population) <= set(scores) - {"below"}


def test_single_particle_chain_keeps_accepted_new_state():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation()
    scores = {"a": 0.1, "b": 1.0}
    pop.observe("a", chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.observe("b", chain=True, scores=scores, rng=rng)
    assert pop.parent() == "b"
    assert pop.threshold == 1.0


def test_fresh_below_threshold_root_does_not_become_conditional_seed():
    rng = np.random.default_rng(12)
    pop = RiskSubsetPopulation()
    scores = {"a": 0.8, "low": 0.1, "fresh": 0.9}
    pop.observe("a", chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.observe("low", chain=False, scores=scores, rng=rng)
    assert pop.parent() == "a"
    pop.observe("fresh", chain=False, scores=scores, rng=rng)
    assert pop.parent() == "fresh"
