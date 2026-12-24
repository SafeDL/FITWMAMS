import numpy as np
import pytest

from ads.failure_search.discovery_budget import DiscoveryBudget, fresh_share


def shape(x):
    return {
        "ego": np.array([[0.0, 0.0], [x, 0.0]]),
        "npc": np.empty((2, 0, 2)),
        "duration_s": 1.0,
    }


def test_fit_preserves_the_worst_relative_yield():
    assert fresh_share([1, 0, 1], [0, 1, 1]) == 0.5
    assert fresh_share([1, 1, 1], [1, 1, 1]) == 1
    assert fresh_share([1, 1, 1], [2, 2, 2]) == 0
    assert fresh_share([1, 2, 3], [1, 1, 3]) == 1
    assert fresh_share([1, 2, 1], [4, 1, 1]) == pytest.approx(0.4)
    assert fresh_share([2, 6, 1], [8, 3, 1]) == pytest.approx(0.4)
    grid = np.linspace(0, 1, 1001)[:, None]
    for rates in np.random.default_rng(20260926).random((100, 2, 3)):
        share = fresh_share(*rates)
        fresh, local = rates / rates.max(axis=0)
        actual = (share * fresh + (1 - share) * local).min()
        best = (grid * fresh + (1 - grid) * local).min(axis=1).max()
        assert 0 <= share <= 1 and actual >= best - 1e-12


def test_return_to_hit_root_can_earn_new_cases_and_geometry():
    b = DiscoveryBudget()
    b.observe("shared", 200, "A", failed=True, witnessed="a", shape=shape(0))
    b.observe("local", 10, "A", failed=True, witnessed="a", shape=shape(0))
    b.observe("local", 10, "A", failed=True, witnessed="b", shape=shape(1))
    b.observe("local", 10, "A", failed=True, witnessed="c", shape=shape(4))
    b.observe("fresh", 50, "B", failed=True)
    b.observe("fresh", 10, "C", failed=False)
    assert b.steps == {"fresh": 60, "local": 30}
    assert b.gains["fresh"].tolist() == [1, 0, 0]
    assert b.gains["local"].tolist() == [0, 2, 1]
    assert b.fit() == 0.5
    assert b.next_action(0.5, has_parent=True) == "local"
    assert b.next_action(0.5, has_parent=False) == "fresh"
    b.observe("local", 50, "A", failed=False)
    assert b.next_action(0.5, has_parent=True) == "fresh"


def test_missing_support_does_not_produce_a_budget():
    b = DiscoveryBudget()
    with pytest.raises(ValueError, match="Both actions"):
        b.fit()
    with pytest.raises(ValueError, match="support"):
        fresh_share([1, 1, 0], [2, 1, 0])
    with pytest.raises(ValueError, match="valid failure"):
        b.observe("local", 1, "A", failed=False, witnessed="z", shape=shape(2))
    with pytest.raises(ValueError, match="fraction"):
        b.next_action(-0.1, has_parent=True)
    assert b.next_action(0, has_parent=True) == "local"
    assert b.next_action(1, has_parent=True) == "fresh"
