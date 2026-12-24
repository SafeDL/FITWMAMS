import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ads.failure_search.matching import Matching, category, offline
from ads.failure_search.matching_allocation import Rewards, allocate, normalize


def maximum(matrix):
    return (maximum_bipartite_matching(csr_matrix(matrix)) >= 0).sum()


def test_marginal_matches_recomputed_graph():
    rng = np.random.default_rng(20260926)
    for n, m in ((5, 7), (7, 5), (12, 12)):
        graph = Matching()
        matrix = np.zeros((n, m))
        for case in range(3 * n):
            for _ in range(4):
                i, j = rng.integers([n, m])
                trial = matrix.copy()
                trial[i, j] = 1
                assert graph.gain(i, j) == maximum(trial) - maximum(matrix)
            old = len(graph.left)
            assert graph.add(i, j, case) == len(graph.left) - old
            matrix = trial
            assert len(graph.selected()) == maximum(matrix)
            assert all(graph.right[v] == k for k, v in graph.left.items())


def test_reassignment_and_duplicates():
    data = [
        {
            "root_id": root,
            "ads_steps": steps,
            "Q": True,
            "F": True,
            "collision": False,
            "offroad": True,
            "maneuver": "onramp",
            "outcome_sha256": str(i),
        }
        for i, (root, steps) in enumerate([("a", 100), ("a", 113), ("b", 88)])
    ]
    assert category(data[0]) == category(data[2]) != category(data[1])
    assert len(offline(data[:-1]).left) == 1
    assert set(offline(data).selected()) == {1, 2}
    assert len(offline(data + data).left) == 2
    assert len(offline(data, width=50).left) == 2
    with pytest.raises(ValueError):
        category(dict(data[0], Q=False))


@pytest.mark.parametrize("floor", [False, True])
def test_expected_step_lp(floor):
    rng = np.random.default_rng(20260926)
    for _ in range(40):
        n = 6
        c = rng.uniform(1, 900, n)
        base = rng.dirichlet(np.ones(n))
        reserve = rng.uniform(0, 1, n) * base
        f = rng.uniform(0, 1, n) / c
        rate = rng.uniform(0, 1, n) / c
        w0 = normalize(c * base)
        result = allocate(base, reserve, c, rate, f, floor=floor)
        w = normalize(c * result)
        mat = (reserve[:, None] - np.eye(n)) / c[None, :]
        rhs = np.zeros(n)
        if floor:
            mat = np.vstack([mat, -f])
            rhs = np.r_[rhs, -f @ w0]
        solution = linprog(-rate, A_ub=mat, b_ub=rhs, A_eq=np.ones((1, n)), b_eq=[1.0])
        assert solution.success and np.isclose(
            -solution.fun, w @ rate, rtol=1e-7, atol=1e-10
        )
        assert np.all(result >= reserve - 1e-12)
        assert not floor or f @ w >= f @ w0 - 1e-12


def test_ties_project_in_step_space():
    b = np.array([0.1, 0.3, 0.6])
    res = np.zeros(3)
    cost = np.ones(3)
    np.testing.assert_array_equal(allocate(b, res, cost, res, b, floor=True), b)
    np.testing.assert_allclose(
        allocate(b, res, cost, [1, 1, 0], res, floor=True), [0.4, 0.6, 0], atol=1e-9
    )
    np.testing.assert_allclose(
        allocate(b, res, cost, [1, 1, 0], [0, 1, 0.5], floor=True),
        [0.4, 0.6, 0],
        atol=1e-9,
    )


def test_rejection_and_duplicate_stay_in_denominator():
    pool = Rewards("exiD", "constrained")
    row = {
        "attempt": 0,
        "root_id": "s",
        "operator": "shared",
        "parent": None,
        "phase": "progress",
        "outcome_sha256": "h",
        "ads_steps": 100,
        "F": True,
        "Q": True,
        "collision": True,
        "offroad": False,
        "maneuver": "onramp",
        "physical_steps": 500,
    }
    pool.observe(row)
    pool.observe(row)
    pool.observe(dict(row, F=False, Q=False, physical_steps=0))
    n, c, f, rho = pool.estimates("progress", None, ["fresh"])
    assert n[0] == 3 and c[0] == 1149 / 4 and np.isclose(f[0], 1.5 / 1149)
    assert rho[0] < 0.25 / 1149
