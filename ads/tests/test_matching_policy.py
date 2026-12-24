"""Exercise allocation with deterministic synthetic feedback, without claiming rollouts."""

from types import SimpleNamespace

import numpy as np
import pytest

from ads.comparison import matching_policy as model
from ads.comparison.curved_intake import LaneSource, RingSource
from ads.comparison.matching_search import jobs, path
from ads.failure_search.matching import offline
from hierarchical_world_model.src.randomness import WorldExogenousState


def test_disjoint_job_names():
    names = [
        path(*job)
        for stage in ("development", "formal", "supply")
        for job in jobs(stage)
    ]
    assert len(set(names)) == len(names) == 48 + 490 + 45


@pytest.mark.parametrize(
    ("method", "domain"),
    [
        (a, d)
        for a in ("category", "matching", "constrained", "cem")
        for d in (
            ("exiD", "rounD") if a == "cem" else ("exiD", "rounD", "inD", "highD")
        )
    ],
)
def test_policy_feedback(domain, method):
    source = SimpleNamespace(
        flow=SimpleNamespace(count=3), stream=10, draws=0, rng=np.random.default_rng(10)
    )
    cls = RingSource if domain == "rounD" else LaneSource
    source.sample = cls.sample.__get__(source)
    state = model.Allocation(domain, "carl", 10, method)
    state.initial = 8
    observations = []
    for i in range(180):
        row = {"attempt": i, "site_id": 0}
        z = state.propose(source, row)
        root = row.get("root_id", str(i))
        q = i % 7 == 0
        row.update(
            root_id=root,
            eligible=i % 9 != 1,
            score=1.0 if q else 0.5,
            outcome_sha256=str(i) if q else None,
            physical_steps=300,
            background_steps=149,
            witness_steps=100 if q else 0,
            ads_steps=51 if q else 149,
            violation=q,
            maneuver={"highD": "front_tracking", "rounD": "circulating"}.get(
                domain, "onramp"
            ),
            collision=q,
            offroad=False,
            F=q,
            Q=q,
            world_valid_prefix=True,
            reason="test",
        )
        item = None
        if domain == "rounD":
            row.update(
                outcome_hash=str(i),
                reference_identity=z[1],
                policy_random_id=root,
                terminal=51 if q else None,
                background_valid=True,
                collision_family="front",
                failure_type="collision",
                context="front_only",
            )
        if domain == "highD":
            item = SimpleNamespace(
                root_sample_id=root,
                event=SimpleNamespace(
                    exogenous_state=(
                        z["omega"] if z else WorldExogenousState.sample(1, seed=i)
                    )
                ),
            )
        trace = {
            "shape": {
                "ego": np.zeros((31, 2)),
                "npc": np.zeros((31, 1, 2)),
                "duration_s": 1.0,
            }
        }
        state.register(row, z, item, trace)
        observations.append(row)
    assert not state.shared and any(r["parent"] is not None for r in observations)
    assert len(offline(observations).left) == len(state.reward.graph.left)
    if method == "cem":
        elite = state.state.elite if domain == "rounD" else state.elite
        assert len(elite.history) >= 4
    else:
        assert any(r.get("cold") is False for r in observations)
        valid = [r for r in observations if r.get("cold") is False]
        assert all(r["expected_gain"] >= r["baseline_gain"] - 1e-12 for r in valid)
        if method == "constrained":
            assert all(r["expected_f"] >= r["baseline_f"] - 1e-12 for r in valid)
        else:
            assert any(r["expected_f"] < r["baseline_f"] - 1e-12 for r in valid)
