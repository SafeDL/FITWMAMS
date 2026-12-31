"""P0-6 分配器、隔离、几何覆盖与分片协议。"""

import json
import pickle
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ads.comparison import search_controlled_ablation as study
from ads.comparison.curved_intake import LaneSource, RingSource
from ads.comparison.physical_budget import Meter
from ads.comparison.protocol import SEED, seed, sha256


def shape(x):
    return {"ego": np.array([[x, 0.0]]), "npc": np.empty((1, 0, 2)), "duration_s": 0.0}


def policy(domain, method):
    allocation = study.Allocation(domain, "planner", 21, method)
    allocation.initial = 0
    return allocation


def register(allocation, signature, qualified, x=0, failure_type="collision"):
    ring = allocation.domain == "rounD"
    state = allocation.state
    i = len(state.rows)
    row = {
        "attempt": i,
        "parent": 0,
        "phase": "progress",
        "operator": "initial",
        "eligible": True,
        "root_id": "seed",
        "physical_steps": 387,
        "background_steps": 149,
        "ads_steps": 51,
        "witness_steps": 187,
        "witness_trials": 2,
        "F": True,
        "Q": qualified,
        "outcome_sha256": signature,
        "outcome_hash": signature,
        "violation": True,
        "collision": True,
        "offroad": False,
        "collision_family": "front",
        "site_id": 0,
        "terminal": 51,
        "background_valid": True,
        "failure_type": failure_type,
        "context": "entry",
        "maneuver": "entry" if ring else "onramp",
        "score": 1.0,
        "exposure_score": 0.3,
    }
    if allocation.arm == "cem":
        if ring:
            row["number"] = i
            state.pending[i] = {}
        else:
            allocation.innovations = {}
    else:
        allocation.operator.probabilities("progress")
    allocation.register(row, None, None, {"shape": shape(x)})
    return row


@pytest.mark.parametrize("domain", study.DOMAINS)
def test_uniform_and_adaptive(domain):
    uniform = policy(domain, "uniform_op")
    adaptive = policy(domain, "adaptive_default")
    for allocation in (uniform, adaptive):
        for i in range(8):
            register(allocation, str(i), True)
    for phase in ("progress", "terminal"):
        op = uniform.operator
        assert op.probabilities(phase) == {
            "joint": 0.2,
            **dict.fromkeys(op.blocks, 0.8 / len(op.blocks)),
        }
    assert adaptive.operator.probabilities(
        "progress"
    ) != uniform.operator.probabilities("progress")
    assert uniform.state.pool.state() == adaptive.state.pool.state()
    assert uniform.operator.history == adaptive.operator.history


@pytest.mark.parametrize("domain", study.DOMAINS)
def test_no_cost_physical_ledger(domain):
    allocation = policy(domain, "no_cost")
    row = register(allocation, "first", True)
    assert allocation.operator.history["progress"]["initial"][-1] == (2, 149 * 3 / 25)
    assert allocation.state.pool.recent["seed"][-1] == (1, 387)
    assert allocation.state.cost == row["physical_steps"] == 387
    campaign = study.Campaign.__new__(study.Campaign)
    campaign.used, campaign.limit, campaign.events = 0, 5000, []
    meter = Meter(5000 - 387)
    for phase in study.report.PHASES:
        steps = row[f"{phase}_steps"]
        meter.paid[phase] = steps
        meter.runs.append({"steps": steps})
    campaign.pay(row, meter)
    assert campaign.used == 387
    assert sum(event[3] for event in campaign.events) == 387


@pytest.mark.parametrize("domain", study.DOMAINS)
@pytest.mark.parametrize(
    ("method", "rewards"), [("plain_F", [1, 0, 0, 1]), ("plain_Q", [0, 1, 0, 1])]
)
def test_plain_credit(domain, method, rewards):
    allocation = policy(domain, method)
    for signature, q in [("x", False), ("x", True), ("x", True), ("y", True)]:
        register(allocation, signature, q)
    history = allocation.operator.history["progress"]["initial"]
    assert [r for r, _ in history] == rewards
    assert [c for _, c in history] == [387 * 0.04] * 4
    assert allocation.state.cost == 4 * 387


@pytest.mark.parametrize("domain", study.DOMAINS)
def test_elite_preinsertion_only(domain):
    native, matched = [policy(domain, m) for m in ("cem", "cem_novelty_matched")]
    for allocation in (native, matched):
        register(allocation, "a", True)
        register(allocation, "b", True, 1.0)
        register(allocation, "b", True, 9.0)
        register(allocation, "c", False, 10.0)
        register(allocation, "d", True, 1.0, "pure_offroad")

    def samples(allocation):
        elite = allocation.state.elite if domain == "rounD" else allocation.elite
        return [score for _, score, _ in elite.samples]

    assert samples(native)[:2] == [1, 1]
    assert samples(matched) == [
        2,
        0.5 + 1.5 * 2 / 5,
        0,
        0,
        2 if domain == "rounD" else 0.5,
    ]
    assert native.state.scores == matched.state.scores
    resumed = pickle.loads(pickle.dumps(matched))
    for allocation in (matched, resumed):
        for i in range(5, study.matching_policy.elite.BATCH):
            register(allocation, str(i), False)
        assert not samples(allocation)
        elite = allocation.state.elite if domain == "rounD" else allocation.elite
        assert elite.history[0]["end"] == 63


def test_frozen_overlap():
    frozen = study.frozen_exclusions.Exclusions({}, {"denied"}, {})
    row = {"admitted": False, "root_id": "denied"}
    assert (
        study.check_isolation([row, {"admitted": True, "root_id": "new"}], frozen) == 0
    )
    with pytest.raises(AssertionError, match="重叠"):
        study.check_isolation([dict(row, admitted=True)], frozen)


def test_metrics_dedup_and_support():
    table = pd.DataFrame(
        {
            "F": [True] * 4,
            "Q": [True, True, True, False],
            "attempt": range(4),
            "outcome_sha256": ["a", "a", "c", "d"],
            "root_id": ["s", "s", "t", "s"],
            "instance_id": list("abcd"),
            "risk_band_raw": ["B1", "B1", "OOS", "extrapolation"],
            "risk_band": ["B1", "B1", "B3", "B3"],
            "causal_class": ["social_game"] * 4,
        }
    )
    result = study.metrics(table, {0: shape(0), 2: shape(1)})
    assert result["F"] == 3 and result["Q"] == 2 and result["Q_over_F"] == 2 / 3
    assert (
        result["F_observed"] == result["Q_beyond_fit"] == result["F_extrapolated"] == 1
    )
    assert result["max_seed_share_F"] == 2 / 3 and result["max_seed_share_Q"] == 0.5
    assert result["cover_1m"] == 1 and result["cover_0.5m"] == 2
    assert np.isclose(result["utility_F_sigma_Q"], 8 * np.log1p(np.log(2)))
    assert study.metrics(table.iloc[:0], {})["cover_1m"] == 0


def test_paired_summary(tmp_path):
    root, out = tmp_path / "input", tmp_path / "tables"
    for i, (domain, run, method) in enumerate(
        product(study.DOMAINS, study.RUNS, study.METHODS)
    ):
        path = root / str(i)
        path.mkdir(parents=True)
        shared = {
            "domain": domain,
            "run": run,
            "method": method,
            "master_seed": SEED,
            "shield": False,
            "stream": seed("p0_6_controlled_ablation", domain, run),
            "primary": "cover_1m",
        }
        spec = dict(**shared, namespace=study.NAMESPACE, limit=5000, source={})
        (path / "protocol.json").write_text(json.dumps(spec))
        for name in study.FILES[1:]:
            (path / name).touch()
        result = dict(
            **shared,
            physical_steps=5000,
            budget_physical_steps=5000,
            overlap_count=0,
            nonfinite_count=0,
            background_steps=3000,
            ads_steps=1500,
            witness_steps=500,
            cover_1m=run + 1,
            files={name: sha256(path / name) for name in study.FILES},
        )
        (path / "summary.json").write_text(json.dumps(result))
        if i == 0:
            assert len(study.summarize(root, out)["missing"]) == 41
            assert pd.read_csv(out / "mean_3runs.csv").empty
    assert not study.summarize(root, out)["missing"]
    means = pd.read_csv(out / "mean_3runs.csv")
    assert len(means) == 14 and means.cover_1m.eq(2).all()
    assert len(pd.read_csv(out / "per_run.csv")) == 42
    (path / "events.csv.gz").write_text("broken")
    with pytest.raises(ValueError, match="校验"):
        study.summarize(root, out)


@pytest.mark.parametrize("domain", study.DOMAINS)
@pytest.mark.parametrize("method", study.METHODS)
def test_proposal_checkpoint(domain, method):
    """用原始先验与变异核跨过共享初始化和两次精英更新，反馈为合成记录。"""
    stream = seed("p0_6_controlled_ablation", domain, 0)
    ring = domain == "rounD"
    cls = RingSource if ring else LaneSource
    src = cls.__new__(cls)
    src.flow = SimpleNamespace(count=7)
    src.stream, src.draws, src.rng = stream, 0, np.random.default_rng(stream)
    allocation = study.Allocation(domain, "planner", stream, method)
    assert allocation.initial == (80 if ring else 70)

    def advance(alloc, source, i):
        row = {"attempt": i, "site_id": 0}
        z = alloc.propose(source, row)
        eligible = i % 11 != 0
        q = eligible and i % 3 == 0
        f = q or (eligible and i % 7 == 0)
        row.update(
            eligible=eligible,
            score=1.0 if q else 0.4,
            reason="synthetic",
            physical_steps=498 if f else 298,
            background_steps=149,
            witness_steps=298 if f else 0,
            witness_trials=int(f),
            ads_steps=51 if f else 149,
            F=f,
            Q=q,
            violation=f,
            collision=f,
            offroad=False,
            world_valid_prefix=True,
            outcome_sha256=str(i) if f else None,
            maneuver="entry" if ring else "onramp",
            topology=0 if ring else z.topology,
        )
        if ring:
            row.update(
                outcome_hash=str(i),
                reference_identity=z[1],
                policy_random_id=row["root_id"],
                terminal=51 if f else None,
                background_valid=True,
                collision_family="front",
                failure_type="collision",
                context="front_only",
            )
        alloc.register(row, z, None, {"shape": shape(i)})
        return (
            row["parent"],
            row["operator"],
            row["root_id"],
            z[0].to_record() if ring else z.body(),
        )

    for i in range(130):
        advance(allocation, src, i)
    assert not allocation.shared
    resumed, restored = pickle.loads(pickle.dumps((allocation, src)))
    local = 0
    for i in range(130, 230):
        proposal = advance(allocation, src, i)
        assert proposal == advance(resumed, restored, i)
        local += proposal[0] is not None
    assert local > 0 and allocation.state.cost == resumed.state.cost
    if allocation.arm == "cem":
        elite = allocation.state.elite if ring else allocation.elite
        assert len(elite.history) == 8 and elite.distribution
    else:
        assert allocation.operator.completed_mutations >= local


@pytest.mark.parametrize("domain", study.DOMAINS)
@pytest.mark.parametrize(
    ("method", "denominator"), [("adaptive_default", 1), ("no_cost", 149)]
)
def test_rejected_projection(domain, method, denominator):
    allocation = policy(domain, method)
    allocation.operator.probabilities("progress")
    row = {
        "attempt": 0,
        "parent": 0,
        "root_id": "seed",
        "phase": "progress",
        "operator": "initial",
        "reason": "projection",
        "eligible": False,
        "score": 0.0,
        "F": False,
        "Q": False,
        "outcome_sha256": None,
        "background_steps": 0,
        "physical_steps": 0,
        "witness_trials": 0,
    }
    allocation.register(row, None, None, {})
    assert allocation.state.cost == row["physical_steps"] == 0
    assert allocation.operator.history["progress"]["initial"][-1] == (
        0.0,
        denominator / 25,
    )


@pytest.mark.parametrize("domain", study.DOMAINS)
def test_interrupted_witness_replay_counts_once(domain, monkeypatch):
    evaluator = study.Evaluator.__new__(study.Evaluator)
    evaluator.domain = domain
    row = {"witness_trials": 0}
    meter = Meter(170)

    def execute(*args, **kwargs):
        if meter.remaining < 149:
            meter.remaining = 0
            raise study.trial.Exhausted
        meter.remaining -= 149

    def exercise(self, item, meter, row, trace):
        if domain == "exiD":
            response = object()
            for _ in range(2):
                study.highway_witness.execute_response(item, None, [], response)
        else:
            study.observed_witness.execute()
            study.observed_witness.execute(capture=True)

    monkeypatch.setattr(study.discovery.Evaluator, "execute", exercise)
    monkeypatch.setattr(study.highway_witness, "execute_response", execute)
    monkeypatch.setattr(study.observed_witness, "execute", execute)
    with pytest.raises(study.trial.Exhausted):
        evaluator.execute(None, meter, row, {})
    assert meter.remaining == 0 and row["witness_trials"] == 1
