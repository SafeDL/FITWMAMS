"""Physical roles, conditional costs and independent layer state invariants."""

import json

import numpy as np
import pytest

from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedSource
from ads.search.paired_audit import audit
from ads.search.paired_engine import PairedConfig, PairedSearch
from ads.search.paired_state import ResourceCaps
from ads.search.semantic_strata import (
    StratumPopulation,
    StratumScheduler,
    input_semantics,
)
from ads.tests.test_paired_engine import ConstantPlan


def test_physical_roles_ignore_slot_names_and_preserve_alongside(instance):
    event = instance.event
    states = event.initial_states.copy()
    valid = event.valid.copy()
    valid[:4] = True
    states[1, :2] = [-20, 0]  # A nominal front slot physically lies behind.
    states[2, :2] = [1, 4]  # Adjacent and longitudinally alongside.
    states[3, :2] = [2, 0]  # Same-lane alongside is neither front nor rear.
    result = input_semantics(states, valid, event.vehicle_dimensions, event.geometry)
    assert result["stratum"] == "F0R1A1"
    assert result["alongside"]
    assert result["roles"][0]["relation"] == "rear"


def test_population_qualifications_threshold_and_rejected_chain_hold():
    population = StratumPopulation(capacity=4, minimum=4, batch=4)
    rng = np.random.default_rng(3)
    scores = {str(i): i / 10 for i in range(4)}
    for i in scores:
        population.observe(
            i, score=scores[i], parent=None, executed=True, scores=scores, rng=rng
        )
    assert population.threshold == pytest.approx(0.225)
    assert population.parent() == "3"
    before = list(population.chain)
    assert not population.observe(
        None, score=0, parent="3", executed=True, scores=scores, rng=rng
    )
    assert population.chain == before
    assert population.threshold == pytest.approx(0.225)


def test_scheduler_random_ties_and_complete_cost():
    scheduler = StratumScheduler(["a", "b", "c"], adaptive=True, epsilon=0)
    scheduler.reference_cost = 2
    for h in scheduler.strata:
        scheduler.record(h, 0, 1)
    rng = np.random.default_rng(10)
    assert set(scheduler.choose(rng) for _ in range(30)) == {"a", "b", "c"}
    scheduler.history["a"].clear()
    scheduler.record("a", 0, 100)
    assert scheduler.index("a") < scheduler.index("b")


@pytest.mark.parametrize("method", ["risk_subset", "semantic_qd"])
def test_trial_baselines_do_not_add_a_second_root_refresh_schedule(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path,
        ResourceCaps(100, 100, 100, 149 * 200),
        config=PairedConfig(
            method=method, initial_samples=1, solver_cap=2, semantic_trial=True
        ),
    )
    search.step()
    # The completed root already satisfies the cumulative floor for the next
    # proposal. Repeated selection must not secretly apply another root coin.
    assert all(search._select()[0] != "new_root" for _ in range(100))


@pytest.mark.parametrize(
    "method",
    ["stratified_uniform", "stratified_adaptive", "risk_subset", "semantic_qd", "iid"],
)
def test_trial_executes_requalifies_and_resumes_without_new_calls(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    config = PairedConfig(
        method=method,
        initial_samples=4,
        solver_cap=2,
        semantic_trial=True,
        supported_strata=("F1R0A0",),
        elite_fraction=0.25,
    )
    caps = ResourceCaps(40, 12, 24, 149 * 36)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path, caps, config=config
    )
    for _ in range(9):
        search.step()
    before = len(search.resources.calls)
    fresh_source = GeneratedSource(
        source.sampler,
        source.assets,
        master_seed=source.master_seed,
        purpose=source.purpose,
        stream=source.stream,
    )
    resumed = PairedSearch(
        fresh_source,
        evaluator,
        world_factory,
        tmp_path,
        caps,
        config=config,
        resume=True,
    )
    assert len(resumed.resources.calls) == before
    assert resumed.stratum_scheduler.state() == search.stratum_scheduler.state()
    assert {h: p.state() for h, p in resumed.strata.items()} == {
        h: p.state() for h, p in search.strata.items()
    }
    resumed.run()
    assert resumed.resources.used["ads_executions"] == 12
    assert resumed.global_root_ads >= np.ceil(12 * 0.2)
    assert not any(
        a["origin"] == "parent"
        for row in resumed.attempts
        for a in row.get("solver_attempts", [])
    )
    assert audit(tmp_path)["status"] == "passed"


def test_conditional_misses_charge_every_draw_and_never_execute_other_strata(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path,
        ResourceCaps(7, 3, 6, 149 * 9),
        config=PairedConfig(
            method="stratified_uniform",
            initial_samples=1,
            solver_cap=2,
            semantic_trial=True,
            supported_strata=("F0R0A0",),
        ),
    )
    search.run()
    assert search.resources.used["generation_attempts"] == 7
    assert search.resources.used["ads_executions"] == 1
    assert not search.strata["F0R0A0"].members
    missed = search.attempts[-1]
    assert missed["status"] == "conditional_root_missed"
    assert len(missed["conditional_root_draws"]) == 6
    assert missed["scheduling_reward"] == 0
    assert audit(tmp_path)["status"] == "passed"
    assert (
        json.loads((tmp_path / "state.json").read_text())["status"] == "budget_complete"
    )
