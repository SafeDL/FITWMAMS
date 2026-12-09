"""The revised proposal mixture must survive execution, audit and resume."""

import json

import numpy as np
import pytest
import torch

from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedSource
from ads.search.paired_audit import audit
from ads.search.paired_engine import PairedConfig, PairedSearch
from ads.search.paired_state import ResourceCaps
from ads.tests.test_paired_engine import ConstantPlan


class GapConditionedPlan:
    network=torch.nn.Identity()

    def reset(self, context):
        self.speed=None

    def predict(self, observation, deterministic=True):
        states=observation['scene'].states
        if self.speed is None:
            self.speed=45. if states[1,0]-states[0,0]<35. else float(np.linalg.norm(states[0,2:4]))
        return np.column_stack((np.arange(1,81)*.1*self.speed,np.zeros((80,2)))).astype(np.float32),None


@pytest.mark.parametrize("method", ["risk_subset", "stratified_adaptive"])
def test_allocated_execution_replays_credit_kernels_and_resume(
    source, world_factory, evt, tmp_path, method
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    config = PairedConfig(
        method=method, initial_samples=4, solver_cap=2, semantic_trial=True,
        supported_strata=("F1R0A0",), elite_fraction=0.25, operator_feedback=True,
    )
    caps = ResourceCaps(120, 24, 96, 149 * 120)
    search = PairedSearch(source, evaluator, world_factory, tmp_path, caps, config=config)
    for _ in range(18):
        search.step()
    assert search.operator_allocation.completed_mutations >= 8
    assert audit(tmp_path)["operator_feedback"]["status"] == "passed"
    before, saved = len(search.resources.calls), search.operator_allocation.state()
    fresh = GeneratedSource(
        source.sampler, source.assets, master_seed=source.master_seed,
        purpose=source.purpose, stream=source.stream,
    )
    resumed = PairedSearch(
        fresh, evaluator, world_factory, tmp_path, caps, config=config, resume=True
    )
    assert len(resumed.resources.calls) == before
    assert resumed.operator_allocation.state() == saved
    resumed.run()
    result = audit(tmp_path)
    assert result["operator_feedback"]["completed_mutations"] >= 8
    assert resumed.global_root_ads >= np.ceil(
        resumed.resources.used["ads_executions"] * 0.2
    )

    # Altering historical selection, kernel replay or credited utility must fail.
    path = tmp_path / "attempts.jsonl"
    original = path.read_text()
    for alteration in ("probabilities", "seed", "utility", "phase"):
        rows = [json.loads(line) for line in original.splitlines()]
        row = next(r for r in rows if r.get("operator_feedback") and r["instance_id"])
        if alteration == "probabilities":
            row["proposal"]["probabilities"]["joint"] += 0.01
        elif alteration == "seed":
            seeds = row["proposal"]["mutation_seeds"]
            seeds[next(iter(seeds))] += 1
        elif alteration == "utility":
            row["operator_feedback"]["utility"] += 0.5
        else:
            row["operator_feedback"]["phase"] = "terminal" if (
                row["operator_feedback"]["phase"] == "progress"
            ) else "progress"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        try:
            with pytest.raises(ValueError):
                audit(tmp_path)
        finally:
            path.write_text(original)


@pytest.mark.parametrize("method", ["risk_subset", "stratified_adaptive"])
def test_terminal_credit_is_audited_with_executed_safe_labels(
    source, collision_factory, evt, tmp_path, method
):
    from ads.tests.test_paired_engine import AcceleratingPlan

    evaluator = WorldEvaluator(
        AcceleratingPlan(), "diffusion_planner", collision_factory, evt,
        dependency_scope="full",
    )
    search = PairedSearch(
        source, evaluator, collision_factory, tmp_path,
        ResourceCaps(120, 18, 72, 149 * 90),
        config=PairedConfig(
            method=method, initial_samples=4, solver_cap=2, semantic_trial=True,
            supported_strata=("F1R0A0",), elite_fraction=0.25, operator_feedback=True,
        ),
    )
    search.run()
    terminal = [row for row in search.attempts if (
        row.get("operator_feedback", {}).get("phase") == "terminal"
    )]
    assert len(terminal) >= 2
    assert search.archive.outputs
    assert all(row["operator_feedback"]["threshold_before"] == 1 for row in terminal)
    assert all(0 <= row["operator_feedback"]["utility"] <= 2 for row in terminal)
    assert audit(tmp_path)["operator_feedback"]["status"] == "passed"


def test_terminal_nonfailed_probes_use_parent_threshold_and_progress_history(
    source,collision_factory,evt,tmp_path,
):
    evaluator=WorldEvaluator(GapConditionedPlan(),'diffusion_planner',collision_factory,evt,
                             dependency_scope='full')
    config=PairedConfig(method='risk_subset',initial_samples=8,solver_cap=2,
                        semantic_trial=True,elite_fraction=.25,operator_feedback=True,
                        terminal_expansion=True,root_exploration_slots=4,
                        probe_parent_feedback=True,seed=71)
    caps=ResourceCaps(160,24,96,149*140)
    search=PairedSearch(source,evaluator,collision_factory,tmp_path,caps,config=config)
    search.run()
    probes=[r for r in search.attempts if r.get('operator_feedback',{}).get('probe_parent')]
    assert probes
    assert all(r['operator_feedback']['population_threshold_before']==1.
               and r['operator_feedback']['threshold_before']<1.
               and r['operator_feedback']['phase']=='progress' for r in probes)
    assert audit(tmp_path)['operator_feedback']['status']=='passed'
    fresh=GeneratedSource(source.sampler,source.assets,master_seed=source.master_seed,
                          purpose=source.purpose,stream=source.stream)
    resumed=PairedSearch(fresh,evaluator,collision_factory,tmp_path,caps,config=config,resume=True)
    assert resumed.operator_allocation.state()==search.operator_allocation.state()
    path=tmp_path/'attempts.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    next(r for r in rows if r.get('operator_feedback',{}).get('probe_parent'))['operator_feedback']['probe_parent']=False
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError,match='probe feedback'):
        audit(tmp_path)
