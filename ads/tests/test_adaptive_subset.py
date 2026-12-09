"""Terminal sets and dual ledgers: invariants, real execution and recovery."""
import json

import numpy as np
import pytest

from ads.search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.search.terminal_operator_allocation import DualFeedback


def test_terminal_set_retains_distinct_frozen_parents_and_defers_children():
    rng = np.random.default_rng(7)
    pop = TerminalSetPopulation(0.25)
    scores = dict(a=1, duplicate=1, b=1, c=1, d=1, new=1, root=1)
    for identity in ('a', 'duplicate', 'b', 'c'):
        pop.register(identity, 'a' if identity == 'duplicate' else identity)
        pop.observe(identity, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    assert len(pop.current) == 3
    frozen = list(pop.current)
    pop.register('new', 'new')
    pop.observe('new', chain=True, scores=scores, rng=rng)
    assert pop.current == frozen
    pop.register('root', 'root')
    pop.observe('root', chain=False, scores=scores, rng=rng)
    assert pop.current == frozen
    pop.observe(None, chain=True, scores=scores, rng=rng)
    pop.observe(None, chain=True, scores=scores, rng=rng)
    assert len(pop.current) == 4
    assert len({pop.failure_hashes[i] for i in pop.current}) == 4
    assert pop.terminal_rounds == 2
    # Saved round state includes pending children and traversal cursor.
    resumed = TerminalSetPopulation(0.25)
    for k, v in json.loads(json.dumps(pop.state())).items():
        setattr(resumed, k, v)
    r2 = np.random.default_rng()
    r2.bit_generator.state = rng.bit_generator.state
    for _ in range(10):
        assert pop.parent() == resumed.parent()
        pop.observe(None, chain=True, scores=scores, rng=rng)
        resumed.observe(None, chain=True, scores=scores, rng=r2)
    assert pop.state() == resumed.state()


def test_terminal_pre_saturation_is_identical_to_standard_population():
    a, t = RiskSubsetPopulation(0.25), TerminalSetPopulation(0.25)
    r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
    scores = {str(i): (i + 1) / 20 for i in range(10)}
    for i in range(8):
        for p, r in ((a, r1), (t, r2)):
            p.observe(str(i), chain=False, scores=scores, rng=r)
    for p, r in ((a, r1), (t, r2)):
        p.start(scores, r)
    for i in range(40):
        for p, r in ((a, r1), (t, r2)):
            p.observe(str(i % 10), chain=True, scores=scores, rng=r)
        assert a.state() == {k: t.state()[k] for k in a.state()}
        assert r1.bit_generator.state == r2.bit_generator.state


def test_shadow_detects_only_distribution_difference_and_resumes():
    dual = DualFeedback()
    dual.tables(1.0)
    for _ in range(8):
        dual.record('terminal', 'scenario_uniform', 0, 1, 0.5)
    assert dual.different
    assert dual.max_probability_difference > 1e-12
    restored = DualFeedback.from_state(dual.state())
    assert restored.state() == dual.state()
    assert dual.collision_reward('x', 'known', True) == 2
    assert dual.collision_reward('x', 'known', True) == 0


@pytest.mark.parametrize('expansion,allocated,kind', [
    (False, False, 'qualified'), (False, True, 'qualified'),
    (True, True, 'qualified'), (True, True, 'collision'),
])
def test_dual_execution_audit_restore(source, world_factory, evt, tmp_path, expansion, allocated, kind):
    from ads.common.evaluation import WorldEvaluator
    from ads.common.instances import GeneratedSource
    from ads.search.paired_engine import PairedConfig, PairedSearch
    from ads.search.paired_audit import audit
    from ads.search.paired_state import ResourceCaps
    from ads.tests.test_paired_engine import ConstantPlan

    evaluator = WorldEvaluator(ConstantPlan(), 'diffusion_planner', world_factory,
                               evt, dependency_scope='full')
    config = PairedConfig(method='risk_subset', initial_samples=4, solver_cap=2,
                          semantic_trial=True, elite_fraction=0.25,
                          terminal_expansion=expansion, dual_feedback=True,
                          operator_feedback=allocated, feedback_kind=kind)
    caps = ResourceCaps(120, 24, 96, 149 * 120)
    search = PairedSearch(source, evaluator, world_factory, tmp_path, caps, config=config)
    search.run(stop_ads=16)
    audit(tmp_path)
    fresh = GeneratedSource(source.sampler, source.assets, master_seed=source.master_seed,
                            purpose=source.purpose, stream=source.stream)
    resumed = PairedSearch(fresh, evaluator, world_factory, tmp_path, caps,
                           config=config, resume=True)
    assert resumed.dual_feedback.state() == search.dual_feedback.state()
    resumed.run()
    audit(tmp_path)
    path = tmp_path / 'attempts.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    next(r for r in rows if r.get('dual_feedback'))['dual_feedback']['collision_utility'] += 1
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError):
        audit(tmp_path)


@pytest.mark.parametrize('kind', ['qualified', 'collision'])
def test_terminal_set_uses_real_safe_labels_and_dual_audit(
    source, collision_factory, evt, tmp_path, monkeypatch, kind
):
    from ads.tests import test_operator_feedback_engine as original
    from ads.search.paired_engine import PairedConfig
    def config(**kwargs):
        return PairedConfig(**kwargs, terminal_expansion=True,
                            dual_feedback=True, feedback_kind=kind)
    monkeypatch.setattr(original, 'PairedConfig', config)
    original.test_terminal_credit_is_audited_with_executed_safe_labels(
        source, collision_factory, evt, tmp_path, 'risk_subset'
    )


def test_sorted_json_preserves_first_qualified_identity_and_pending_round():
    pop=TerminalSetPopulation(.25)
    scores={i:1.0 for i in ('z_first','a_later','b','c','child')}
    rng=np.random.default_rng(31)
    for identity,digest in (('z_first','duplicate'),('a_later','duplicate'),('b','b'),('c','c')):
        pop.register(identity,digest)
        pop.observe(identity,chain=False,scores=scores,rng=rng)
    pop.start(scores,rng)
    pop.register('child','child')
    pop.observe('child',chain=True,scores=scores,rng=rng)
    saved=json.loads(json.dumps(pop.state(),sort_keys=True))
    resumed=TerminalSetPopulation(.25)
    for key,value in saved.items():
        setattr(resumed,key,value)
    r2=np.random.default_rng();r2.bit_generator.state=rng.bit_generator.state
    assert resumed._distinct(['a_later'])==['z_first']
    for _ in range(15):
        assert pop.parent()==resumed.parent()
        pop.observe(None,chain=True,scores=scores,rng=rng)
        resumed.observe(None,chain=True,scores=scores,rng=r2)
        assert pop.state()==resumed.state()


def test_legacy_chronology_is_reconstructed_only_from_qualified_journal_order():
    pop=TerminalSetPopulation(.25)
    pop.failure_hashes={'a_later':'same','b':'other','z_first':'same'}
    pop.restore_chronology(['z_first','a_later','z_first','b'])
    assert pop._distinct(['a_later','b'])==['z_first','b']
    with pytest.raises(ValueError):
        pop.restore_chronology(['z_first','a_later'])


def test_terminal_exploration_keeps_high_risk_noncollision_roots_evolvable():
    pop = TerminalSetPopulation(.25, exploration_slots=4)
    rng = np.random.default_rng(4)
    scores = {'collision': 1., 'probe': .7, 'child': .8, 'old_root_safe': .9}
    pop.register_context('collision', 'old_root', 1.)
    pop.register('collision', 'physical_collision')
    pop.observe('collision', chain=False, scores=scores, rng=rng)
    pop.register_context('probe', 'new_root', .7)
    pop.observe('probe', chain=False, scores=scores, rng=rng)
    pop.register_context('old_root_safe', 'old_root', .9)
    pop.observe('old_root_safe', chain=False, scores=scores, rng=rng)
    # Saturation has already been reached by preceding collision descendants.
    pop.threshold = 1.
    pop.start(scores, rng)
    assert pop.threshold == 1.
    assert 'probe' in pop.current
    assert 'old_root_safe' not in pop.current
    while pop.parent() != 'probe':
        pop.observe(None, chain=True, scores=scores, rng=rng)
    pop.register_context('child', 'new_root', .8)
    pop.observe('child', chain=True, scores=scores, rng=rng)
    assert 'child' in pop.current or 'child' in pop.population
    assert pop.parent_visits['new_root'] == 1


def test_root_cell_decay_reduces_same_root_reward_without_hiding_outputs():
    from ads.search.paired_state import GainConfig, PairedSeed, Qualification, QualifiedArchive
    archive = QualifiedArchive(GainConfig(saturation=32, quantity=1., behavior=1.,
                                          supervision=.5, root_cell_decay=True))
    def add(identity, root):
        return archive.insert(PairedSeed(identity, root, identity, 'cell', True, 2., (0.,),
                                        Qualification(True, True, True, True), 'group', identity))
    first, repeat, fresh = add('a', 'root'), add('b', 'root'), add('c', 'fresh')
    assert repeat < first
    assert fresh > repeat
    assert len(archive.outputs) == 3
    assert archive.objective == sum(archive.realized_gains)


def test_probe_risk_quantile_is_invariant_to_same_root_replication():
    def select(copies):
        pop=TerminalSetPopulation(.25,exploration_slots=4)
        pop.target_size=64
        pop.register_context('failure','failed_root',1.)
        pop.register('failure','physical_failure')
        for i in range(copies):
            pop.register_context(f'crowded_{i}','crowded',.8)
        pop.parent_visits['crowded']=100
        for i,score in enumerate((.1,.2,.3,.35,.4,.45,.46,.47)):
            pop.register_context(f'fresh_{i}',f'root_{i}',score)
        pop._exploratory_round(np.random.default_rng(17))
        return {pop.contexts[i][0] for i in pop.current}
    expected={'failed_root','crowded','root_6','root_7'}
    assert select(1)==select(100)==expected
