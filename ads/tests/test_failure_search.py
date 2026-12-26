"""Search accounting and failure-discovery engine tests."""

import json

import numpy as np
import pytest
from scipy.stats import multinomial

from ads.failure_search.paired_statistics import (
    binary_interval,
    binary_summary,
    matched_repetition_difference,
    retention_check,
    summarize_pairs,
    summarize_training_seeds,
)
from ads.failure_search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.failure_search.terminal_operator_allocation import (
    CHOICES,
    DualFeedback,
    OperatorAllocation,
    propose_allocated,
)
from ads.failure_search.trajectory_diversity import (
    cover_order,
    distance,
    representation,
)
from hierarchical_world_model.src.randomness import (
    WORLD_RANDOM_BLOCKS,
    WorldExogenousState,
)

# Rare events and independent replication

def records(failures, *, progress=100):
    return [
        {
            "event_id": str(i),
            "instance_hash": str(i),
            "root_sample_id": str(i),
            "assets_hash": "world",
            "policy_stream_id": str(i),
            "source_kind": "natural_generated",
            "collision": failure,
            "offroad": False,
            "stalled": False,
            "safety_failure": failure,
            "progress_m": progress,
        }
        for i, failure in enumerate(failures)
    ]


def test_binary_intervals_reverse_and_retain_unobserved_event_uncertainty():
    delta = np.array([1, 1, -1, 0, 0, 0])
    low, high = binary_interval(delta)
    assert binary_interval(-delta) == pytest.approx([-high, -low])
    assert binary_interval(np.zeros(5000), upper_only=True) > 0
    assert (
        binary_interval(np.zeros(5000), upper_only=True)
        < binary_interval(np.zeros(5000))[1]
    )
    with pytest.raises(ValueError, match="missing or invalid"):
        binary_summary([False, np.nan], [False, False])


@pytest.mark.parametrize(
    "positive,negative", [(0, 0), (0.01, 0.01), (0.2, 0.05), (0.05, 0.2), (0.4, 0.4)]
)
def test_one_sided_bound_has_exact_multinomial_coverage(positive, negative):
    n, coverage = 8, 0.0
    for added in range(n + 1):
        for repaired in range(n - added + 1):
            delta = [1] * added + [-1] * repaired + [0] * (n - added - repaired)
            upper = binary_interval(delta, upper_only=True)
            if positive - negative <= upper:
                coverage += multinomial.pmf(
                    [added, repaired, n - added - repaired],
                    n,
                    [positive, negative, 1 - positive - negative],
                )
    assert coverage >= 0.95 - 1e-12


def test_safety_union_counts_a_collision_offroad_once_and_reports_new_events():
    old, new = (
        records([True, False, False, False]),
        records([False, True, True, False], progress=99),
    )
    old[0]["offroad"], new[1]["offroad"] = True, True
    summary = summarize_pairs(old, new, bootstrap_replicates=100)
    union = summary["binary"]["collision_or_offroad"]
    assert (union["before"], union["after"], union["repaired"], union["added"]) == (
        1,
        2,
        1,
        2,
    )
    assert summary["progress_m"]["difference_after_minus_before"] == -1


def test_noninferiority_requires_precision_even_when_mcnemar_is_one():
    summary = summarize_pairs(
        records([False] * 10), records([False] * 10), bootstrap_replicates=100
    )
    assert summary["binary"]["collision"]["mcnemar_exact_two_sided_p"] == 1
    result = retention_check(
        summary, {"collision_or_offroad": 0.001, "stalled": 0.005, "progress_loss_m": 2}
    )
    assert not result["passed"]


def test_training_seeds_do_not_multiply_the_physical_sample_size():
    before = {str(seed): records([False] * 40) for seed in range(3)}
    after = {str(seed): records([False] * 40) for seed in range(3)}
    result = summarize_training_seeds(before, after, bootstrap_replicates=100)
    assert result["n_instances"] == 40 and result["n_training_seeds"] == 3
    mean = result["fixed_checkpoint_mean"]["collision"]
    assert mean["between_training_seed_sd"] == 0
    assert mean["fixed_checkpoint_mean_confidence_interval"][1] > 0
    assert not result["training_population_confidence_interval_claimed"]
    after["1"][0]["policy_stream_id"] = "another-random-trajectory"
    with pytest.raises(ValueError, match="policy_stream_id"):
        summarize_training_seeds(before, after, bootstrap_replicates=100)


def test_grouped_variants_are_not_an_iid_final_cohort():
    old, new = records([False] * 4), records([False] * 4)
    old[1]["root_sample_id"] = new[1]["root_sample_id"] = old[0]["root_sample_id"]
    with pytest.raises(ValueError, match="root-cluster"):
        summarize_pairs(old, new, bootstrap_replicates=100)


def test_three_search_repetitions_are_not_thousands_of_independent_failures():
    result = matched_repetition_difference({0: 0, 1: 0, 2: 0}, {0: 1, 1: 2, 2: 3})
    assert result["n_independent_search_repetitions"] == 3
    assert result["exploratory_sign_flip_two_sided_p"] == 0.25
    assert result["minimum_possible_nonzero_two_sided_p"] == 0.25


# Coordinates, participants and distance before contact

def test_translation_and_npc_permutation_do_not_create_diversity():
    states = np.zeros((21, 4, 6))
    states[:, :, 0] = np.arange(21)[:, None] + [0, 10, -20, 30]
    states[:, :, 1] = [0, 3.6, 0, -3.6]
    valid = np.ones(4, bool)
    shifted = states[:, [0, 3, 1, 2]].copy()
    shifted[..., :2] += [100, -40]
    assert distance(representation(states, valid), representation(shifted, valid)) < 1e-12
    changed = shifted.copy()
    changed[:, 1, 0] += 5
    assert distance(representation(states, valid), representation(changed, valid)) > 1


def test_lengths_and_actor_counts_remain_visible():
    states = np.zeros((21, 2, 6))
    states[:, 0, 0] = np.linspace(0, 10, 21)
    states[:, 1, 0] = states[:, 0, 0] + 10
    a = representation(states, [True, True])
    long = np.repeat(states, 2, axis=0)
    b = representation(long, [True, True])
    assert distance(a, b) >= 2 * abs(a['duration_s'] - b['duration_s'])
    assert np.isinf(distance(a, representation(states, [True, False])))


def test_cover_is_radius_cover_and_separated_representatives():
    x = np.array([0, .1, 1, 3, 8])
    matrix = abs(x[:, None] - x[None, :])
    order, radii = cover_order(matrix, list('abcde'))
    for radius in (.25, 1., 4.):
        chosen = [i for i, r in zip(order, radii) if r > radius]
        assert (matrix[chosen].min(0) <= radius).all()
        if len(chosen) > 1:
            pairwise = matrix[np.ix_(chosen, chosen)]
            assert (pairwise[np.triu_indices(len(chosen), 1)] > radius).all()


# Terminal sets, budget accounting and crash recovery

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


def test_sorted_json_preserves_first_qualified_identity_and_pending_round():
    pop = TerminalSetPopulation(0.25)
    scores = {i: 1.0 for i in ("z_first", "a_later", "b", "c", "child")}
    rng = np.random.default_rng(31)
    for identity, digest in (("z_first", "duplicate"), ("a_later", "duplicate"), ("b", "b"), ("c", "c")):
        pop.register(identity, digest)
        pop.observe(identity, chain=False, scores=scores, rng=rng)
    pop.start(scores, rng)
    pop.register("child", "child")
    pop.observe("child", chain=True, scores=scores, rng=rng)
    saved = json.loads(json.dumps(pop.state(), sort_keys=True))
    resumed = TerminalSetPopulation(0.25)
    for key, value in saved.items():
        setattr(resumed, key, value)
    r2 = np.random.default_rng()
    r2.bit_generator.state = rng.bit_generator.state
    assert resumed._distinct(["a_later"]) == ["z_first"]
    for _ in range(15):
        assert pop.parent() == resumed.parent()
        pop.observe(None, chain=True, scores=scores, rng=rng)
        resumed.observe(None, chain=True, scores=scores, rng=r2)
        assert pop.state() == resumed.state()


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


# Risk thresholds and retention of feasible states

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


# Operator allocation in the terminal set

def test_probability_floor_and_fixed_joint_share():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2)
    for phase in ("progress", "terminal"):
        q = allocation.probabilities(phase)
        assert q == {"joint": 0.2, "initial": 0.4, "response": 0.4}
        assert sum(q.values()) == pytest.approx(1)


def test_zero_credit_is_deprioritized_and_phase_histories_are_separate():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2, batch_size=1)
    for _ in range(10):
        allocation.probabilities("terminal")
        allocation.record("terminal", "initial", utility=2, complete_cost_s=2)
        allocation.probabilities("terminal")
        allocation.record("terminal", "response", utility=0, complete_cost_s=2)
    q = allocation.probabilities("terminal")
    assert q["initial"] > q["response"] >= 0.8 * 0.15 / 2
    assert q["joint"] == 0.2
    assert allocation.probabilities("progress")["initial"] == 0.4


def test_batch_freezing_survives_json_restore():
    allocation = OperatorAllocation(("initial", "response"), reference_cost_s=2)
    initial = allocation.probabilities("terminal")
    for _ in range(7):
        allocation.record("terminal", "initial", utility=2, complete_cost_s=2)
        assert allocation.probabilities("terminal") == initial
    restored = OperatorAllocation.from_state(json.loads(json.dumps(allocation.state())))
    assert restored.probabilities("terminal") == initial
    for item in (allocation, restored):
        item.record("terminal", "initial", utility=2, complete_cost_s=2)
    assert restored.probabilities("terminal") == allocation.probabilities("terminal")
    assert restored.probabilities("terminal")["initial"] > initial["initial"]


def test_cost_units_do_not_change_selection_probabilities():
    allocations = [OperatorAllocation(("a", "b"), reference_cost_s=3 * scale, batch_size=1)
                   for scale in (1, 1000)]
    for scale, allocation in zip((1, 1000), allocations):
        for name, utility, cost in (("a", 2, 4), ("b", 0, 7), ("a", 1, 3)):
            allocation.probabilities("terminal")
            allocation.record("terminal", name, utility=utility, complete_cost_s=cost * scale)
    assert allocations[0].probabilities("terminal") == pytest.approx(allocations[1].probabilities("terminal"))


@pytest.mark.parametrize("utility,cost", [(float("nan"), 1), (-1, 1), (3, 1), (1, 0), (1, float("inf"))])
def test_invalid_feedback_is_rejected(utility, cost):
    allocation = OperatorAllocation(("a",), reference_cost_s=2)
    allocation.probabilities("terminal")
    with pytest.raises(ValueError):
        allocation.record("terminal", "a", utility=utility, complete_cost_s=cost)


def test_window_forgets_old_credit():
    allocation = OperatorAllocation(("a", "b"), reference_cost_s=2, window=2, batch_size=1)
    for credit in (2, 0, 0):
        allocation.probabilities("terminal")
        allocation.record("terminal", "a", utility=credit, complete_cost_s=2)
    q = allocation.probabilities("terminal")
    assert q["a"] < q["b"]
    assert len(allocation.history["terminal"]["a"]) == 2


@pytest.mark.parametrize("fault", ["counter", "probability", "history"])
def test_invalid_saved_state_is_rejected(fault):
    allocation = OperatorAllocation(("a", "b"), reference_cost_s=2)
    allocation.probabilities("terminal")
    state = allocation.state()
    if fault == "counter":
        state["frozen_batch"] = 20
    elif fault == "probability":
        state["frozen_probabilities"]["terminal"]["joint"] = 0.3
    else:
        state["history"]["terminal"]["a"] = [(1, -2)]
    with pytest.raises(ValueError):
        OperatorAllocation.from_state(state)


class SelectedKernel:
    def __init__(self, selected):
        self.selected = selected
        self.generator = np.random.default_rng(123)

    def random(self):
        index = CHOICES.index(self.selected)
        return 0.1 if index == 0 else 0.2 + (index - 0.5) * 0.1

    def integers(self, *args):
        return self.generator.integers(*args)


@pytest.mark.parametrize("operator", CHOICES)
def test_every_original_kernel_retains_full_support_and_replays(operator):
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.1 for name in WORLD_RANDOM_BLOCKS}}
    child, record = propose_allocated(parent, q, beta=0.2, rng=SelectedKernel(operator))
    child.validate()
    assert record["allocation_operator"] == operator
    assert record["selected_probability"] == q[operator]
    blocks = WORLD_RANDOM_BLOCKS if operator == "joint" else (operator,)
    assert set(record["selected_coordinates"]) == set(blocks)
    replay = parent
    for name in blocks:
        assert record["selected_coordinates"][name] == list(range(getattr(parent, name).size))
        replay = replay.mutate(
            "scenario" if name == "scenario_uniform" else name,
            beta=0.2, seed=record["mutation_seeds"][name],
        )
    for name in WORLD_RANDOM_BLOCKS:
        assert np.array_equal(getattr(child, name), getattr(replay, name))
        if name not in blocks:
            assert np.array_equal(getattr(child, name), getattr(parent, name))


def test_selection_uniform_encodes_the_frozen_nonuniform_table():
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.05 for name in WORLD_RANDOM_BLOCKS}}
    q["c0_base_latent"] += 0.4
    _, record = propose_allocated(parent, q, beta=0.2, rng=np.random.default_rng(90))
    cumulative = np.cumsum([q[name] for name in CHOICES])
    index = np.searchsorted(cumulative, record["selection_uniform"], side="right")
    assert record["allocation_operator"] == CHOICES[index]
    assert record["probabilities"] == q


def test_missing_or_zero_probability_kernel_is_rejected():
    parent = WorldExogenousState.sample(1, seed=19, response_steps=3)
    q = {"joint": 0.2, **{name: 0.1 for name in WORLD_RANDOM_BLOCKS}}
    for broken in ({k: v for k, v in q.items() if k != "driver_latent"}, {**q, "driver_latent": 0}):
        with pytest.raises(ValueError):
            propose_allocated(parent, broken, beta=0.2, rng=np.random.default_rng(90))


# inD perturbation probabilities

def test_reference_only_move_removed_without_redistributing_joint():
    from ads.vector_planner.inD.effective_search import BLOCKS, EffectiveSearch

    for arm in ("adaptive", "uniform"):
        state = EffectiveSearch(arm, np.random.default_rng(1))
        for phase in ("progress", "terminal"):
            p = state.weights(phase)
            assert set(p) == {*BLOCKS, "joint"}
            assert p["joint"] == 0.2 and "reference" not in p
            for move in BLOCKS:
                assert p[move] == pytest.approx(0.8 / 3.0)
            for _ in range(8 if state.adaptive else 0):
                state.alloc.record(phase, "knots", utility=2.0, complete_cost_s=0.1)
            q = state.weights(phase)
            assert q["joint"] == 0.2 and sum(q.values()) == pytest.approx(1.0)
            assert (q["knots"] > p["knots"]) == (arm == "adaptive")
        assert state.next(np.random.default_rng(2), 1)[3] == "fresh"
