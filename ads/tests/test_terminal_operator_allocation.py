import json

import numpy as np
import pytest

from ads.search.terminal_operator_allocation import (
    CHOICES,
    OperatorAllocation,
    propose_allocated,
)
from hierarchical_world_model.src.randomness import WORLD_RANDOM_BLOCKS, WorldExogenousState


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
