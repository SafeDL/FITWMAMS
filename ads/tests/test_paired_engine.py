"""Integrated accounting and admission invariants with a small test world."""

import json

import numpy as np
import pytest

from ads.common.evaluation import WorldEvaluator
from ads.search.paired_audit import audit
from ads.search.paired_engine import (
    PairedConfig,
    PairedSearch,
    nearest_cached_candidates,
)
from ads.search.paired_state import ResourceCaps


class ConstantPlan:
    def predict(self, observation, deterministic=True):
        speed = float(np.linalg.norm(observation["scene"].states[0, 2:4]))
        return np.column_stack(
            (np.arange(1, 81) * 0.1 * speed, np.zeros((80, 2)))
        ).astype(np.float32), None


class AcceleratingPlan:
    def predict(self, observation, deterministic=True):
        return np.column_stack((np.arange(1, 81) * 0.1 * 45, np.zeros((80, 2)))).astype(
            np.float32
        ), None


def test_common_candidate_library_order_is_context_based_and_deduplicated():
    from ads.common.expert import Candidate

    a, b, c = Candidate(1, 20), Candidate(1, 15), Candidate(1, 25)
    cache = [
        (np.zeros(24), a, "second"),
        (np.ones(24), b, "third"),
        (np.zeros(24), a, "first"),
        (np.full(24, 2), c, "fourth"),
    ]
    assert nearest_cached_candidates(cache, np.zeros(24), 2) == [a, b]
    assert nearest_cached_candidates(cache, np.full(24, 2), 1) == [c]
    assert nearest_cached_candidates(cache, np.zeros(24), 0) == []


def test_complete_calls_are_journaled_and_only_safe_instances_enter_frontier(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path / "run",
        ResourceCaps(20, 3, 6, 149 * 9),
        config=PairedConfig(initial_samples=1, solver_cap=2),
    )
    archive = search.run()
    assert search.resources.used["ads_executions"] == 3
    assert search.resources.used["verification_executions"] == 3
    assert not archive.outputs  # Safe behavior is a stepping stone, not a failure.
    assert sum(len(v) for v in search.frontier.cells.values()) >= 1
    rows = [
        json.loads(s) for s in (tmp_path / "run/calls.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2 * len(search.resources.calls)
    for reserved, settled in zip(rows[::2], rows[1::2]):
        assert reserved["event"] == "reserved"
        assert settled["event"] == "settled"
        assert reserved["index"] == settled["index"]
    assert any(row["parent"] is not None for row in search.attempts)
    assert all(
        s.qualification.frontier for v in search.frontier.cells.values() for s in v
    )
    verified = audit(tmp_path / "run")
    assert verified["strict_explicit_provenance"]
    assert verified["resource_calls"] == len(search.resources.calls)
    journal = tmp_path / "run/attempts.jsonl"
    attempts = [json.loads(line) for line in journal.read_text().splitlines()]
    attempts[0]["reward"] = 1.0
    journal.write_text("\n".join(json.dumps(row) for row in attempts) + "\n")
    with pytest.raises(ValueError, match="marginal reward"):
        audit(tmp_path / "run")


def test_no_physics_reservation_means_no_unrecorded_ads_execution(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    search = PairedSearch(
        source,
        evaluator,
        world_factory,
        tmp_path / "run",
        ResourceCaps(20, 3, 6, 0),
        config=PairedConfig(initial_samples=1),
    )
    search.run()
    assert search.resources.used["generation_attempts"] == 1
    assert search.resources.used["ads_executions"] == 0
    assert not search.frontier.cells
    assert search.attempts[0]["status"] == "global_budget_exhausted_before_ads"


def test_incomplete_source_directory_is_never_silently_restarted(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    destination = tmp_path / "run"
    destination.mkdir()
    (destination / "state.json").write_text('{"status":"running"}')
    with pytest.raises(ValueError, match="explicit resume"):
        PairedSearch(
            source, evaluator, world_factory, destination, ResourceCaps(1, 1, 1, 149)
        )


def test_repeated_identity_keeps_first_archived_pair_for_training(
    source, instance, collision_factory, evt, tmp_path
):
    from ads.search.paired_materials import TensorSamples, collect_search_runs

    evaluator = WorldEvaluator(
        AcceleratingPlan(),
        "diffusion_planner",
        collision_factory,
        evt,
        dependency_scope="full",
    )
    search = PairedSearch(
        source,
        evaluator,
        collision_factory,
        tmp_path / "run",
        ResourceCaps(2, 2, 4, 149 * 6),
        config=PairedConfig(method="iid", initial_samples=1, solver_cap=2),
    )
    search._root = lambda: instance
    archive = search.run()
    assert len(archive.outputs) == 1
    key = next(iter(archive.outputs))
    assert search.output_paths[key].endswith("000000")
    assert search.parents[instance.instance_hash]["path"].endswith("000001")
    bank = collect_search_runs([tmp_path / "run"])
    assert len(bank["entries"]) == 1
    assert bank["entries"][0]["source_attempt"].endswith("000000")
    assert len(TensorSamples(bank)) > 0
    resumed = PairedSearch(
        source,
        evaluator,
        collision_factory,
        tmp_path / "run",
        ResourceCaps(2, 2, 4, 149 * 6),
        config=PairedConfig(method="iid", initial_samples=1, solver_cap=2),
        resume=True,
    )
    assert resumed.output_paths == search.output_paths
    assert resumed.resources.used == search.resources.used


@pytest.mark.parametrize("method", ["paired", "risk_subset", "semantic_qd"])
def test_committed_boundary_resume_preserves_rng_frontier_cache_and_cost(
    source, world_factory, evt, tmp_path, method
):
    from ads.common.instances import GeneratedSource

    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    caps = ResourceCaps(20, 4, 8, 149 * 12)
    config = PairedConfig(method=method, initial_samples=1, solver_cap=2)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path / "run", caps, config=config
    )
    search.step()
    search.step()
    previous_calls = len(search.resources.calls)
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
        tmp_path / "run",
        caps,
        config=config,
        resume=True,
    )
    assert resumed.resources.used == search.resources.used
    assert len(resumed.resources.calls) == previous_calls  # restoring does not execute
    assert resumed.scheduler.state() == search.scheduler.state()
    assert resumed.rng.bit_generator.state == search.rng.bit_generator.state
    assert resumed.risk_subset.state() == search.risk_subset.state()
    assert resumed.frontier.cells == search.frontier.cells
    checkpoint = json.loads((tmp_path / "run/state.json").read_text())
    assert resumed.active_runtime()["wall_s"] >= checkpoint["active_runtime"]["wall_s"]
    assert len(resumed.cache) == len(search.cache)
    resumed.run()
    assert resumed.resources.used["ads_executions"] == 4
    assert audit(tmp_path / "run")["status"] == "passed"
    elapsed = [row["active_search_wall_s"] for row in resumed.attempts]
    assert elapsed == sorted(elapsed)
    with pytest.raises(ValueError, match="configuration, policy, source stream"):
        PairedSearch(
            fresh_source,
            evaluator,
            world_factory,
            tmp_path / "run",
            caps,
            config=PairedConfig(method=method, initial_samples=1, solver_cap=3),
            resume=True,
        )


def test_mid_call_interruption_cannot_roll_back_or_reexecute_for_free(
    source, world_factory, evt, tmp_path
):
    evaluator = WorldEvaluator(
        ConstantPlan(), "diffusion_planner", world_factory, evt, dependency_scope="full"
    )
    caps = ResourceCaps(20, 4, 8, 149 * 12)
    config = PairedConfig(initial_samples=1, solver_cap=2)
    search = PairedSearch(
        source, evaluator, world_factory, tmp_path / "run", caps, config=config
    )
    search.step()

    def interrupted():
        raise ArithmeticError("simulated interruption after reservation")

    with pytest.raises(ArithmeticError):
        search.calls.call("witness", interrupted, physics_limit=149)
    journal = (tmp_path / "run/calls.jsonl").read_bytes()
    resources = (tmp_path / "run/resources.json").read_bytes()
    assert search.resources.pending is not None
    with pytest.raises(ValueError, match="fully committed audited attempt boundary"):
        PairedSearch(
            source,
            evaluator,
            world_factory,
            tmp_path / "run",
            caps,
            config=config,
            resume=True,
        )
    assert (tmp_path / "run/calls.jsonl").read_bytes() == journal
    assert (tmp_path / "run/resources.json").read_bytes() == resources
