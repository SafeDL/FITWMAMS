"""Sequential witnessed quality-diversity acquisition over the frozen world.

The existing subset engine is retained separately. This implementation exposes
matched QD/single-execution controls without changing the historical protocol.
"""

import json
import math
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from ads.common.instances import file_hash
from ads.common.nuplan.teacher import demonstration
from ads.common.physical_identity import SCHEMA as PHYSICAL_SCHEMA
from ads.common.physical_identity import physical_hash as hash_physical_trace
from ads.common.reporting import write_json
from ads.common.witness import (
    SAFE_STOP_SOLVER_SCHEMA,
    SOLVER_SCHEMA,
    WitnessSolution,
    execute_tracking,
    execute_witness,
    solve,
    valid_search_execution,
)
from ads.failure_search.paired_behavior import (
    BehaviorRules,
    describe,
    precontact_states,
)
from ads.failure_search.paired_mutation import (
    dependency_maps,
    propose,
    propose_standard,
)
from ads.failure_search.paired_resume import evaluator_identity, restore
from ads.failure_search.paired_runtime import (
    MeteredCalls,
    append_record,
    resource_header,
    save_trace,
)
from ads.failure_search.paired_state import (
    AttemptScheduler,
    BudgetExceeded,
    GainConfig,
    PairedFrontier,
    PairedSeed,
    Qualification,
    QualifiedArchive,
    ResourceLedger,
)
from ads.failure_search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.failure_search.paired_supervision import (
    TENSOR_SCHEMA,
    SupervisionRules,
    save_tensors,
    summarize,
)
from ads.failure_search.rss import AUDIT_SCHEMA, PARAMETER_ID
from ads.failure_search.semantic_strata import (
    StratumPopulation,
    StratumScheduler,
    instance_semantics,
)
from ads.failure_search.terminal_operator_allocation import (
    DualFeedback,
    OperatorAllocation,
    propose_allocated,
)
from hierarchical_world_model.src.randomness import (
    WORLD_RANDOM_BLOCKS,
    WorldExogenousState,
)

METHODS = (
    "paired",
    "iid",
    "semantic_qd",
    "risk_subset",
    "single_execution",
    "no_parent_reuse",
    "single_mask",
    "failure_only_reward",
    "stratified_uniform",
    "stratified_adaptive",
)


@dataclass(frozen=True)
class PairedConfig:
    method: str = "paired"
    initial_samples: int = 1024
    beta: float = 0.2
    solver_cap: int = 128
    cache_candidates: int = 8
    window: int = 32
    epsilon: float = 0.15
    root_fraction: float = 0.2
    seed: int = 20260926
    elite_fraction: float = 0.1
    standard_joint_fraction: float = 0.2
    semantic_trial: bool = False
    supported_strata: tuple = ()
    stratum_reference_cost_s: float = 0.0
    operator_feedback: bool = False
    terminal_expansion: bool = False
    root_exploration_slots: int = 0
    probe_parent_feedback: bool = False
    dual_feedback: bool = False
    feedback_kind: str = "qualified"
    allow_safe_stop: bool = False
    generation_physics_limit: int = 0

    def __post_init__(self):
        if self.method not in METHODS or self.initial_samples < 1:
            raise ValueError("invalid method or initial sample count")
        if (
            not 0 < self.beta <= 1
            or not 1 <= self.solver_cap <= 128
            or self.cache_candidates < 0
            or not 0 <= self.standard_joint_fraction <= 1
            or self.generation_physics_limit < 0
        ):
            raise ValueError("invalid pCN scale, solver or cache cap")
        if self.method.startswith("stratified_") and (
            not self.semantic_trial or not self.supported_strata
        ):
            raise ValueError(
                "stratified search needs the trial contract and P0 support"
            )
        if self.feedback_kind not in ("qualified", "collision"):
            raise ValueError("unknown operator reward")
        if self.root_exploration_slots and (not self.terminal_expansion or not 0 < self.root_exploration_slots < 16):
            raise ValueError("root exploration requires a terminal population with spare slots")
        if self.probe_parent_feedback and (not self.root_exploration_slots or not self.operator_feedback or self.dual_feedback):
            raise ValueError("parent-conditioned probe feedback requires root slots and qualified operator allocation")
        if (self.terminal_expansion or self.dual_feedback) and (
            not self.semantic_trial or self.method != "risk_subset"
        ):
            raise ValueError("adaptive subset mechanisms require the global trial contract")
        if self.feedback_kind == "collision" and not (self.dual_feedback and self.operator_feedback):
            raise ValueError("collision feedback requires paired reward accounting")
        if self.operator_feedback and (
            not self.semantic_trial
            or self.method not in ("risk_subset", "stratified_uniform", "stratified_adaptive")
            or self.standard_joint_fraction != 0.2
        ):
            raise ValueError("qualified operator credit requires the shared semantic trial kernels")


def trace_summary(result):
    """Fixed normalized geometry used only for representatives/cache ordering."""
    states = result.states
    indices = [0, len(states) - 1]
    summary = []
    for index in indices:
        relative = states[index, 1:, :4] - states[index, :1, :4]
        relative = relative / np.array((80, 8, 20, 10))
        relative[~result.instance.event.valid[1:]] = 0
        summary.extend(relative.reshape(-1).tolist())
    return tuple(summary)


def physical_hash(result):
    return hash_physical_trace(result.instance, result.states, result.controls)


def nearest_cached_candidates(cache, summary, count):
    """Common own-library ordering for search and ordinary adaptation."""
    if not count:
        return []
    context = np.asarray(summary[:24])
    ordered = sorted(
        cache, key=lambda row: (float(np.linalg.norm(context - row[0])), row[2])
    )
    candidates = []
    for _, candidate, _ in ordered:
        if candidate not in candidates:
            candidates.append(candidate)
        if len(candidates) >= count:
            break
    return candidates


class PairedSearch:
    def __init__(
        self,
        source,
        evaluator,
        factory,
        directory,
        caps,
        *,
        config=None,
        gain_config=None,
        behavior_rules=None,
        supervision_rules=None,
        resume=False,
        protocol_sha256=None,
    ):
        self._started_wall, self._started_cpu = time.perf_counter(), time.process_time()
        self._active_wall_offset, self._active_cpu_offset = 0.0, 0.0
        self.source, self.evaluator, self.factory = source, evaluator, factory
        self.directory = Path(directory)
        self.config = PairedConfig() if config is None else config
        self.algorithm = evaluator.algorithm
        if self.algorithm == "carl" and not self.config.allow_safe_stop:
            raise ValueError("CaRL command qualification requires the full-window safety rule")
        if self.algorithm == "carl":
            from ads.carl.witness import SCHEMA as tensor_schema
        else:
            tensor_schema = TENSOR_SCHEMA
        self.behavior_rules = (
            BehaviorRules() if behavior_rules is None else behavior_rules
        )
        self.supervision_rules = (
            SupervisionRules() if supervision_rules is None else supervision_rules
        )
        existing = self.directory.exists() and any(self.directory.iterdir())
        if existing and not resume:
            raise ValueError(
                "new search requires an empty directory; use explicit resume=True at an audited attempt boundary"
            )
        if getattr(evaluator, "dependency_scope", None) != "full":
            raise ValueError(
                "paired acquisition requires all-actor full-window dependency logging"
            )
        gain = GainConfig() if gain_config is None else gain_config
        if self.config.semantic_trial and not self.config.root_exploration_slots:
            gain = GainConfig(
                saturation=2**63 - 1, quantity=1, behavior=0, supervision=0
            )
        if self.config.method in ("single_execution", "failure_only_reward"):
            gain = GainConfig(
                saturation=2**63 - 1,
                quantity=gain.quantity,
                behavior=gain.behavior,
                supervision=0,
            )
        self.archive, self.frontier = QualifiedArchive(gain), PairedFrontier()
        self.scheduler = AttemptScheduler(
            window=self.config.window,
            epsilon=self.config.epsilon,
            root_fraction=self.config.root_fraction,
            seed=self.config.seed,
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.resources = ResourceLedger(caps)
        self.calls = MeteredCalls(self.resources, self.directory)
        self.parents, self.cache, self.attempts = {}, [], []
        self.output_paths = {}
        self.completed_initial = 0
        self.risk_subset = (TerminalSetPopulation if self.config.terminal_expansion
                            else RiskSubsetPopulation)(self.config.elite_fraction)
        if self.config.terminal_expansion:
            self.risk_subset.exploration_slots = self.config.root_exploration_slots
        self.dual_feedback = DualFeedback() if self.config.dual_feedback else None
        self.scores = {}
        self.strata = {
            h: StratumPopulation(elite_fraction=self.config.elite_fraction)
            for h in self.config.supported_strata
        }
        self.stratum_scheduler = StratumScheduler(
            self.config.supported_strata,
            adaptive=self.config.method == "stratified_adaptive",
            window=self.config.window,
            epsilon=self.config.epsilon,
        )
        self.stratum_scheduler.reference_cost = (
            self.config.stratum_reference_cost_s or None
        )
        self.global_root_ads = 0
        self.operator_allocation = None
        configuration = {
            "config": asdict(self.config),
            "caps": asdict(caps),
            "gains": asdict(gain),
            "behavior_rules": asdict(self.behavior_rules),
            "supervision_rules": asdict(self.supervision_rules),
            "assets": source.assets,
            "source_contract": {
                key: getattr(source, key)
                for key in ("master_seed", "purpose", "stream", "source_kind")
            },
            "evaluation_contract": evaluator_identity(evaluator),
            "rss_required": True,
            "rss_parameter_id": PARAMETER_ID,
            "rss_schema": AUDIT_SCHEMA,
            "physical_identity_schema": PHYSICAL_SCHEMA,
            "supervision_tensor_schema": tensor_schema,
            "witness_solver_schema": SAFE_STOP_SOLVER_SCHEMA if self.config.allow_safe_stop else SOLVER_SCHEMA,
            "status": (
                "formal_frozen_protocol"
                if protocol_sha256
                else "development_configuration_not_formal_freeze"
            ),
            "protocol_sha256": protocol_sha256,
        }
        root = Path(__file__).resolve().parents[2]
        names = (
            "failure_search/paired_engine.py",
            "failure_search/paired_state.py",
            "failure_search/paired_resume.py",
            "failure_search/paired_behavior.py",
            "failure_search/paired_mutation.py",
            "failure_search/paired_subset.py",
            "failure_search/paired_supervision.py",
            "failure_search/paired_runtime.py",
            "failure_search/semantic_strata.py",
            "failure_search/terminal_operator_allocation.py",
            "common/witness.py",
            "common/environment.py",
            "common/control.py",
            "common/evaluation.py",
            "failure_search/rss.py",
            "common/physical_identity.py",
            "common/instances.py",
            "common/randomness.py",
            "common/world.py",
            "common/observations.py",
            "common/safety.py",
            "common/expert.py",
            "failure_search/paired_audit.py",
            "diffusion_planner/label_tracking.py",
            "common/nuplan/teacher.py",
            "common/nuplan/features.py",
            "common/nuplan/policy.py",
        )
        if self.algorithm == "carl":
            names += ("carl/witness.py", "carl/upstream/model.py", "carl/upstream/distributions.py",
                      "carl/upstream/config.py")
        configuration["implementation"] = {
            name: file_hash(root / "ads" / name) for name in names
        }
        path = self.directory / "configuration.json"
        if existing:
            saved = json.loads(path.read_text())
            # JSON round-trips tuples to lists, so normalize the proposed contract.
            if saved != json.loads(json.dumps(configuration)):
                raise ValueError(
                    "resume configuration, policy, source stream or implementation changed"
                )
            restore(self)
        else:
            write_json(path, configuration)

    def _root(self):
        index = self.source.index
        seed, root = self.source.prior_identity(index)
        self.source.index += 1
        self.source.draw_indices[root] = index
        return self.source._materialise(
            WorldExogenousState.sample(1, seed=seed), [root], [None], [None]
        )[0]

    def _branches(self):
        branches = {}
        for cell, slots in sorted(self.frontier.cells.items()):
            for operator in ("contrast", "general", "joint"):
                eligible = []
                for seed in slots:
                    data = self.parents[seed.instance_id]
                    maps = data["maps"]
                    single = self.config.method in ("single_execution", "single_mask")
                    if operator != "contrast" or (
                        any(maps["single"].values())
                        if single
                        else maps["contrast_available"]
                    ):
                        eligible.append(seed.instance_id)
                if eligible:
                    branches[cell + "/" + operator] = (operator, eligible)
        return branches

    def _select(self):
        if self.config.semantic_trial:
            if (
                self.completed_initial < self.config.initial_samples
                or self.config.method == "iid"
                or self.global_root_ads
                < math.ceil(
                    (self.resources.used["ads_executions"] + 1)
                    * self.config.root_fraction
                )
            ):
                return "new_root", None, None
            if self.config.method.startswith("stratified_"):
                h = self.stratum_scheduler.choose(self.rng)
                parent = self.strata[h].parent()
                return "stratum/" + h, parent, "standard" if parent else None
            if self.config.method == "risk_subset":
                self.risk_subset.start(self.scores, self.rng)
                parent = self.risk_subset.parent()
                return (
                    ("risk_subset/chain", parent, "standard")
                    if parent
                    else ("new_root", None, None)
                )
            if self.config.method == "semantic_qd":
                if not self.frontier.cells:
                    return "new_root", None, None
                cells = sorted(self.frontier.cells)
                cell = cells[int(self.rng.integers(len(cells)))]
                return (
                    cell + "/standard",
                    self.frontier.cells[cell][0].instance_id,
                    "standard",
                )
        if (
            self.config.method == "risk_subset"
            and self.completed_initial >= self.config.initial_samples
        ):
            self.risk_subset.start(self.scores, self.rng)
            if self.risk_subset.current:
                branch = self.scheduler.choose(["risk_subset/chain"])
                if branch == "new_root":
                    return branch, None, None
                return branch, self.risk_subset.parent(), "standard"
        if (
            self.completed_initial < self.config.initial_samples
            or self.config.method == "iid"
            or not self.frontier.cells
        ):
            return "new_root", None, None
        if self.config.method == "semantic_qd":
            if self.rng.random() < self.config.root_fraction:
                return "new_root", None, None
            cells = sorted(self.frontier.cells)
            cell = cells[int(self.rng.integers(len(cells)))]
            parent = self.frontier.cells[cell][0].instance_id
            return cell + "/standard", parent, "standard"
        branches = self._branches()
        branch = self.scheduler.choose(branches)
        if branch == "new_root":
            return branch, None, None
        operator, eligible = branches[branch]
        parent = eligible[int(self.rng.integers(len(eligible)))]
        return branch, parent, operator

    def _conditional_root(self, stratum):
        records = []
        for _ in range(64):
            if (
                self.resources.used["generation_attempts"]
                >= self.resources.caps.generation_attempts
            ):
                break
            instance = self.calls.call(
                "generation",
                self._root,
                physics_limit=self.config.generation_physics_limit,
                generation_counter=lambda: self.source.generation_physics_steps,
            )
            actual = instance_semantics(instance)["stratum"] if instance else None
            records.append(
                {
                    "instance_id": instance.instance_hash if instance else None,
                    "actual_stratum": actual,
                    "rejection": (
                        self.source.rejections[-1] if instance is None else None
                    ),
                }
            )
            if actual == stratum:
                return instance, records
        return None, records

    def _candidate_cache(self, original):
        return nearest_cached_candidates(
            self.cache, trace_summary(original), self.config.cache_candidates
        )

    def _checkpoint(self, status):
        write_json(
            self.directory / "state.json",
            {
                "status": status,
                "attempt_count": len(self.attempts),
                "attempt_journal": "attempts.jsonl",
                "resources": resource_header(self.resources),
                "active_runtime": self.active_runtime(),
                "scheduler": self.scheduler.state(),
                "rng_state": self.rng.bit_generator.state,
                "source_index": self.source.index,
                "completed_initial": self.completed_initial,
                "risk_subset": self.risk_subset.state(),
                "semantic_strata": {h: p.state() for h, p in self.strata.items()},
                "stratum_scheduler": self.stratum_scheduler.state(),
                "global_root_ads": self.global_root_ads,
                "operator_allocation": (
                    self.operator_allocation.state() if self.operator_allocation else None
                ),
                "dual_feedback": self.dual_feedback.state() if self.dual_feedback else None,
                "frontier": {
                    k: [s.instance_id for s in v]
                    for k, v in self.frontier.cells.items()
                },
                "outputs": {k: s.instance_id for k, s in self.archive.outputs.items()},
                "output_paths": dict(self.output_paths),
                "objective": self.archive.objective,
                "known_behavior_cells": dict(self.archive.cells),
                "unique_supervision_sequences": len(self.archive.exact_supervision),
                "supervision_conditions": len(self.archive.conditions),
            },
        )

    def active_runtime(self):
        return {
            "wall_s": self._active_wall_offset
            + time.perf_counter()
            - self._started_wall,
            "cpu_s": self._active_cpu_offset + time.process_time() - self._started_cpu,
        }

    def step(self):
        started, cpu_started = time.perf_counter(), time.process_time()
        call_start = len(self.resources.calls)
        selection_rng = self.rng.bit_generator.state
        branch, parent_id, operator = self._select()
        parent = self.parents.get(parent_id)
        proposal_record = None
        operator_feedback = None
        qualified_seed = None
        collision_utility = 0.0
        dual_record = None
        target_stratum = (
            branch.split("/", 1)[1] if branch.startswith("stratum/") else None
        )
        executed = False
        if parent is None:
            materialise = self._root
        else:
            if operator == "standard":
                if self.dual_feedback is not None:
                    tables, delta = self.dual_feedback.tables(self.stratum_scheduler.reference_cost)
                    phase = "terminal" if self.risk_subset.threshold == 1 else "progress"
                    dual_record = dict(phase=phase, threshold_before=self.risk_subset.threshold, tables=tables, probability_difference=delta)
                    if self.config.operator_feedback:
                        self.operator_allocation = self.dual_feedback.allocators[self.config.feedback_kind]
                if self.config.operator_feedback:
                    threshold = (
                        self.strata[target_stratum].threshold
                        if target_stratum else self.risk_subset.threshold
                    )
                    population_threshold = threshold
                    probe_parent = (self.config.probe_parent_feedback and threshold == 1
                                    and self.scores[parent_id] < 1)
                    if probe_parent:
                        threshold = self.scores[parent_id]
                    phase = "terminal" if threshold == 1 else "progress"
                    if self.operator_allocation is None:
                        self.operator_allocation = OperatorAllocation(
                            WORLD_RANDOM_BLOCKS,
                            reference_cost_s=self.stratum_scheduler.reference_cost,
                        )
                    omega, proposal_record = propose_allocated(
                        parent["instance"].event.exogenous_state,
                        self.operator_allocation.probabilities(phase),
                        beta=self.config.beta, rng=self.rng,
                    )
                    operator_feedback = dict(
                        phase=phase, threshold_before=threshold,
                        batch=self.operator_allocation.completed_mutations
                        // self.operator_allocation.batch_size,
                    )
                    if self.config.probe_parent_feedback:
                        operator_feedback.update(population_threshold_before=population_threshold,
                                                 probe_parent=probe_parent)
                else:
                    omega, proposal_record = propose_standard(
                        parent["instance"].event.exogenous_state,
                        beta=self.config.beta,
                        rng=self.rng,
                        joint_fraction=self.config.standard_joint_fraction,
                    )
            else:
                omega, proposal_record = propose(
                    parent["instance"].event.exogenous_state,
                    operator,
                    parent["maps"],
                    beta=self.config.beta,
                    rng=self.rng,
                    single_execution=self.config.method == "single_execution"
                    or (self.config.method == "single_mask" and operator == "contrast"),
                )
            materialise = partial(self.source.mutation, parent["instance"], omega, operator)
        conditional_draws = None
        if parent is None and target_stratum:
            instance, conditional_draws = self._conditional_root(target_stratum)
        else:
            instance = self.calls.call(
                "generation",
                materialise,
                physics_limit=self.config.generation_physics_limit,
                generation_counter=lambda: self.source.generation_physics_steps,
            )
        row = {
            "attempt": len(self.attempts),
            "branch": branch,
            "parent": parent_id,
            "proposal": proposal_record,
            "instance_id": None,
            "reward": 0.0,
            "scheduling_reward": 0.0,
        }
        if conditional_draws is not None:
            row["conditional_root_draws"] = conditional_draws
        if operator_feedback is not None:
            row["operator_feedback"] = operator_feedback
        if instance is None:
            row["status"] = (
                "conditional_root_missed"
                if conditional_draws is not None
                else "generation_rejected"
            )
            if conditional_draws is None:
                row["rejection"] = self.source.rejections[-1]
        else:
            identity = instance.instance_hash
            # A repeated identity still incurs the newly executed calls. It does
            # not borrow its earlier qualification or inflate output counts.
            directory = self.directory / "attempts" / f"{len(self.attempts):06d}"
            directory.mkdir(parents=True, exist_ok=True)
            instance.save(directory / "instance.npz")
            row["instance_id"] = identity
            row["input_semantics"] = instance_semantics(instance)
            try:
                original = self.calls.call(
                    "ads",
                    lambda: self.evaluator(instance),
                    instance_id=identity,
                    physics_limit=len(instance.event.soft_reference),
                )
                if self.config.dual_feedback:
                    row["original"] = original.record
                executed = True
                if branch == "new_root":
                    self.global_root_ads += 1
                if parent is None:
                    self.completed_initial += 1
                save_trace(directory, "original", original)
                behavior = describe(
                    precontact_states(original),
                    instance.event,
                    rules=self.behavior_rules,
                )
                row["behavior"] = behavior
                failed = bool(original.record["collision"])
                valid = bool(original.record["environment_valid"])
                if self.config.allow_safe_stop and valid and failed:
                    valid = valid_search_execution(instance, original.states, original.diagnostics, failed)
                if self.dual_feedback is not None:
                    valid_failure = valid and failed
                    digest = physical_hash(original)
                    row["prequalification"] = dict(valid_failure=valid_failure, physical_hash=digest)
                    if valid_failure:
                        collision_utility = self.dual_feedback.collision_reward(
                            digest, behavior["cell"], behavior["known"]
                        )
                count = {"witness": 0, "tracking": 0}

                def execute(candidate):
                    value = self.calls.call(
                        "witness",
                        lambda: execute_witness(instance, self.factory, candidate,
                                                allow_stop=self.config.allow_safe_stop),
                        instance_id=identity,
                        physics_limit=len(instance.event.soft_reference),
                    )
                    count["witness"] += 1
                    return value

                def track(witness):
                    if self.algorithm == "carl":
                        from ads.carl.witness import execute_commands

                        replay = partial(execute_commands, instance, self.factory, witness.execution.candidate)
                    else:
                        replay = partial(
                            execute_tracking, instance, self.factory, witness, allow_stop=self.config.allow_safe_stop
                        )
                    value = self.calls.call(
                        "tracking",
                        replay,
                        instance_id=identity,
                        physics_limit=len(instance.event.soft_reference),
                    )
                    count["tracking"] += 1
                    return value

                parent_candidate = (
                    parent["witness"].execution.candidate
                    if parent is not None
                    else None
                )
                if self.config.method in ("no_parent_reuse", "semantic_qd", "iid"):
                    parent_candidate = None
                if self.config.semantic_trial:
                    parent_candidate = None
                solution = solve(
                    instance,
                    failed=failed,
                    execute=execute,
                    track=track,
                    parent=parent_candidate,
                    cached=self._candidate_cache(original),
                    cap=self.config.solver_cap,
                ) if valid else WitnessSolution(None, None, [], "invalid_execution")
                row.update(
                    status=solution.status,
                    original=original.record,
                    calls=count,
                    solver_attempts=[
                        {**a, "candidate": asdict(a["candidate"])}
                        for a in solution.attempts
                    ],
                )
                safe = solution.witness is not None and solution.witness.success
                q = Qualification(
                    valid,
                    failed,
                    safe,
                    solution.qualified if failed else None,
                )
                material = None
                if q.frontier:
                    save_trace(directory, f"witness_{count['witness'] - 1:03d}", solution.witness)
                if q.output:
                    save_trace(directory, f"tracking_{count['tracking'] - 1:03d}", solution.tracking)
                    path = directory / "supervision.npz"
                    if self.algorithm == "carl":
                        from ads.carl.witness import save_commands, summarize_commands

                        samples = solution.tracking.samples
                        material = summarize_commands(samples)
                        row["supervision_tensors"] = save_commands(path, samples)
                    else:
                        samples = demonstration(
                            instance, solution.witness.states, "diffusion_planner"
                        )
                        material = summarize(samples, self.supervision_rules)
                        row["supervision_tensors"] = save_tensors(path, samples)
                    write_json(directory / "supervision.json", material)
                row["qualification"] = asdict(q)
                if q.frontier:
                    maps = dependency_maps(
                        instance.event.exogenous_state,
                        original.record,
                        solution.witness.dependencies,
                        solution.tracking.dependencies if solution.tracking else None,
                    )
                    seed = PairedSeed(
                        identity,
                        instance.root_sample_id,
                        physical_hash(original),
                        behavior["cell"],
                        behavior["known"],
                        original.score,
                        trace_summary(original),
                        q,
                        material["sequence_near"] if material else "",
                        material["sequence_exact"] if material else "",
                        frozenset(material["conditions"]) if material else frozenset(),
                    )
                    qualified_seed = seed
                    self.scores[identity] = seed.score
                    if self.config.root_exploration_slots:
                        self.risk_subset.register_context(identity, seed.root_id, seed.score)
                    if self.config.terminal_expansion and q.output:
                        self.risk_subset.register(identity, seed.failure_hash)
                    first_output = (
                        q.output and seed.failure_hash not in self.archive.outputs
                    )
                    new_cell = (
                        seed.known_behavior and seed.cell not in self.archive.cells
                    )
                    row["reward"] = self.archive.insert(seed)
                    row["scheduling_reward"] = float(first_output) * (1 + int(new_cell))
                    if self.config.root_exploration_slots:
                        row["scheduling_reward"] = min(2., row["reward"])
                    if first_output:
                        # Later executions of the same input may find another
                        # safe control. The first archived pair stays immutable.
                        self.output_paths[seed.failure_hash] = str(directory.resolve())
                    self.parents[identity] = {
                        "instance": instance,
                        "witness": solution.witness,
                        "maps": maps,
                        "path": str(directory),
                    }
                    self.frontier.insert(seed)
                    if self.config.method == "semantic_qd":
                        self.frontier.cells[seed.cell] = self.frontier.cells[seed.cell][
                            :1
                        ]
                    self.cache.append(
                        (
                            np.asarray(seed.summary[:24]),
                            solution.witness.execution.candidate,
                            identity,
                        )
                    )
                    row["maps"] = maps
            except BudgetExceeded as error:
                row["status"] = "global_budget_exhausted_before_ads"
                row["exhausted_resource"] = str(error)
        if self.config.semantic_trial and self.config.method.startswith("stratified_"):
            actual = row.get("input_semantics", {}).get("stratum")
            h = target_stratum or actual
            if h in self.strata:
                row["stratum_threshold_before"] = self.strata[h].threshold
                candidate = qualified_seed if actual == h else None
                accepted = self.strata[h].observe(
                    candidate.instance_id if candidate else None,
                    score=candidate.score if candidate else 0.0,
                    parent=parent_id,
                    executed=executed,
                    scores=self.scores,
                    rng=self.rng,
                )
                row["chain_accepted"] = accepted
                row["stratum_state_after"] = self.strata[h].state()
                if accepted and parent_id and not candidate.qualification.failed:
                    row["scheduling_reward"] += 0.1 * max(
                        0, candidate.score - self.scores[parent_id]
                    )
            else:
                row["chain_accepted"] = False
        if (operator_feedback is not None or dual_record is not None) and self.config.method == "risk_subset":
            accepted = bool(
                qualified_seed is not None
                and qualified_seed.score >= (operator_feedback["threshold_before"] if operator_feedback else self.risk_subset.threshold)
            )
            if operator_feedback is not None:
                operator_feedback["risk_chain_accepted"] = accepted
            if dual_record is not None:
                dual_record["risk_chain_accepted"] = accepted
            if accepted and not qualified_seed.qualification.failed:
                weak = 0.1 * max(0, qualified_seed.score - self.scores[parent_id])
                row["scheduling_reward"] += weak
                collision_utility += weak
        if self.config.dual_feedback:
            row["collision_reward"] = collision_utility
            row["selection_rng"] = selection_rng
            row["population_rng_before"] = self.rng.bit_generator.state
        if self.config.method == "risk_subset":
            self.risk_subset.observe(
                qualified_seed.instance_id if qualified_seed else None,
                chain=branch == "risk_subset/chain",
                scores=self.scores,
                rng=self.rng,
            )
            row["risk_subset"] = self.risk_subset.state()
        row["complete_attempt_wall_s"] = max(time.perf_counter() - started, 1e-9)
        row["complete_attempt_cpu_s"] = time.process_time() - cpu_started
        row["active_search_wall_s"] = self.active_runtime()["wall_s"]
        calls = self.resources.calls[call_start:]
        row["call_indices"] = [c["index"] for c in calls]
        overhead_wall = max(
            0.0, row["complete_attempt_wall_s"] - sum(c["wall_s"] for c in calls)
        )
        overhead_cpu = max(
            0.0, row["complete_attempt_cpu_s"] - sum(c["cpu_s"] for c in calls)
        )
        self.resources.used["overhead_wall_s"] += overhead_wall
        self.resources.used["overhead_cpu_s"] += overhead_cpu
        self.scheduler.record(branch, row["reward"], row["complete_attempt_wall_s"])
        if target_stratum:
            self.stratum_scheduler.record(
                target_stratum, row["scheduling_reward"], row["complete_attempt_wall_s"]
            )
        if (
            self.config.semantic_trial
            and self.stratum_scheduler.reference_cost is None
            and self.completed_initial >= self.config.initial_samples
        ):
            costs, pending = [], 0.0
            for initial in self.attempts + [row]:
                pending += initial["complete_attempt_wall_s"]
                if "original" in initial:
                    costs.append(pending)
                    pending = 0.0
            self.stratum_scheduler.reference_cost = float(np.median(costs))
        if dual_record is not None:
            proposal = row["proposal"]
            selected = proposal.get("allocation_operator") or (
                "joint" if proposal["kernel_kind"] == "joint"
                else next(iter(proposal["selected_coordinates"]))
            )
            dual_record.update(qualified_utility=row["scheduling_reward"],
                               collision_utility=collision_utility, operator=selected)
            row["dual_feedback"] = dual_record
            self.dual_feedback.record(phase, selected, row["scheduling_reward"],
                                      collision_utility, row["complete_attempt_wall_s"])
        if operator_feedback is not None:
            operator_feedback["utility"] = (collision_utility if self.config.feedback_kind == "collision"
                                             else row["scheduling_reward"])
        if operator_feedback is not None and dual_record is None:
            self.operator_allocation.record(
                operator_feedback["phase"], proposal_record["allocation_operator"],
                utility=row["scheduling_reward"],
                complete_cost_s=row["complete_attempt_wall_s"],
            )
        self.attempts.append(row)
        append_record(self.directory / "attempts.jsonl", row)
        self._checkpoint("running")
        return row

    def run(self, *, progress=None, stop_ads=None):
        while (
            self.resources.used["ads_executions"] < self.resources.caps.ads_executions
            and self.resources.used["generation_attempts"]
            < self.resources.caps.generation_attempts
        ):
            if (
                self.resources.used["verification_executions"]
                >= self.resources.caps.verification_executions
            ):
                break
            try:
                row = self.step()
            except BudgetExceeded:
                break
            if progress:
                progress(row)
            if stop_ads is not None and self.resources.used["ads_executions"] >= stop_ads:
                self._checkpoint("budget_complete")
                return self.archive
            if row["status"] in (
                "global_budget_exhausted",
                "global_budget_exhausted_before_ads",
            ):
                break
        self._checkpoint("budget_complete")
        return self.archive
