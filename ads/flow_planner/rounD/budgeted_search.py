"""Shared cost accounting and causal witness execution for rounD search."""

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.instances import file_hash, json_hash
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.flow_planner.rounD.cohorts import physical_key
from ads.flow_planner.rounD.experiment_paths import ROOT
from ads.flow_planner.policy import FlowPlannerCandidate
from ads.flow_planner.rounD.gate_a import make_world, world_setup
from ads.flow_planner.rounD.gate_a_flow import observe
from ads.flow_planner.rounD.gate_a_panel import load_entry
from ads.flow_planner.rounD.initial_states import METHODS, REPETITIONS, outcome, run_ads
from ads.flow_planner.rounD.observed_witness import ResponseScene, earlier_reached_start, solve, starts_for
from ads.flow_planner.rounD.rollout import save_rollout, write_labels
from ads.flow_planner.rounD.root_pool import Latents, decode, draw_latents, scene_file
from ads.flow_planner.rounD.search_allocation import RootBalancedPopulation
from ads.flow_planner.rounD.search_exclusions import forbidden_identities
from ads.flow_planner.rounD.search_roots import STEPS, previews
from ads.flow_planner.rounD.witness_gate import PER_START, failure_geometry
from ads.search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.search.terminal_operator_allocation import OperatorAllocation
from ads.search.trajectory_diversity import RADII_M, cover_order, distance, representation
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.interaction_evaluation import known_context
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_experiment_json

CREDITS = 450_000
WITNESS_CAP = 3 * PER_START
BATCH = 12
OPERATORS = ("structure", "initial", "knots", "reference")


def population(method):
    if method == "uniform_subset":
        return RiskSubsetPopulation(.20)
    if method == "adaptive_basic":
        return TerminalSetPopulation(.20, exploration_slots=0)
    return RootBalancedPopulation(.20, exploration_slots=5)


def mutate(ancestor, operator, random):
    def mix(source):
        beta = .35
        return np.sqrt(1 - beta**2) * source + beta * random.standard_normal(source.shape, dtype=np.float32)

    if operator == "structure":
        return replace(ancestor, structure=float(random.random()), size=float(random.random()))
    if operator == "initial":
        return replace(ancestor, initial=mix(ancestor.initial))
    if operator == "knots":
        return replace(ancestor, knots=mix(ancestor.knots))
    if operator == "joint":
        return Latents(float(random.random()), float(random.random()), mix(ancestor.initial), mix(ancestor.knots))
    return ancestor


def score(row):
    if not row["background_valid"]:
        return 0.
    if row["terminal"] is not None and not row["qualified_failure"]:
        return .97
    return row["score"]


def shape(path):
    with np.load(path, allow_pickle=False) as sample:
        prefix = sample["trace"][:-1]
        return representation(prefix, sample["present"][:len(prefix)].any(axis=0))


def geometry_row(row):
    return shape(ROOT / row["directory"] / "official.npz")


def summaries(rows):
    found = [row for row in rows if row.get("qualified_failure")]
    stats = []
    for label in ("collision", "pure_offroad", "all"):
        accepted = [r for r in found if label == "all" or r["failure_type"] == label]
        quantities = Counter(r["root_id"] for r in accepted)
        representations = [geometry_row(row) for row in accepted]
        matrix = np.zeros((len(accepted), len(accepted)))
        for i, left in enumerate(representations):
            for j, right in enumerate(representations[:i]):
                matrix[i, j] = matrix[j, i] = distance(left, right)
        _, radii = cover_order(matrix, [r["outcome_hash"] for r in accepted])
        known = {(r["maneuver"], r["context"]) for r in accepted if r["context"] != "omitted_or_not_entered"}
        stats.append({"endpoint": label, "deduplicated_outputs": len(accepted), "roots": len(quantities),
                      "maximum_root_fraction": max(quantities.values(), default=0) / max(1, len(accepted)),
                      "known_contexts": len(known), **{f"cover_{r:g}m": int(np.sum(np.asarray(radii) > r)) for r in RADII_M}})
    return stats


def original(entries, policy, repetition):
    seed = named_stream(SEED, "rounD_paired_search", repetition)
    cases = []
    for item in entries:
        entry, scene, ref = load_entry(item)
        cases.append((dict(entry, policy_seed=seed, policy_random_id=item["root_id"]), scene, ref))
    return run_ads(cases, policy), cases


def dispatch(entries, worlds, folder, seen, remaining, pool):
    records, jobs = [], []
    for (item, scene, reference), world in zip(entries, worlds, strict=True):
        row = outcome(item, world)
        records.append(row)
        if row["terminal"] is not None:
            row["collision_family"], _ = failure_geometry(scene, world.valid_trace(), world.present,
                row["terminal"], row["failure_type"] == "collision")
        if row["terminal"] is None or not row["background_valid"] or row["outcome_hash"] in seen:
            continue
        seen = seen | {row["outcome_hash"]}
        jobs.append((len(records) - 1, item, scene, reference, world))
    budget = min(WITNESS_CAP, remaining // max(1, len(jobs)))
    if budget < 2 * STEPS:
        return records
    payload = []
    for index, item, scene, reference, world in jobs:
        case = folder / item["instance_id"]
        case.mkdir(exist_ok=True)
        sealed = scene_file({k: v for k, v in item.items() if k != "history"}, scene, reference, case)
        save_rollout(case / "official.npz", world)
        payload.append((sealed, records[index], str(case), budget))
    for (index, *_), row in zip(jobs, pool.map(check_witness, payload, chunksize=1), strict=True):
        records[index] = row
    return records


def check_witness(job):
    item, row, directory, budget = job
    _, scene, reference = load_entry(item)
    assets, _, _ = world_setup()
    folder = Path(directory)
    with np.load(folder / "official.npz", allow_pickle=False) as data:
        trace, commands, present = [data[key] for key in ("trace", "commands", "present")]
    terminal = row["terminal"]
    family, slot = failure_geometry(scene, trace, present, terminal, row["failure_type"] == "collision")
    visible = max(0, terminal - 1)
    contextual = ResponseScene(SimpleNamespace(scene=scene, trace=trace, present=present, frame=visible))
    contextual.activity = scene.activity
    result = dict(row, collision_family=family)
    result.update(known_context(SimpleNamespace(omitted_context=0, topology=0), contextual, trace, present, visible))
    starts = earlier_reached_start(starts_for(scene, trace, present, terminal, slot), terminal)
    spent, trials = 0, 0
    for start in starts:
        reserve = 2 * STEPS if start else 0
        allowed = min(budget - spent - reserve, PER_START)
        if allowed < 2 * STEPS:
            continue
        world, labels, paid, attempts, response, reached = solve(
            scene, reference, assets, [start], family, factory=make_world, observer=observe,
            trace=trace, commands=commands, present=present, per_start=allowed, projected=True)
        spent += paid
        trials += len(attempts)
        if world is None:
            continue
        proof, targets = folder / "verified_witness.npz", folder / "correction.npz"
        save_rollout(proof, world)
        write_labels(targets, labels, item)
        if not targets.is_file():
            raise ValueError("Verified causal response did not produce correction labels")
        write_json(folder / "item.json", item)
        result.update(qualified_failure=True, witness_strategy=response.name, response_family=response.family,
                      reached_frame=reached, witness_sha256=file_hash(proof), targets_sha256=file_hash(targets),
                      directory=str(folder.resolve()))
        break
    return dict(result, witness_steps=spent, witness_trials=trials)


class SearchState:
    def __init__(self, method, repetition, roots, initial):
        self.method, self.repetition = method, repetition
        self.random = np.random.default_rng(named_stream(SEED, "rounD_search_operator", repetition))
        self.prior = np.random.default_rng(named_stream(SEED, "rounD_search_new_roots", repetition))
        self.pool = population(method)
        self.adaptive, self.balance = method != "uniform_subset", method == "equal_cost_adaptive"
        self.allocator = OperatorAllocation(OPERATORS, reference_cost_s=.04 * STEPS, joint_fraction=.20)
        self.rows, self.cases, self.scores = [], [], []
        self.cost, self.proposals = initial["initial_credit_per_arm"], 0
        self.denied = forbidden_identities()
        self.seen, self.dedup = set(), set()
        self.archives = {name: [] for name in ("collision", "pure_offroad")}
        self.repeat_cell, self.family_counts = Counter(), Counter()
        for root, row in zip(roots["cases"], initial["rows"], strict=True):
            if root["instance_id"] != row["instance_id"]:
                raise ValueError("Common evaluation is not in root seal order")
            self.add(dict(row, operator="shared", phase="initial", parent=None, qualification_steps=0,
                          latent=root["latent"], result="executed"), None)
            self.seen.add((row["physical_key"], row["reference_identity"], row["policy_random_id"]))
        self.pool.start(self.scores, self.random)

    def add(self, row, parent):
        index = len(self.cases)
        self.cases.append(row)
        self.rows.append(row)
        value = score(row)
        self.scores.append(value)
        if self.adaptive:
            self.pool.register_context(index, row["root_id"], value)
        credit = 0.
        if row["qualified_failure"]:
            key = row["outcome_hash"]
            if key in self.dedup:
                raise ValueError("Duplicate qualified search output")
            self.dedup.add(key)
            if self.adaptive:
                self.pool.register(index, key)
            family = row["failure_type"]
            sample = geometry_row(row)
            nearest = min((distance(sample, other) for other in self.archives[family]), default=np.inf)
            self.archives[family].append(sample)
            credit = .5 + 1.5 * float(np.mean(np.asarray(RADII_M) < nearest))
            if self.balance:
                root_cell = (row["root_id"], row["maneuver"], row["context"], family)
                credit /= 1. + math.log1p(self.repeat_cell[root_cell])
                self.repeat_cell[root_cell] += 1
        self.pool.observe(index, chain=parent is not None, scores=self.scores, rng=self.random)
        if self.balance and row["qualified_failure"]:
            family = row["collision_family"]
            family = "front" if family == "side" else family
            credit /= math.sqrt(1 + self.family_counts[family] / 8)
            self.family_counts[family] += 1
        row["allocated_credit"] = credit
        return credit

    def draw(self, limit):
        phase = "terminal" if self.adaptive and self.pool.terminal else "progress"
        remaining = (len(self.pool.current) - self.pool.cursor if phase == "terminal" else
                     self.pool.target_size - len(self.pool.next_population))
        chain_slots, count = max(0, min(len(self.pool.current), remaining)), 0
        choices = self.allocator.probabilities(phase) if self.adaptive else dict.fromkeys((*OPERATORS, "joint"), .2)
        queued = []
        for _ in range(limit):
            number = self.proposals
            self.proposals += 1
            if count == chain_slots or self.random.random() < .25:
                prior = draw_latents(self.prior)
                root = json_hash(["rounD_search_fresh", SEED, self.repetition, prior.to_record()])
                identity = f"fresh-{self.repetition}-{root}"
                parent, policy_id, operator = None, root, "independent"
            else:
                parent = self.pool.current[(self.pool.cursor + count) % len(self.pool.current)]
                base = self.cases[parent]
                count += 1
                operator = self.random.choice(list(choices), p=list(choices.values())).item()
                prior = mutate(Latents.from_record(base["latent"]), operator, self.random)
                root, policy_id, identity = base["root_id"], base["policy_random_id"], base["reference_identity"]
                if operator in {"reference", "joint"}:
                    identity = f"mutation-{self.repetition}-{self.method}-{number:07d}"
            queued.append({"number": number, "parent": parent, "operator": operator, "root_id": root,
                           "reference_identity": identity, "policy_random_id": policy_id, "latent": prior.to_record(), "phase": phase})
        return sorted(queued, key=lambda row: row["parent"] is None)

    def reject(self, row, reason, seconds):
        self.rows.append(dict(row, result=reason, qualified_failure=False))
        parent = row["parent"]
        if parent is not None:
            self.pool.observe(None, chain=True, scores=self.scores, rng=self.random)
            if self.adaptive:
                self.allocator.record(row["phase"], row["operator"], utility=0., complete_cost_s=max(1.e-6, seconds))

    def checkpoint(self, path, identity):
        write_json(path, {"scope": identity, "rows": self.rows, "cases": self.cases, "scores": self.scores,
                          "cost": self.cost, "proposals": self.proposals, "pop": self.pool.state(),
                          "allocator": self.allocator.state(), "random": self.random.bit_generator.state,
                          "prior": self.prior.bit_generator.state, "seen": sorted(self.seen), "dedup": sorted(self.dedup),
                          "repeat_cell": [[list(k), v] for k, v in self.repeat_cell.items()],
                          "family_counts": dict(self.family_counts)})

    def resume(self, path, identity):
        saved = read_experiment_json(path)
        if saved["scope"] != identity:
            raise ValueError("Search checkpoint is from a different scope")
        for name in ("rows", "cases", "scores", "cost", "proposals"):
            setattr(self, name, saved[name])
        for name, value in saved["pop"].items():
            if name in ("contexts", "failure_hashes"):
                value = {int(key): element for key, element in value.items()}
            setattr(self.pool, name, value)
        self.allocator = OperatorAllocation.from_state(saved["allocator"])
        self.random.bit_generator.state, self.prior.bit_generator.state = saved["random"], saved["prior"]
        self.seen, self.dedup = {tuple(row) for row in saved["seen"]}, set(saved["dedup"])
        self.repeat_cell = Counter({tuple(key): value for key, value in saved["repeat_cell"]})
        self.family_counts = Counter(saved["family_counts"])
        for key in self.archives:
            self.archives[key] = [geometry_row(row) for row in self.cases if row["qualified_failure"] and row["failure_type"] == key]


def iteration(state, flow, model, policy, pool, control, decoder, folder):
    room = CREDITS - state.cost
    proposals = state.draw(min(BATCH, max(1, room // (2 * STEPS))))
    decoded = decode(flow, [Latents.from_record(row["latent"]) for row in proposals])
    intake = {}
    for proposal, (_, scene) in zip(proposals, decoded, strict=True):
        proposal["qualification_steps"] = 0
        if scene is None:
            continue
        key = physical_key(scene)
        proposal["physical_key"] = key
        ref_id, policy_id = proposal["reference_identity"], proposal["policy_random_id"]
        triple = (key, ref_id, policy_id)
        if (key in state.denied["physical"] or ref_id in state.denied["external"] or
                proposal["root_id"] in state.denied["root"] or triple in state.seen):
            continue
        state.seen.add(triple)
        intake[proposal["number"]] = (ref_id, scene)
    limits = [min(room, STEPS)] * len(intake)
    checked = dict(zip(intake, previews(list(intake.values()), model, pool, control, decoder, limits), strict=True))
    admitted, positions = [], []
    for row in proposals:
        position = row["number"]
        if position not in checked:
            continue
        reference, approval = checked[position]
        row["qualification_steps"] = approval["physical_steps"]
        row["qualification_reason"] = ";".join(approval["reasons"])
        row["nominal_collision_bound_frame"] = approval.get("nominal_bound_frame")
        state.cost += row["qualification_steps"]
        if approval["qualified"]:
            item = dict(row, instance_id=json_hash([state.method, state.repetition, row["physical_key"],
                        row["reference_identity"], row["policy_random_id"]]), policy_mode="development", source="tail",
                        policy_seed=named_stream(SEED, "rounD_paired_search", state.repetition))
            admitted.append((item, intake[position][1], reference))
            positions.append(position)
    room_ads = CREDITS - state.cost
    if room_ads and admitted:
        limit = min(STEPS, room_ads)
        if len(admitted) > 1 and len(admitted) * limit > room_ads:
            raise AssertionError("ADS batch exceeds reserved physical credits")
        worlds = run_ads(admitted, policy, limits=[limit] * len(admitted))
    else:
        worlds, admitted, positions = [], [], []
    state.cost += sum(world.frame for world in worlds)
    records = dict(zip(positions, dispatch(admitted, worlds, folder, state.dedup, CREDITS - state.cost, pool), strict=True))
    state.cost += sum(row["witness_steps"] for row in records.values())
    for row in proposals:
        parent = row["parent"]
        if parent is not None and parent != state.pool.parent():
            raise AssertionError("Staged proposal no longer addresses the current parent")
        result = records.get(row["number"])
        if result is None:
            reason = row.get("qualification_reason", "initial_projection_or_reserved_identity") or "budget_censored_ads"
            state.reject(row, reason, max(.04, .04 * row["qualification_steps"]))
            continue
        merged = dict(row, **result, result="executed")
        utility = state.add(merged, parent)
        if state.adaptive and parent is not None:
            steps = row["qualification_steps"] + result["ads_steps"] + result["witness_steps"]
            state.allocator.record(row["phase"], row["operator"], utility=utility, complete_cost_s=.04 * steps)
    if state.cost > CREDITS:
        raise AssertionError("The arm exceeded the sealed physical budget")

