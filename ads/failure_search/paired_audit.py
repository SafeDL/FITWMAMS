"""Independently reconstruct qualification, marginal rewards and hard costs.

Reads saved artifacts only. It never runs a simulator or asks an ADS to infer.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.common.physical_identity import SCHEMA as PHYSICAL_SCHEMA
from ads.common.physical_identity import physical_hash
from ads.common.reporting import write_json
from ads.common.safety import initial_safety
from ads.common.witness import valid_search_execution
from ads.failure_search.paired_state import Qualification
from ads.failure_search.paired_subset import RiskSubsetPopulation, TerminalSetPopulation
from ads.failure_search.rss import PARAMETER_ID
from ads.failure_search.terminal_operator_allocation import (
    CHOICES,
    DualFeedback,
    OperatorAllocation,
)
from hierarchical_world_model.src.qualification import execution_qualification
from hierarchical_world_model.src.randomness import WORLD_RANDOM_BLOCKS
from tools.artifact_paths import (
    read_artifact_json,
    relocate_artifact_references,
    resolve_artifact_path,
)


def _load(path):
    return read_artifact_json(path, relocate=True)


def checked_trace(directory, name, instance):
    metadata = _load(directory / (name + ".json"))
    path = Path(metadata["path"])
    if file_hash(path) != metadata["sha256"]:
        raise ValueError("trajectory bytes changed")
    recorded = metadata.get("input_instance_hash")
    if recorded is None:
        raise ValueError("trajectory lacks explicit complete input identity")
    if recorded != instance.instance_hash:
        raise ValueError("paired trajectory uses another complete input")
    with np.load(path, allow_pickle=False) as data:
        states, controls = data["states"].copy(), data["controls"].copy()
        diag_keys = [k for k in data.files if k.startswith("diagnostic_")]
        arrays = {k: data[k] for k in diag_keys}
        diagnostics = [
            {k.removeprefix("diagnostic_"): arrays[k][i] for k in diag_keys}
            for i in range(len(states) - 1)
        ]
    np.testing.assert_array_equal(states[0], instance.event.initial_states)
    if not np.isfinite(states).all() or not np.isfinite(controls).all():
        raise ValueError("nonfinite physical execution")
    if len(controls) != len(states) - 1:
        raise ValueError("state/control sequence lengths differ")
    if len(controls) and (
        np.any(controls[:, 0] < -8.00001)
        or np.any(controls[:, 0] > 4.00001)
        or np.any(np.abs(controls[:, 1]) > 0.60001)
    ):
        raise ValueError("ego controls exceed the frozen execution bounds")
    return metadata, states, controls, diagnostics


def _rss_check(metadata, config):
    if not config.get("rss_required", False):
        return
    rss = metadata.get("rss", {})
    if rss.get("status") != "audited" or rss.get("parameter_id") != PARAMETER_ID:
        raise ValueError("missing or changed fixed-profile RSS evidence")
    if file_hash(rss["path"]) != rss["sha256"]:
        raise ValueError("RSS evidence bytes changed")
    if config.get("rss_schema") and rss.get("schema") != config["rss_schema"]:
        raise ValueError("RSS model version changed")


def audit_resource_calls(directory, header, *, caps=None):
    directory = Path(directory)
    caps = header["caps"] if caps is None else caps
    if header["caps"] != caps:
        raise ValueError("resource header and declared hard caps differ")
    calls = [
        _load_line(s) for s in (directory / "calls.jsonl").read_text().splitlines()
    ]
    used, pending, settled = Counter(), {}, {}
    for event in calls:
        index = event["index"]
        if event["event"] == "reserved":
            if pending or index in settled or index != len(settled):
                raise ValueError("overlapping or duplicate reservation")
            pending[index] = event
            used.update(event["reserved"])
            if any(used[k] > caps[k] for k in caps):
                raise ValueError("a call started beyond a declared hard cap")
        elif event["event"] == "settled":
            reservation = pending.pop(index)
            actual = event["physics_steps"]
            if not 0 <= actual <= reservation["reserved"]["physics_steps"]:
                raise ValueError("physics reservation is not conservative")
            used["physics_steps"] += actual - reservation["reserved"]["physics_steps"]
            used["wall_s"] += event["wall_s"]
            used["cpu_s"] += event["cpu_s"]
            used["generation_internal_physics_steps"] += event.get(
                "generation_internal_physics_steps", 0
            )
            settled[index] = event
        else:
            raise ValueError("unknown resource journal event")
    if pending:
        raise ValueError("an unfinished call still has its full reservation")
    if header["pending"] is not None or header["call_count"] != len(settled):
        raise ValueError("resource header does not match the settled call journal")
    for key in (set(used) | set(header["used"])) - {
        "overhead_wall_s",
        "overhead_cpu_s",
    }:
        value = used[key]
        if not math.isclose(
            value, header["used"].get(key, 0), rel_tol=1e-10, abs_tol=1e-8
        ):
            raise ValueError(f"resource reconstruction differs for {key}")
    return settled


def audit(directory, *, legacy_sorted_restore_at=None):
    directory = Path(directory)
    config, state = (
        _load(directory / "configuration.json"),
        _load(directory / "state.json"),
    )
    settled = audit_resource_calls(directory, state["resources"], caps=config["caps"])
    rows = [
        _load_line(s) for s in (directory / "attempts.jsonl").read_text().splitlines()
    ]
    seen_calls, physical, groups, cells, conditions = (
        set(),
        {},
        Counter(),
        Counter(),
        set(),
    )
    gains, source_ids = [], set()
    root_cells = Counter()
    parent_scores = {}
    first_output_paths = {}
    for row in rows:
        for index in row["call_indices"]:
            if index in seen_calls:
                raise ValueError("a resource call is charged to more than one attempt")
            seen_calls.add(index)
        # A parent must already have an independently qualified input record.
        if row["parent"] is not None and row["parent"] not in source_ids:
            raise ValueError("an unqualified input became a parent")
        if row["status"] == "generation_rejected":
            if row["reward"] != 0:
                raise ValueError("rejected generation obtained reward")
            if row.get("scheduling_reward", 0) != 0:
                raise ValueError("rejected generation obtained scheduling credit")
            continue
        if "qualification" not in row:
            if row["reward"] != 0:
                raise ValueError("incomplete qualification obtained reward")
            if row.get("scheduling_reward", 0) != 0:
                raise ValueError("incomplete qualification obtained scheduling credit")
            continue
        stem = directory / "attempts" / f"{row['attempt']:06d}"
        instance = GeneratedInstance.load(stem / "instance.npz")
        if instance.instance_hash != row["instance_id"]:
            raise ValueError("attempt identity differs from saved full input")
        original, states, controls, original_diagnostics = checked_trace(
            stem, "original", instance
        )
        _rss_check(original, config)
        q = row["qualification"]
        expected_valid = not any(initial_safety(instance.event))
        if config["config"].get("allow_safe_stop") and q["failed"] and expected_valid:
            expected_valid = valid_search_execution(instance, states, original_diagnostics, True)
        if (
            q["valid"] != expected_valid
            or q["failed"] != original["record"]["collision"]
        ):
            raise ValueError("input/failure qualification is inconsistent")
        eligible = q["valid"] and q["safe"] and (not q["failed"] or q["labels"] is True)
        output = eligible and q["failed"] and q["labels"] is True
        if eligible:
            witness, safe_states, _, diagnostics = checked_trace(
                stem,
                f"witness_{row['calls']['witness'] - 1:03d}",
                instance,
            )
            _rss_check(witness, config)
            if (
                not witness["success"]
                or not execution_qualification(
                    instance.event, safe_states, diagnostics
                )["qualified"]
            ):
                raise ValueError("frontier parent lacks a full safe execution")
            source_ids.add(instance.instance_hash)
        reward = 0.0
        scheduling_reward = 0.0
        if output:
            tracked, label_states, _, diagnostics = checked_trace(
                stem,
                f"tracking_{row['calls']['tracking'] - 1:03d}",
                instance,
            )
            _rss_check(tracked, config)
            if (
                not tracked["success"]
                or not execution_qualification(
                    instance.event, label_states, diagnostics
                )["qualified"]
            ):
                raise ValueError("effective failure lacks a safe tracker execution")
            material = _load(stem / "supervision.json")
            tensors = row["supervision_tensors"]
            if file_hash(tensors["path"]) != tensors["sha256"]:
                raise ValueError("actual X/Y/mask training tensor bytes changed")
            active = instance.event.valid
            key = array_hash(
                {
                    "states": states[:, active],
                    "controls": controls,
                    "valid": active,
                    "dimensions": instance.event.vehicle_dimensions[active],
                },
                {},
            )
            if config.get("physical_identity_schema") == PHYSICAL_SCHEMA:
                key = physical_hash(instance, states, controls)
            elif config.get("physical_identity_schema"):
                raise ValueError("unknown physical identity schema")
            if key not in physical:
                scheduling_reward = 1.0 + int(
                    row["behavior"]["known"] and row["behavior"]["cell"] not in cells
                )
                physical[key] = instance.instance_hash
                first_output_paths[key] = str(resolve_artifact_path(stem))
                w, c = material["sequence_near"], row["behavior"]["cell"]
                weights = config["gains"]
                reward = weights["quantity"] * (groups[w] < weights["saturation"])
                groups[w] += 1
                if row["behavior"]["known"]:
                    reward += weights["behavior"] * math.log(
                        (cells[c] + 2) / (cells[c] + 1)
                    )
                    cells[c] += 1
                new = set(material["conditions"]) - conditions
                reward += weights["supervision"] * len(new)
                conditions.update(new)
                root_cell = (instance.root_sample_id, row["behavior"]["cell"])
                if weights.get("root_cell_decay"):
                    reward /= 1 + math.log1p(root_cells[root_cell])
                root_cells[root_cell] += 1
                if config["config"].get("root_exploration_slots"):
                    scheduling_reward = min(2., reward)
        if not math.isclose(reward, row["reward"], abs_tol=1e-10):
            raise ValueError("realized marginal reward cannot be reconstructed")
        if config["config"].get("semantic_trial"):
            from ads.failure_search.semantic_strata import instance_semantics

            semantics = instance_semantics(instance)
            if row["input_semantics"] != semantics:
                raise ValueError("input stratum does not match projected geometry")
            score = (
                1.0
                if q["failed"]
                else original["record"]["event_risk"]
                / (1 + original["record"]["event_risk"])
            )
            if "chain_accepted" in row:
                target = (
                    row["branch"].split("/", 1)[1]
                    if row["branch"].startswith("stratum/")
                    else semantics["stratum"]
                )
                accepted = bool(
                    eligible
                    and semantics["stratum"] == target
                    and score >= row.get("stratum_threshold_before", float("inf"))
                )
                if row["chain_accepted"] != accepted:
                    raise ValueError("cross-stratum or unqualified chain acceptance")
                if accepted and row["parent"] and not q["failed"]:
                    scheduling_reward += 0.1 * max(
                        0, score - parent_scores[row["parent"]]
                    )
            elif (config["config"].get("operator_feedback") or config["config"].get("dual_feedback")) and row["parent"]:
                feedback = row.get("operator_feedback", row.get("dual_feedback"))
                accepted = bool(eligible and score >= feedback["threshold_before"])
                if feedback["risk_chain_accepted"] != accepted:
                    raise ValueError("operator credit used a rejected global-risk proposal")
                if accepted and not q["failed"]:
                    scheduling_reward += 0.1 * max(
                        0, score - parent_scores[row["parent"]]
                    )
            if not math.isclose(
                scheduling_reward, row["scheduling_reward"], abs_tol=1e-10
            ):
                raise ValueError("semantic scheduling reward cannot be reconstructed")
            if eligible:
                parent_scores[instance.instance_hash] = score
        gains.append(reward)
    if seen_calls != set(settled):
        raise ValueError("resource calls are missing from attempt accounting")
    for clock in ("wall", "cpu"):
        overhead = sum(
            max(
                0.0,
                row[f"complete_attempt_{clock}_s"]
                - sum(settled[index][f"{clock}_s"] for index in row["call_indices"]),
            )
            for row in rows
        )
        if not math.isclose(
            overhead,
            state["resources"]["used"].get(f"overhead_{clock}_s", 0),
            rel_tol=1e-10,
            abs_tol=1e-8,
        ):
            raise ValueError("attempt processing overhead cannot be reconstructed")
    if physical != state["outputs"]:
        raise ValueError("saved output archive cannot be reconstructed")
    if "output_paths" in state and first_output_paths != state["output_paths"]:
        raise ValueError("immutable first archived execution pair was overwritten")
    if not math.isclose(sum(gains), state["objective"], abs_tol=1e-8):
        raise ValueError("marginal rewards do not sum to the declared objective")
    if config["config"].get("dual_feedback"):
        audit_adaptive(directory, rows, config, state, legacy_sorted_restore_at=legacy_sorted_restore_at)
    operator_check = audit_operator_feedback(directory, rows, config, state)
    result = {
        "status": "passed",
        "strict_explicit_provenance": True,
        "attempts": len(rows),
        "resource_calls": len(settled),
        "qualified_outputs": len(physical),
        "objective": sum(gains),
        "new_simulator_or_policy_calls": 0,
        "scope": "saved input identity, execution geometry/control bounds, state admission, output deduplication, gains and hard counters; not algorithm superiority or repair efficacy",
    }
    if legacy_sorted_restore_at is not None:
        if config['status'] == 'formal_frozen_protocol':
            raise ValueError('a deviated development run cannot pass a formal protocol')
        result.update(status='passed_with_protocol_deviation', protocol_conformant=False,
                      legacy_sorted_restore_at=legacy_sorted_restore_at,
                      qualification_and_resource_audit='passed',
                      scope='physical qualification, deduplication and resources plus exact recorded legacy restore behavior; earliest-instance terminal protocol is not conformant')
    if operator_check is not None:
        result["operator_feedback"] = operator_check
    write_json(directory / "audit.json", result)
    return result


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def audit_operator_feedback(directory, rows, configuration, state):
    """Main qualification audit must independently validate scheduling rewards."""
    settings = configuration["config"]
    if not settings.get("operator_feedback", False):
        if state.get("operator_allocation") is not None or any(
            "operator_feedback" in row for row in rows
        ):
            raise ValueError("an unallocated arm contains operator feedback")
        return None
    directory = Path(directory)
    allocator, parents, costs = None, {}, []
    pending, initialized = 0.0, 0
    thresholds = {h: 0.0 for h in settings["supported_strata"]}
    risk_state = None
    scores = {}
    for row in rows:
        feedback = row.get("operator_feedback")
        if row["parent"] is not None:
            if allocator is None:
                if initialized < settings["initial_samples"]:
                    raise ValueError("operator adaptation started before common initialization")
                allocator = OperatorAllocation(
                    WORLD_RANDOM_BLOCKS, reference_cost_s=float(np.median(costs))
                )
            if feedback is None:
                raise ValueError("a mutation lacks its operator allocation record")
            if settings["method"].startswith("stratified_"):
                h = row["branch"].split("/", 1)[1]
                threshold = thresholds[h]
            else:
                if risk_state is None:
                    raise ValueError("global risk history is missing")
                threshold = risk_state["threshold"]
                if not risk_state["current"]:
                    values = [scores[i] for i in risk_state["initial"]]
                    threshold = max(threshold, float(np.quantile(
                        values, 1 - settings["elite_fraction"]
                    )))
            population_threshold = threshold
            probe_parent = (settings.get("probe_parent_feedback", False) and threshold == 1
                            and scores[row["parent"]] < 1)
            if probe_parent:
                threshold = scores[row["parent"]]
            phase = "terminal" if threshold == 1 else "progress"
            if settings.get("probe_parent_feedback", False) and (
                feedback.get("population_threshold_before") != population_threshold
                or feedback.get("probe_parent") != probe_parent
            ):
                raise ValueError("probe feedback differs from the actual parent and population thresholds")
            if not (
                feedback["phase"] == phase
                and feedback["threshold_before"] == threshold
                and feedback["batch"] == allocator.completed_mutations // allocator.batch_size
            ):
                raise ValueError("operator phase or batch differs from prior risk history")
            probabilities = allocator.probabilities(phase)
            proposal = row["proposal"]
            if not same(probabilities, proposal["probabilities"]):
                raise ValueError("proposal probabilities differ from frozen past feedback")
            uniform = proposal["selection_uniform"]
            if not math.isfinite(uniform) or not 0 <= uniform < 1:
                raise ValueError("invalid recorded selection uniform")
            cumulative = np.cumsum([probabilities[n] for n in CHOICES])
            cumulative[-1] = 1.0
            operator = CHOICES[int(np.searchsorted(cumulative, uniform, side="right"))]
            if (
                proposal["operator"] != "qualified_credit_allocation"
                or proposal["allocation_operator"] != operator
                or proposal["selected_probability"] != probabilities[operator]
                or proposal["beta"] != settings["beta"]
            ):
                raise ValueError("recorded mixture selection is inconsistent")
            original = parents[row["parent"]]
            blocks = WORLD_RANDOM_BLOCKS if operator == "joint" else (operator,)
            expected_coordinates = {
                name: list(range(np.asarray(getattr(original, name)).size))
                for name in blocks
            }
            if (
                proposal["selected_coordinates"] != expected_coordinates
                or set(proposal["mutation_seeds"]) != set(blocks)
                or proposal["kernel_kind"] != ("joint" if operator == "joint" else "block")
            ):
                raise ValueError("allocated proposal changed its full-block support")
            replayed = original
            for name in blocks:
                replayed = replayed.mutate(
                    "scenario" if name == "scenario_uniform" else name,
                    beta=settings["beta"], seed=proposal["mutation_seeds"][name],
                )
            if row["instance_id"] is not None:
                child = GeneratedInstance.load(
                    directory / "attempts" / f"{row['attempt']:06d}" / "instance.npz"
                ).event.exogenous_state
                if any(not np.array_equal(getattr(replayed, n), getattr(child, n))
                       for n in WORLD_RANDOM_BLOCKS):
                    raise ValueError("saved mutation cannot be replayed from its parent")
            expected_utility = (row["collision_reward"] if settings.get("feedback_kind") == "collision"
                                else row["scheduling_reward"])
            if feedback["utility"] != expected_utility:
                raise ValueError("operator utility differs from independently audited credit")
            allocator.record(
                phase, operator, utility=feedback["utility"],
                complete_cost_s=row["complete_attempt_wall_s"],
            )
        elif feedback is not None:
            raise ValueError("a prior root was treated as an allocated mutation")
        if initialized < settings["initial_samples"]:
            pending += row["complete_attempt_wall_s"]
            if "original" in row:
                costs.append(pending)
                pending = 0.0
                initialized += 1
        qualification = row.get("qualification", {})
        eligible = qualification.get("valid") and qualification.get("safe") and (
            not qualification.get("failed") or qualification.get("labels") is True
        )
        if eligible:
            instance = GeneratedInstance.load(
                directory / "attempts" / f"{row['attempt']:06d}" / "instance.npz"
            )
            parents[row["instance_id"]] = instance.event.exogenous_state
            risk = row["original"]["event_risk"]
            scores[row["instance_id"]] = 1.0 if qualification["failed"] else risk / (1 + risk)
        if "stratum_state_after" in row:
            h = row["branch"].split("/", 1)[1] if row["branch"].startswith("stratum/") \
                else row["input_semantics"]["stratum"]
            thresholds[h] = row["stratum_state_after"]["threshold"]
        if "risk_subset" in row:
            risk_state = row["risk_subset"]
    if allocator is not None and settings.get("dual_feedback"):
        for phase in ("progress", "terminal"):
            allocator.probabilities(phase)
    reconstructed = allocator.state() if allocator is not None else None
    if not same(reconstructed, state.get("operator_allocation")):
        raise ValueError("checkpoint operator histories cannot be reconstructed")
    return dict(
        status="passed", completed_mutations=allocator.completed_mutations if allocator else 0,
        reference_cost_s=allocator.reference_cost_s if allocator else None,
        new_policy_or_world_calls=0,
    )


def audit_adaptive(directory, rows, configuration, state, *, legacy_sorted_restore_at=None):
    settings = configuration["config"]
    dual = DualFeedback()
    population = (TerminalSetPopulation if settings["terminal_expansion"]
                  else RiskSubsetPopulation)(settings["elite_fraction"])
    costs, scores = [], {}
    pending, initialized = 0.0, 0
    if legacy_sorted_restore_at is not None:
        if (not settings["terminal_expansion"]
                or type(legacy_sorted_restore_at) is not int
                or not 0 <= legacy_sorted_restore_at < len(rows)
                or any("failure_order" in row.get("risk_subset", {}) for row in rows)):
            raise ValueError("the recorded restore deviation applies only to a legacy terminal run")
    for row in rows:
        if row["attempt"] == legacy_sorted_restore_at:
            population.restore_chronology(sorted(population.failure_hashes))
        rng = np.random.default_rng()
        rng.bit_generator.state = row["selection_rng"]
        if row["parent"]:
            population.start(scores, rng)
            if population.parent() != row["parent"]:
                raise ValueError("proposal did not use the frozen parent order")
            tables, delta = dual.tables(float(np.median(costs)))
            feedback = row["dual_feedback"]
            if (not same(tables, feedback["tables"]) or delta != feedback["probability_difference"]
                    or feedback["threshold_before"] != population.threshold):
                raise ValueError("shadow mixture differs from prior actual-path evidence")
        utility = 0.0
        proposed = None
        if "original" in row:
            stem = Path(directory) / "attempts" / f"{row['attempt']:06d}"
            instance = GeneratedInstance.load(stem / "instance.npz")
            meta, states, controls, _ = checked_trace(stem, "original", instance)
            digest = physical_hash(instance, states, controls)
            valid_failure = bool(meta["record"]["environment_valid"] and meta["record"]["collision"])
            if row["prequalification"] != dict(valid_failure=valid_failure, physical_hash=digest):
                raise ValueError("prequalification collision identity differs from saved execution")
            if valid_failure:
                b = row["behavior"]
                utility = dual.collision_reward(digest, b["cell"], b["known"])
            q = Qualification(**row["qualification"]) if "qualification" in row else None
            if q is not None and q.frontier:
                proposed = row["instance_id"]
                risk = row["original"]["event_risk"]
                score = 1.0 if q.failed else risk / (1 + risk)
                scores[proposed] = score
                if settings["terminal_expansion"] and q.output:
                    population.register(proposed, digest)
                if row["parent"] and score >= population.threshold and not q.failed:
                    utility += 0.1 * max(0, score - scores[row["parent"]])
        if utility != row["collision_reward"]:
            raise ValueError("collision reward cannot be reconstructed before S/L")
        rng.bit_generator.state = row["population_rng_before"]
        population.observe(proposed, chain=row["branch"] == "risk_subset/chain", scores=scores, rng=rng)
        expected = population.state()
        if "failure_order" not in row["risk_subset"]:
            expected.pop("failure_order", None)
        if not same(expected, row["risk_subset"]):
            raise ValueError("terminal parent admission, deduplication or round changed")
        if row["parent"]:
            feedback = row["dual_feedback"]
            phase = "terminal" if feedback["threshold_before"] == 1 else "progress"
            proposal = row["proposal"]
            operator = proposal.get("allocation_operator") or (
                "joint" if proposal["kernel_kind"] == "joint"
                else next(iter(proposal["selected_coordinates"]))
            )
            if (feedback["phase"] != phase or feedback["operator"] != operator
                    or feedback["qualified_utility"] != row["scheduling_reward"]
                    or feedback["collision_utility"] != utility):
                raise ValueError("dual utility or phase record changed")
            dual.record(phase, operator, row["scheduling_reward"], utility,
                        row["complete_attempt_wall_s"])
        if initialized < settings["initial_samples"]:
            pending += row["complete_attempt_wall_s"]
            if "original" in row:
                costs.append(pending)
                pending = 0.0
                initialized += 1
    if not same(dual.state(), state["dual_feedback"]):
        raise ValueError("dual feedback checkpoint differs from reconstructed history")
    expected = population.state()
    if "failure_order" not in state["risk_subset"]:
        expected.pop("failure_order", None)
    if not same(expected, state["risk_subset"]):
        raise ValueError("terminal population checkpoint changed")
    return dict(status="passed", probability_tables_differ=dual.different,
                new_policy_or_world_calls=0)


def _load_line(line):
    return relocate_artifact_references(json.loads(line))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
