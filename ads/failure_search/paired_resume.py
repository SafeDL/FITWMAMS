"""Restore an audited committed attempt boundary without new physical calls."""

import inspect
import json
import math
from collections import Counter, deque
from types import SimpleNamespace

import numpy as np

from ads.common.expert import Candidate, TeacherExecution
from ads.common.instances import GeneratedInstance, array_hash, file_hash, json_hash
from ads.common.witness import WitnessTrace
from ads.failure_search.paired_audit import audit, checked_trace
from ads.failure_search.paired_state import PairedSeed, Qualification


def evaluator_identity(evaluator):
    model = evaluator.model
    network = getattr(model, "network", None)
    if network is None and vars(model):
        raise ValueError("stateful test model lacks a serializable network identity")
    return {
        "algorithm": evaluator.algorithm,
        "seed": evaluator.seed,
        "purpose": evaluator.purpose,
        "dependency_scope": evaluator.dependency_scope,
        "model_class": type(model).__module__ + "." + type(model).__qualname__,
        "model_config_sha256": json_hash(getattr(model, "config", {})),
        "model_source_sha256": file_hash(inspect.getfile(type(model))),
        "model_state_sha256": (
            array_hash(
                {
                    name: value.detach().cpu().numpy()
                    for name, value in network.state_dict().items()
                },
                {},
            )
            if network is not None
            else None
        ),
        "evt_sha256": json_hash(evaluator.evt_model.to_dict()),
    }


def restore(search):
    # Import after engine initialization to keep the two modules acyclic.
    from ads.failure_search.paired_engine import physical_hash, trace_summary

    directory = search.directory
    state = json.loads((directory / "state.json").read_text())
    if "active_runtime" not in state:
        raise ValueError("resume checkpoint lacks complete active runtime accounting")
    search._active_wall_offset = state["active_runtime"]["wall_s"]
    search._active_cpu_offset = state["active_runtime"]["cpu_s"]
    # Mid-call / mid-attempt interruptions deliberately fail closed. Do not
    # silently roll counters back or replay an uncharged call.
    try:
        audit(directory)
    except (KeyError, ValueError, FileNotFoundError) as error:
        raise ValueError(
            "resume requires a fully committed audited attempt boundary; original costs remain reserved"
        ) from error
    rows = [
        json.loads(s) for s in (directory / "attempts.jsonl").read_text().splitlines()
    ]
    if state["attempt_count"] != len(rows):
        raise ValueError("checkpoint does not cover the complete attempt journal")
    for row in rows:
        for draw in row.get("conditional_root_draws", []):
            if draw["rejection"]:
                search.source.rejections.append(draw["rejection"])
        if row["status"] == "generation_rejected":
            search.source.rejections.append(row["rejection"])
            continue
        if row["instance_id"] is None:
            continue
        stem = directory / "attempts" / f"{row['attempt']:06d}"
        instance = GeneratedInstance.load(stem / "instance.npz")
        index = instance.source_metadata.get("prior_draw_index")
        if index is not None:
            search.source.draw_indices[instance.root_sample_id] = index
        q = Qualification(**row["qualification"]) if "qualification" in row else None
        if q is None or not q.frontier:
            continue
        _, states, controls, _ = checked_trace(stem, "original", instance)
        original = SimpleNamespace(instance=instance, states=states, controls=controls)
        material = (
            json.loads((stem / "supervision.json").read_text()) if q.output else None
        )
        behavior = row["behavior"]
        seed = PairedSeed(
            instance.instance_hash,
            instance.root_sample_id,
            physical_hash(original),
            behavior["cell"],
            behavior["known"],
            row["original"]["event_risk"],
            trace_summary(original),
            q,
            material["sequence_near"] if material else "",
            material["sequence_exact"] if material else "",
            frozenset(material["conditions"]) if material else frozenset(),
        )
        meta, states, controls, diagnostics = checked_trace(
            stem, f"witness_{row['calls']['witness'] - 1:03d}", instance
        )
        witness = WitnessTrace(
            instance,
            TeacherExecution(
                Candidate(**meta["candidate"]),
                True,
                0.0,
                float(states[-1, 0, 0] - states[0, 0, 0]),
                states,
                controls,
            ),
            diagnostics,
            meta["qualification"],
            meta["dependencies"],
        )
        first = q.output and seed.failure_hash not in search.archive.outputs
        reward = search.archive.insert(seed)
        if not math.isclose(reward, row["reward"], abs_tol=1e-10):
            raise ValueError("resume replay changed the archived marginal gain")
        if first:
            search.output_paths[seed.failure_hash] = str(stem.resolve())
        search.parents[seed.instance_id] = {
            "instance": instance,
            "witness": witness,
            "maps": row["maps"],
            "path": str(stem),
        }
        search.frontier.insert(seed)
        if search.config.method == "semantic_qd":
            search.frontier.cells[seed.cell] = search.frontier.cells[seed.cell][:1]
        search.cache.append(
            (
                np.asarray(seed.summary[:24]),
                witness.execution.candidate,
                seed.instance_id,
            )
        )
        search.scores[seed.instance_id] = seed.score
    expected_frontier = {
        k: [s.instance_id for s in v] for k, v in search.frontier.cells.items()
    }
    if (
        expected_frontier != state["frontier"]
        or search.output_paths != state["output_paths"]
    ):
        raise ValueError("resume changed frontier or immutable first archive pairs")
    search.attempts = rows
    search.resources.used = Counter(state["resources"]["used"])
    search.resources.calls = [
        {k: v for k, v in event.items() if k != "event"}
        for line in (directory / "calls.jsonl").read_text().splitlines()
        if (event := json.loads(line))["event"] == "settled"
    ]
    search.resources.pending = None
    search.rng.bit_generator.state = state["rng_state"]
    search.source.index = state["source_index"]
    search.completed_initial = state["completed_initial"]
    saved_scheduler = state["scheduler"]
    search.scheduler.rng.bit_generator.state = saved_scheduler["rng_state"]
    search.scheduler.selected, search.scheduler.roots = (
        saved_scheduler["selected"],
        saved_scheduler["roots"],
    )
    search.scheduler.history = {
        k: deque(map(tuple, v), maxlen=search.config.window)
        for k, v in saved_scheduler["history"].items()
    }
    for key, value in state["risk_subset"].items():
        setattr(search.risk_subset, key, value)
    if search.config.terminal_expansion:
        chronology = [row["instance_id"] for row in rows if all(
            row.get("qualification", {}).get(k) is True
            for k in ("valid", "failed", "safe", "labels")
        )]
        search.risk_subset.restore_chronology(chronology)
    search.global_root_ads = state.get("global_root_ads", 0)
    search.source.generation_physics_steps = search.resources.used[
        "generation_internal_physics_steps"
    ]
    if search.config.semantic_trial:
        for h, values in state["semantic_strata"].items():
            for key, value in values.items():
                setattr(search.strata[h], key, value)
        scheduler = state["stratum_scheduler"]
        search.stratum_scheduler.attempts = scheduler["attempts"]
        search.stratum_scheduler.reference_cost = scheduler["reference_cost"]
        search.stratum_scheduler.history = {
            h: deque(map(tuple, v), maxlen=search.config.window)
            for h, v in scheduler["history"].items()
        }
    allocation = state.get("operator_allocation")
    if allocation is not None:
        from ads.failure_search.terminal_operator_allocation import OperatorAllocation

        search.operator_allocation = OperatorAllocation.from_state(allocation)

    if state.get("dual_feedback") is not None:
        from ads.failure_search.terminal_operator_allocation import DualFeedback
        search.dual_feedback = DualFeedback.from_state(state["dual_feedback"])
        if search.config.operator_feedback:
            search.operator_allocation = search.dual_feedback.allocators[search.config.feedback_kind]
