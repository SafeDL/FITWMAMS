"""Audited, immutable repair tensors and outcome-independent material matching."""

import json
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

from ads.common.instances import GeneratedInstance, file_hash, json_hash
from ads.common.nuplan.teacher import demonstration
from ads.common.physical_identity import SCHEMA as PHYSICAL_SCHEMA
from ads.common.physical_identity import physical_hash
from ads.common.witness import SOLVER_SCHEMA
from ads.failure_search.paired_audit import audit, checked_trace
from ads.failure_search.paired_supervision import (
    TENSOR_SCHEMA,
    SupervisionRules,
    anchor_keys,
    sequence_key,
    summarize,
)
from hierarchical_world_model.src.qualification import execution_qualification
from tools.artifact_paths import read_artifact_json, resolve_artifact_path

SCHEMA = "paired_repair_tensor_bank_v1"


def read_json(path):
    return read_artifact_json(path, relocate=True)


def check_purpose(instance, protected_roots=()):
    if (
        instance.purpose not in {"search", "repair"}
        or instance.root_sample_id in set(protected_roots)
        or (
            instance.source_kind == "empirical_natural"
            and instance.source_metadata.get("source_split") not in {"train", "val"}
        )
    ):
        raise ValueError(
            "evaluation/development inputs or protected roots cannot train"
        )


def tensor_samples(path):
    """No pickle, reconstructed observations or newly generated labels."""
    with np.load(resolve_artifact_path(path), allow_pickle=False) as data:
        targets, masks, frames = data["Y"], data["mask"], data["frame_id"]
        count = len(targets)
        if len(masks) != count or len(frames) != count:
            raise ValueError("stored supervision lengths differ")
        keys = sorted(k for k in data.files if k.startswith("X/"))
        if not keys or "X/ego_agent_past" in keys:
            raise ValueError("tensor bank differs from declared model-input schema")
        features = {key: data[key] for key in keys}
        for index in range(count):
            yield {
                "features": {k[2:]: features[k][index].copy() for k in keys},
                "target": targets[index].copy(),
                "future_valid": masks[index].copy(),
                "frame_id": int(frames[index]),
            }


def entry_from_attempt(directory, row, config, *, protected_roots=()):
    """Used by qualified search and unselected ordinary adaptation alike."""
    directory = Path(directory)
    instance_path = directory / "instance.npz"
    instance = GeneratedInstance.load(instance_path)
    check_purpose(instance, protected_roots)
    if (
        instance.instance_hash != row["instance_id"]
        or instance.assets != config["assets"]
    ):
        raise ValueError("material has another complete input or frozen world")
    summary = read_json(directory / "supervision.json")
    tensors = row["supervision_tensors"]
    if (
        summary["tensor_schema"] != TENSOR_SCHEMA
        or file_hash(tensors["path"]) != tensors["sha256"]
    ):
        raise ValueError("stored training tensor schema or bytes changed")
    rules = SupervisionRules(**config["supervision_rules"])
    samples = list(tensor_samples(tensors["path"]))
    keys = [anchor_keys(sample, rules) for sample in samples]
    exact, near = [k[0] for k in keys], [k[1] for k in keys]
    if (
        exact != summary["anchor_exact"]
        or near != summary["anchor_near"]
        or sequence_key(exact) != summary["sequence_exact"]
        or sequence_key(near) != summary["sequence_near"]
        or len(samples) != tensors["anchors"]
    ):
        raise ValueError("actual X/Y/mask identity differs from recorded supervision")
    witness_path = directory / f"witness_{row['calls']['witness'] - 1:03d}.npz"
    witness, states, controls, diagnostics = checked_trace(
        directory, witness_path.stem, instance
    )
    if (
        not witness["success"]
        or not execution_qualification(instance.event, states, diagnostics)["qualified"]
    ):
        raise ValueError("safe demonstration provenance changed")
    safe_hash = physical_hash(instance, states, controls)
    reproduced = summarize(
        demonstration(instance, states, "diffusion_planner"),
        rules,
        context_complete=summary["context_complete"],
    )
    if reproduced != summary:
        raise ValueError(
            "training labels do not reproduce the executed safe demonstration"
        )
    tracking_path = directory / f"tracking_{row['calls']['tracking'] - 1:03d}.json"
    tracking, states, _, diagnostics = checked_trace(
        directory, tracking_path.stem, instance
    )
    if (
        not tracking["success"]
        or not execution_qualification(instance.event, states, diagnostics)["qualified"]
    ):
        raise ValueError("training demonstration lacks an executed safe tracker")
    return {
        "material_id": json_hash(
            {"safe": safe_hash, "sequence": summary["sequence_exact"]}
        ),
        "instance_id": instance.instance_hash,
        "root_id": instance.root_sample_id,
        "purpose": instance.purpose,
        "source_kind": instance.source_kind,
        "instance_path": str(instance_path.resolve()),
        "instance_sha256": file_hash(instance_path),
        "safe_physical_hash": safe_hash,
        "sequence_exact": summary["sequence_exact"],
        "anchor_exact": exact,
        "anchor_near": near,
        "frame_ids": [s["frame_id"] for s in samples],
        "critical_frame": row["original"]["critical_frame"],
        "tensors": tensors,
        "witness": {"path": str(witness_path.resolve()), "sha256": witness["sha256"]},
        "tracking": {"path": tracking["path"], "sha256": tracking["sha256"]},
        "source_attempt": str(directory.resolve()),
    }


def collect_search_runs(directories, *, protected_roots=()):
    """First archived pair per failed physical execution, never latest parents."""
    entries, failures, provenance, assets, rules = [], set(), [], None, None
    source_method, protocol_id, formal_evidence = None, None, True
    for directory in map(Path, directories):
        config = read_json(directory / "configuration.json")
        if any(
            config.get(key) != value
            for key, value in (
                ("witness_solver_schema", SOLVER_SCHEMA),
                ("supervision_tensor_schema", TENSOR_SCHEMA),
                ("physical_identity_schema", PHYSICAL_SCHEMA),
            )
        ):
            raise ValueError(
                "search uses a different solver or material identity protocol"
            )
        if assets is not None and (
            config["assets"] != assets or config["supervision_rules"] != rules
        ):
            raise ValueError(
                "pooled repetitions use different frozen assets or tensor rules"
            )
        if source_method is not None and (
            source_method != config["config"]["method"]
            or protocol_id != config.get("protocol_sha256")
        ):
            raise ValueError(
                "different acquisition methods or protocols cannot form one repair source"
            )
        source_method = config["config"]["method"]
        protocol_id = config.get("protocol_sha256")
        formal_evidence = (
            formal_evidence and config["status"] == "formal_frozen_protocol"
        )
        assets, rules = config["assets"], config["supervision_rules"]
        audit(directory)
        rows = [
            json.loads(line)
            for line in (directory / "attempts.jsonl").read_text().splitlines()
        ]
        state = read_json(directory / "state.json")
        first_paths = {}
        for row in rows:
            q = row.get("qualification", {})
            if not all(q.get(k) is True for k in ("valid", "failed", "safe", "labels")):
                continue
            stem = directory / "attempts" / f"{row['attempt']:06d}"
            instance = GeneratedInstance.load(stem / "instance.npz")
            check_purpose(instance, protected_roots)
            with np.load(stem / "original.npz", allow_pickle=False) as data:
                key = physical_hash(instance, data["states"], data["controls"])
            first_paths.setdefault(key, str(stem.resolve()))
            if key in failures:
                continue
            failures.add(key)
            entry = entry_from_attempt(
                stem, row, config, protected_roots=protected_roots
            )
            entry["failure_physical_hash"] = key
            entries.append(entry)
        if "output_paths" in state and first_paths != state["output_paths"]:
            raise ValueError("first archived pair paths were overwritten")
        provenance.append(
            {
                "directory": str(directory.resolve()),
                "configuration_sha256": file_hash(directory / "configuration.json"),
                "attempts_sha256": file_hash(directory / "attempts.jsonl"),
                "state_sha256": file_hash(directory / "state.json"),
            }
        )
    return {
        "schema": SCHEMA,
        "entries": entries,
        "assets": assets,
        "supervision_rules": rules,
        "search_runs": provenance,
        "qualified_failed_physical_executions": len(failures),
        "source_method": source_method,
        "acquisition_protocol_sha256": protocol_id,
        "formal_acquisition_evidence": formal_evidence and bool(provenance),
    }


def _matching(options):
    """Deterministic augmenting paths, no recursion-depth dependence."""
    owner, assigned = {}, {}
    for start in options:
        queue, visited, via = deque([start]), {start}, {}
        end = None
        while queue and end is None:
            left = queue.popleft()
            for right in options[left]:
                if right in via:
                    continue
                via[right] = left
                if right not in owner:
                    end = right
                    break
                other = owner[right]
                if other not in visited:
                    visited.add(other)
                    queue.append(other)
        while end is not None:
            left = via[end]
            previous = assigned.get(left)
            owner[end], assigned[left] = left, end
            end = previous
    return assigned


def _ordered(entries, seed):
    return sorted(
        entries, key=lambda e: (json_hash([seed, e["material_id"]]), e["material_id"])
    )


def available_anchors(entry):
    keys = entry["anchor_exact"]
    indices = entry.get("anchor_indices", list(range(len(keys))))
    if any(
        type(i) is not int or not 0 <= i < len(keys) for i in indices
    ) or indices != sorted(set(indices)):
        raise ValueError("selected anchor indices must be unique, ordered and in range")
    return [(i, keys[i]) for i in indices]


def material_counts(bank):
    seen, contributors = set(), []
    for entry in bank["entries"]:
        keys = {key for _, key in available_anchors(entry)}
        if keys - seen:
            contributors.append(entry)
        seen.update(keys)
    return {
        "material_entries": len(bank["entries"]),
        "contributing_entries": len(contributors),
        "unique_safe_trajectories": len(
            {e["safe_physical_hash"] for e in contributors}
        ),
        "unique_sequences": len({e["sequence_exact"] for e in contributors}),
        "unique_anchors": len(seen),
        "available_safe_trajectories": len(
            {e["safe_physical_hash"] for e in bank["entries"]}
        ),
        "available_sequences": len({e["sequence_exact"] for e in bank["entries"]}),
    }


def independent_sequences(entries, seed):
    """Maximum bipartite safe-trajectory/sequence matching, before anchor checks."""
    choices, representatives = {}, {}
    for entry in _ordered(entries, seed):
        if not available_anchors(entry):
            continue
        safe, sequence = entry["safe_physical_hash"], entry["sequence_exact"]
        choices.setdefault(safe, [])
        if sequence not in choices[safe]:
            choices[safe].append(sequence)
        representatives.setdefault((safe, sequence), entry)
    selected = [representatives[(s, w)] for s, w in _matching(choices).items()]
    # A reordered/partial sequence can contain only anchors already in others.
    # Retain an injective anchor assignment, rather than counting empty material.
    ordered = _ordered(selected, seed)
    anchors = _matching(
        {
            i: list(dict.fromkeys(key for _, key in available_anchors(e)))
            for i, e in enumerate(ordered)
        }
    )
    return [e for i, e in enumerate(ordered) if i in anchors]


def select_anchors(entries, count, seed):
    ownership = _matching(
        {
            i: list(dict.fromkeys(key for _, key in available_anchors(e)))
            for i, e in enumerate(entries)
        }
    )
    all_keys = {key for e in entries for _, key in available_anchors(e)}
    if len(ownership) != len(entries) or not len(entries) <= count <= len(all_keys):
        raise ValueError(
            "selected material cannot supply the requested distinct anchor quota"
        )
    keep = set(ownership.values())
    remaining = sorted(all_keys - keep, key=lambda k: (json_hash([seed, k]), k))
    keep.update(remaining[: count - len(keep)])
    by_owner = {key: index for index, key in ownership.items()}
    chosen = []
    for i, entry in enumerate(entries):
        indices = []
        for index, key in available_anchors(entry):
            if key in keep and (key not in by_owner or by_owner[key] == i):
                indices.append(index)
                keep.remove(key)
        chosen.append({**entry, "anchor_indices": indices})
    if keep:
        raise AssertionError("unassigned matched anchors")
    return chosen


class InsufficientMaterial(ValueError):
    def __init__(self, required, available):
        self.required, self.available = required, available
        super().__init__(
            f"ordinary material cannot match the complete reference: required {required}, available {available}"
        )


def match_reference(reference, candidate, *, seed=20260926):
    """Match ordinary adaptation to the unchanged full proposed training bank."""
    quota = material_counts(reference)
    count, anchors = quota["unique_safe_trajectories"], quota["unique_anchors"]
    if not count:
        raise ValueError("the full reference contains no effective demonstration")
    pool = independent_sequences(candidate["entries"], seed)
    selected = pool[:count]
    capacity = len({key for entry in selected for _, key in available_anchors(entry)})
    if len(selected) < count or capacity < anchors:
        raise InsufficientMaterial(
            {"safe_trajectories": count, "anchors": anchors},
            {"safe_trajectories": len(pool), "anchors": capacity},
        )
    return {
        **candidate,
        "entries": select_anchors(selected, anchors, seed),
        "matching": {
            "seed": seed,
            "unique_safe_trajectories": count,
            "unique_anchors": anchors,
            "reference_sequences": quota["unique_sequences"],
            "reference_truncated": False,
            "selection": "identity_seeded_reference_size_without_outcome_ranking",
        },
    }


def match_banks(banks, *, seed=20260926):
    """Equal unique safe trajectories, distinct sequences and global anchors.

    Selection reads identities only. No risk, collision outcome, method rank or
    downstream evaluation determines which eligible material is retained.
    """
    pools = {
        name: independent_sequences(bank["entries"], seed)
        for name, bank in banks.items()
    }
    count = min((len(entries) for entries in pools.values()), default=0)
    if not count:
        raise ValueError(
            "each repair arm needs at least one qualified unique demonstration"
        )
    selected = {name: entries[:count] for name, entries in pools.items()}
    anchor_count = min(
        len({key for e in entries for _, key in available_anchors(e)})
        for entries in selected.values()
    )
    result = {}
    for name, entries in selected.items():
        result[name] = {
            **banks[name],
            "entries": select_anchors(entries, anchor_count, seed),
            "matching": {
                "seed": seed,
                "unique_safe_trajectories": count,
                "unique_sequences": count,
                "unique_anchors": anchor_count,
                "selection": "identity_seeded_matching_without_outcome_ranking",
            },
        }
    return result


class TensorSamples:
    """Stored model inputs/labels only; one global weight per exact anchor."""

    def __init__(self, bank, *, protected_roots=()):
        if bank.get("schema") != SCHEMA:
            raise ValueError("unknown repair bank schema")
        self.entries, self.metadata, self.indices = bank["entries"], [], []
        self.cache = OrderedDict()
        seen = set()
        for entry_index, entry in enumerate(self.entries):
            instance = GeneratedInstance.load(entry["instance_path"])
            check_purpose(instance, protected_roots)
            if (
                instance.instance_hash != entry["instance_id"]
                or instance.assets != bank["assets"]
                or file_hash(entry["instance_path"]) != entry["instance_sha256"]
                or file_hash(entry["tensors"]["path"]) != entry["tensors"]["sha256"]
            ):
                raise ValueError("repair bank input or tensor bytes changed")
            for trace in (entry["witness"], entry["tracking"]):
                if file_hash(trace["path"]) != trace["sha256"]:
                    raise ValueError("qualified demonstration execution bytes changed")
            produced = list(tensor_samples(entry["tensors"]["path"]))
            exact = [
                anchor_keys(s, SupervisionRules(**bank["supervision_rules"]))[0]
                for s in produced
            ]
            if exact != entry["anchor_exact"]:
                raise ValueError("repair bank anchor identities changed")
            for index, _ in available_anchors(entry):
                if exact[index] in seen:
                    continue
                seen.add(exact[index])
                self.indices.append((entry_index, index))
                frame, critical = produced[index]["frame_id"], entry["critical_frame"]
                self.metadata.append(
                    {
                        "scene_id": instance.root_sample_id,
                        "instance_id": instance.instance_hash,
                        "frame_id": frame,
                        "domain": "correction",
                        "label_source": "expert",
                        "purpose": "repair",
                        "source_kind": instance.source_kind,
                        "critical_window": max(0, critical - 25) <= frame <= critical,
                        "anchor_exact": exact[index],
                    }
                )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        entry_index, anchor = self.indices[index]
        if entry_index not in self.cache:
            self.cache[entry_index] = list(
                tensor_samples(self.entries[entry_index]["tensors"]["path"])
            )
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(entry_index)
        return {**self.cache[entry_index][anchor], **self.metadata[index]}
