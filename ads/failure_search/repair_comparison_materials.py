"""Compare paired searches at common cost and read verified CaRL command demonstrations."""

from collections import defaultdict

import numpy as np
import pandas as pd

from ads.carl.witness import summarize_commands
from ads.common.instances import (
    GeneratedInstance,
    GeneratedSource,
    file_hash,
    json_hash,
)
from ads.common.physical_identity import physical_hash
from ads.common.reporting import write_json
from ads.failure_search import trajectory_diversity
from ads.failure_search.paired_audit import checked_trace
from ads.failure_search.paired_materials import check_purpose
from ads.failure_search.repair_comparison_search import (
    METHODS,
    SEED,
    read,
    read_journal,
)

OUTPUT_FIELDS = ("repetition", "method", "physical_hash", "root_id", "source_attempt",
                 "cell", "known", "attempt", "complete_active_wall_s")


def finished(output, job, protocol):
    directory = output / job["name"]
    report = read(directory / "report.json")
    files = {"attempts": directory / "search/attempts.jsonl",
             "completions": directory / "completion.jsonl",
             "calls": directory / "search/calls.jsonl"}
    if report["status"] != "complete" or report["audit"]["status"] != "passed" or any(
        file_hash(path) != report[name + "_sha256"] for name, path in files.items()
    ):
        raise ValueError(f"search completion or committed evidence changed for {job['name']}")
    config = read(directory / "search/configuration.json")
    if (config["protocol_sha256"] != file_hash(output / "search_protocol.json")
            or config["assets"] != protocol["world"]
            or config["caps"] != job["caps"]
            or config["config"] != job["config"]
            or config["evaluation_contract"]["algorithm"] != job["algorithm"]
            or config["source_contract"]["stream"] != job["stream"]
            or any(protocol["search_sources"].get("ads/" + name) != digest
                   for name, digest in config["implementation"].items())):
        raise ValueError(f"search execution differs from its frozen pair: {job['name']}")
    attempts, commits = (read_journal(files[key]) for key in ("attempts", "completions"))
    if len(attempts) != len(commits) or any(
        row["attempt"] != i or commit["attempt"] != i
        for i, (row, commit) in enumerate(zip(attempts, commits))
    ):
        raise ValueError("paid completions differ from attempt identities")
    fees = [c["complete_active_wall_s"] for c in commits]
    if not fees or fees[0] <= 0 or any(not a < b for a, b in zip(fees, fees[1:])) \
            or not fees[-1] <= report["total_active_wall_s"]:
        raise ValueError(f"invalid completed fee order for {job['name']}")
    return directory / "search", report, attempts, fees


def output_at(directory, attempts, fees, endpoint, repetition, method):
    selected, valid = {}, set()
    phases = defaultdict(lambda: dict(attempts=0, ads=0, qualified=0, attempt_wall_s=0., utility=0.))
    counters = dict(attempts=0, ads=0, root_ads=0, valid_failures=0,
                    failures_with_safe_solution=0, failures_with_verified_labels=0,
                    witness_calls=0, tracking_calls=0)
    for row, cost in zip(attempts, fees):
        if cost > endpoint:
            break
        counters["attempts"] += 1
        feedback = row.get("operator_feedback")
        phase = phases[feedback["phase"]] if feedback else None
        if phase is not None:
            phase["attempts"] += 1
            phase["attempt_wall_s"] += row["complete_attempt_wall_s"]
            phase["utility"] += feedback["utility"]
        if "original" not in row:
            continue
        counters["ads"] += 1
        if phase is not None:
            phase["ads"] += 1
        counters["root_ads"] += int(row["branch"] == "new_root")
        counters["witness_calls"] += row.get("calls", {}).get("witness", 0)
        counters["tracking_calls"] += row.get("calls", {}).get("tracking", 0)
        qual = row.get("qualification", {})
        if not qual.get("failed") or not qual["valid"]:
            continue
        counters["valid_failures"] += 1
        counters["failures_with_safe_solution"] += int(any(a.get("safe") for a in row["solver_attempts"]))
        stem = directory / "attempts" / f"{row['attempt']:06d}"
        instance = GeneratedInstance.load(stem / "instance.npz")
        _, states, controls, _ = checked_trace(stem, "original", instance)
        digest = physical_hash(instance, states, controls)
        valid.add(digest)
        if qual["labels"] is True:
            counters["failures_with_verified_labels"] += 1
            if phase is not None and digest not in selected:
                phase["qualified"] += 1
            selected.setdefault(digest, dict(
                repetition=repetition, method=method, physical_hash=digest,
                root_id=instance.root_sample_id, source_attempt=str(stem.resolve()),
                cell=row["behavior"]["cell"], known=row["behavior"]["known"],
                attempt=row["attempt"], complete_active_wall_s=cost,
            ))
    qualified = list(selected.values())
    counters.update(unique_valid_failures=len(valid), qualified=len(qualified),
                    known_contexts=len({r["cell"] for r in qualified if r["known"]}),
                    unknown_context_outputs=sum(not r["known"] for r in qualified),
                    safe_solution_rate=(counters["failures_with_safe_solution"] / counters["valid_failures"]
                                        if counters["valid_failures"] else None),
                    label_pass_rate=(counters["failures_with_verified_labels"] / counters["failures_with_safe_solution"]
                                     if counters["failures_with_safe_solution"] else None))
    included = {index for row in attempts[:counters["attempts"]] for index in row["call_indices"]}
    charged = [row for row in read_journal(directory / "calls.jsonl")
               if row["event"] == "settled" and row["index"] in included]
    counters["prefix_resources"] = dict(
        generation_calls=sum(row["kind"] == "generation" for row in charged),
        ads_calls=sum(row["kind"] == "ads" for row in charged),
        verification_calls=sum(row["kind"] in {"tracking", "witness"} for row in charged),
        physics_steps=sum(row["physics_steps"] for row in charged),
        total_call_wall_s=sum(row["wall_s"] for row in charged),
        complete_last_attempt_wall_s=fees[counters["attempts"] - 1] if counters["attempts"] else 0.,
    )
    if phases:
        counters["adaptive_mutation_phases"] = dict(phases)
    return counters, qualified


def initialization(attempts):
    return [(row["instance_id"], row["original"]["collision"], row["original"]["offroad"],
             row["original"]["event_risk"], row["original"]["policy_stream_id"])
            for row in attempts if "original" in row][:64]


def equal_count(rows, count, repetition):
    ordered = sorted(rows, key=lambda r: json_hash([SEED, repetition, r["physical_hash"]]))
    return len({row["cell"] for row in ordered[:count] if row["known"]})


def root_receipts(directory, attempts, job, protocol):
    source = GeneratedSource(None, protocol["world"], master_seed=protocol["master_seed"],
                             purpose="search", stream=job["stream"])
    receipts = []
    for row in attempts:
        if row["branch"] != "new_root":
            continue
        if "rejection" in row:
            evidence = row["rejection"]
            decision = ("rejected", evidence["exogenous_sha256"], tuple(evidence["reasons"]))
        else:
            if "original" in row:
                original = row["original"]
                evidence = {**original["source_metadata"], "root_sample_id": original["root_sample_id"],
                            "parent_id": original["parent_id"]}
            else:
                instance = GeneratedInstance.load(directory / "attempts" / f"{row['attempt']:06d}" / "instance.npz")
                evidence = {**instance.source_metadata, "root_sample_id": instance.root_sample_id,
                            "parent_id": instance.parent_id}
            decision = ("admitted", row["instance_id"])
        index = len(receipts)
        if (evidence["prior_draw_index"] != index or evidence["parent_id"] is not None
                or evidence["root_sample_id"] != source.prior_identity(index)[1]):
            raise ValueError(f"independent exploration leaves the frozen root stream: {job['name']}")
        receipts.append((evidence["root_sample_id"], decision))
    return receipts


def compare_pair(output, protocol, algorithm, repeat):
    jobs = {job["method"]: job for job in protocol["jobs"]
            if job["algorithm"] == algorithm and job["repetition"] == repeat}
    a, b = (jobs[method] for method in METHODS)
    if any(a[key] != b[key] for key in ("stream", "caps", "active_cap_s")):
        raise ValueError("the paired arms do not share a root stream and budget")
    runs = {job["method"]: finished(output, job, protocol) for job in jobs.values()}
    warmup = [initialization(runs[m][2]) for m in METHODS]
    if len(warmup[0]) != 64 or warmup[0] != warmup[1]:
        raise ValueError("paired policies or initialization differ")
    endpoint = min(a["active_cap_s"], *(runs[m][1]["total_active_wall_s"] for m in METHODS))
    summary, outputs, roots = {}, {}, {}
    for method, (stem, report, attempts, fees) in runs.items():
        summary[method], outputs[method] = output_at(stem, attempts, fees, endpoint, repeat, method)
        owned_attempts = attempts[:summary[method]["attempts"]]
        roots[method] = root_receipts(stem, owned_attempts, jobs[method], protocol)
        if summary[method]["root_ads"] < np.ceil(summary[method]["ads"] * .2):
            raise ValueError(f"paired prefix falls below the independent exploration floor: {jobs[method]['name']}")
        summary[method].update(full_active_wall_s=report["total_active_wall_s"],
                               full_resources=report["resources"],
                               root_generation_attempts=len(roots[method]))
    shared = min(map(len, roots.values()))
    if roots[METHODS[0]][:shared] != roots[METHODS[1]][:shared]:
        raise ValueError("common independent generation attempts differ")
    count = min(len(rows) for rows in outputs.values())
    for method, rows in outputs.items():
        summary[method]["equal_count_known_contexts"] = equal_count(rows, count, repeat)
    pair = dict(repetition=repeat, common_endpoint_s=endpoint, common_initializations=64,
                matched_independent_generation_attempts=shared,
                equal_material_count=count, arms=summary)
    return pair, [row for method in METHODS for row in outputs[method]]


def compare(output, algorithm):
    protocol = read(output / "search_protocol.json")
    directory = output / algorithm / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    all_outputs, pairs = [], []
    for repeat in range(3):
        pair, outputs = compare_pair(output, protocol, algorithm, repeat)
        pairs.append(pair)
        all_outputs.extend(outputs)
    frame = pd.DataFrame(all_outputs, columns=OUTPUT_FIELDS)
    frame.to_csv(directory / "outputs.csv", index=False)
    geometry, cross, provenance = trajectory_diversity.analyze(
        algorithm, directory / "outputs.csv", ("allocated", "uniform"), directory)
    write_json(directory / "trajectory_geometry.json",
               dict(contract=trajectory_diversity.CONTRACT, coverage=geometry, cross=cross,
                    provenance=provenance))
    differences = {metric: [pair["arms"]["allocated"][metric] - pair["arms"]["uniform"][metric]
                            for pair in pairs] for metric in ("qualified", "known_contexts")}
    means = {metric: {m: float(np.mean([p["arms"][m][metric] for p in pairs])) for m in METHODS}
             for metric in differences}
    result = dict(status="complete", protocol_sha256=file_hash(output / "search_protocol.json"),
                  pairs=pairs, allocated_minus_uniform=differences, means=means,
                  quantity_and_coverage_increased=all(np.mean(v) > 0 for v in differences.values()),
                  outputs_sha256=file_hash(directory / "outputs.csv"),
                  geometric_coverage_sha256=file_hash(directory / "trajectory_geometry.json"),
                  independent_experimental_units=3, repetitions_are_technical=True)
    write_json(directory / "report.json", result)
    return result


def command_samples(path):
    with np.load(path, allow_pickle=False) as data:
        features = {name[2:]: data[name] for name in data.files if name.startswith("X/")}
        return [{"features": {key: array[i] for key, array in features.items()},
                 "target": target, "frame_id": int(data["frame_id"][i])}
                for i, target in enumerate(data["Y"])]


def command_entry(stem, row):
    path = stem / "instance.npz"
    instance = GeneratedInstance.load(path)
    check_purpose(instance)
    tensors = row["supervision_tensors"]
    if file_hash(tensors["path"]) != tensors["sha256"]:
        raise ValueError("CaRL action labels changed")
    samples = command_samples(tensors["path"])
    if len(samples) != tensors["anchors"]:
        raise ValueError("CaRL supervision frame count changed")
    summary = summarize_commands(samples)
    if summary != read(stem / "supervision.json"):
        raise ValueError("CaRL supervision keys differ from saved labels")
    witness, _, _, _ = checked_trace(stem, f"witness_{row['calls']['witness'] - 1:03d}", instance)
    tracking, states, controls, _ = checked_trace(
        stem, f"tracking_{row['calls']['tracking'] - 1:03d}", instance)
    if not witness["success"] or not tracking["success"]:
        raise ValueError("safe witness and CaRL execution must both be verified")
    safe = physical_hash(instance, states, controls)
    return dict(material_id=json_hash([safe, summary["sequence_exact"]]),
                root_id=instance.root_sample_id, instance_id=instance.instance_hash,
                instance_path=str(path.resolve()), instance_sha256=file_hash(path),
                purpose=instance.purpose, source_kind=instance.source_kind,
                safe_physical_hash=safe, sequence_exact=summary["sequence_exact"],
                anchor_exact=summary["anchor_exact"], anchor_near=summary["anchor_near"],
                frame_ids=[s["frame_id"] for s in samples],
                critical_frame=row["original"]["critical_frame"], tensors=tensors,
                source_attempt=str(stem.resolve()), witness=witness, tracking=tracking)
