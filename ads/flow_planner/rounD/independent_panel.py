"""Verify the sealed generated cohorts and fixed recording regression."""

import csv
from itertools import chain
from pathlib import Path

from ads.common.instances import file_hash
from ads.flow_planner.rounD.conditional_repair import ARM_NAMES
from ads.flow_planner.rounD.experiment_paths import FROZEN, INDEPENDENT, ROOT
from ads.flow_planner.rounD.independent_reservations import IDENTITY_FIELDS, build
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_experiment_json

DEST = INDEPENDENT
ALLOCATION = DEST / "independent_protocol.json"
PANEL = DEST / "sealed_panels.json"
COHORTS = ("tail", "natural")
PAIR_COUNTS = {"tail": 5000, "natural": 5000, "recorded": 2338}


def verify_world(allocation):
    folder = FROZEN / "world_assets"
    expected = allocation["world_freeze_sha256"]
    if set(expected) != {"frozen.json", "interaction_frozen.json", "causal_response_frozen.json"}:
        raise ValueError("The independent protocol is missing a frozen world component")
    for name, digest in expected.items():
        path = folder / name
        if file_hash(path) != digest:
            raise ValueError(f"Frozen world receipt changed: {path}")
        record = read_experiment_json(path)
        for group in ("artifact_sha256", "world_sources", "hashes"):
            for source, expected_hash in record.get(group, {}).items():
                if file_hash(ROOT / source) != expected_hash:
                    raise ValueError(f"Frozen world dependency changed: {source}")


def verify_admission(panel, allocation):
    allocation_sha256 = file_hash(ALLOCATION)
    block_size = allocation["block_size"]
    total = allocation["pairs_per_cohort"]
    required = {
        str((DEST / "admission" / group / f"batch-{start:05d}.json").relative_to(ROOT))
        for group in COHORTS for start in range(0, total, block_size)
    }
    if set(panel["blocks_sha256"]) != required:
        raise ValueError("The sealed panel is missing a qualification block")
    for group in COHORTS:
        admitted = []
        for start in range(0, total, block_size):
            block_path = DEST / "admission" / group / f"batch-{start:05d}.json"
            if file_hash(block_path) != panel["blocks_sha256"][str(block_path.relative_to(ROOT))]:
                raise ValueError(f"Qualification block changed: {block_path}")
            block = read_experiment_json(block_path)
            ledger = ROOT / block["audit"]
            if (ledger != block_path.with_suffix(".csv") or file_hash(ledger) != block["sha256"]
                    or block["allocation_sha256"] != allocation_sha256 or len(block["cases"]) != block_size):
                raise ValueError(f"Qualification evidence changed: {block_path}")
            with ledger.open(newline="") as stream:
                selected = [row for row in csv.DictReader(stream) if row["selected"] == "True"]
            if (any(row["reason"] for row in selected) or
                    [tuple(row[key] for key in IDENTITY_FIELDS.values()) for row in selected] !=
                    [tuple(row[key] for key in IDENTITY_FIELDS.values()) for row in block["cases"]]):
                raise ValueError(f"The selected cases did not pass qualification: {ledger}")
            admitted.extend(block["cases"])
        if admitted != panel["cohorts"][group]:
            raise ValueError(f"Sealed {group} cohort differs from its admitted instances")


def verify():
    allocation, panel = (read_experiment_json(path) for path in (ALLOCATION, PANEL))
    if (allocation["arms"] != list(ARM_NAMES) or allocation["seed"] != SEED
            or allocation["qualification_uses_ads"] or allocation["road_conflict_forecast"] is not None
            or panel["allocation_sha256"] != file_hash(ALLOCATION)
            or set(panel["cohorts"]) != set(COHORTS)):
        raise ValueError("Independent allocation changed")
    verify_world(allocation)
    verify_admission(panel, allocation)
    reserved, _ = build()
    for case in chain.from_iterable(panel["cohorts"].values()):
        if (case["root_id"] != case["instance_id"] or case["exogenous_reference_id"] != case["reference_identity"]
                or (ROOT / case["path"]).parent != DEST / "scenes" / case["source"]):
            raise ValueError(f"Unexpected generated identity: {case['instance_id']}")
        for kind, field in IDENTITY_FIELDS.items():
            value = case[field]
            if value in reserved[kind]:
                raise ValueError(f"Independent scene repeats {kind}: {value}")
            reserved[kind].add(value)
    cohorts = dict(panel["cohorts"], recorded=panel["recorded"])
    if ({group: len(cases) for group, cases in cohorts.items()} != PAIR_COUNTS
            or allocation["pairs_per_cohort"] != PAIR_COUNTS["tail"]
            or allocation["recorded_windows"] != PAIR_COUNTS["recorded"]
            or allocation["recorded_recordings"] != 4
            or len({case["recording_id"] for case in cohorts["recorded"]}) != 4):
        raise ValueError("Independent cohort or recording size changed")
    for group, cases in cohorts.items():
        if len({case["instance_id"] for case in cases}) != len(cases):
            raise ValueError(f"Duplicate instance in {group}")
        for case in cases:
            if case["source"] != group or Path(case["path"]).stem != case["instance_id"]:
                raise ValueError(f"Scene identity differs from its location: {case['path']}")
            if file_hash(ROOT / case["path"]) != case["sha256"]:
                raise ValueError(f"Sealed scene changed: {case['path']}")
    return cohorts


if __name__ == "__main__":
    print({name: len(items) for name, items in verify().items()})
