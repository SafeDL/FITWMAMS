"""Metered real calls and full trace evidence for the paired-search protocol."""

import gzip
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.common.rss import audit as audit_rss
from ads.common.setup import REPO_ROOT
from ads.search.paired_behavior import precontact_states

RESULTS_ROOT = REPO_ROOT / "results/ads/highD/training_inputs"


def snapshot_sources(output):
    """Freeze the executable dependencies shared by search and material collection."""
    sources = {}
    for directory in (
        "ads",
        "hierarchical_world_model/src",
        "normalizing_flow/src",
        "diffusion/src",
        "process_dataset/src",
        "HighwayEnv/highway_env",
    ):
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            relative = path.relative_to(REPO_ROOT)
            if any(part in {"tests", "idm"} for part in relative.parts):
                continue
            target = output / "source_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            sources[str(relative)] = file_hash(path)
    helper = REPO_ROOT / "tools/artifact_paths.py"
    relative = helper.relative_to(REPO_ROOT)
    target = output / "source_snapshot" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(helper, target)
    sources[str(relative)] = file_hash(helper)
    return sources


def append_record(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def resource_header(ledger):
    return {
        "caps": asdict(ledger.caps),
        "used": dict(ledger.used),
        "pending": ledger.calls[ledger.pending] if ledger.pending is not None else None,
        "call_count": len(ledger.calls),
        "call_journal": "calls.jsonl",
    }


class MeteredCalls:
    def __init__(self, ledger, directory):
        self.ledger, self.directory = ledger, Path(directory)
        self.deadline = None
        self.directory.mkdir(parents=True, exist_ok=True)

    def call(
        self,
        kind,
        function,
        *,
        instance_id="",
        physics_limit=0,
        generation_counter=None
    ):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            from ads.search.paired_state import BudgetExceeded

            raise BudgetExceeded("active_wall_s")
        token = self.ledger.reserve(
            kind, physics_limit=physics_limit, instance_id=instance_id
        )
        # Persist before starting: an interruption never looks like a free call.
        append_record(
            self.directory / "calls.jsonl",
            {"event": "reserved", **self.ledger.calls[token]},
        )
        write_json(self.directory / "resources.json", resource_header(self.ledger))
        if kind == "ads" and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        wall, cpu = time.perf_counter(), time.process_time()
        generation_before = generation_counter() if generation_counter else 0
        try:
            result = function()
            if kind == "ads" and torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except BaseException:
            # Keep the unresolved full reservation for audit and explicit recovery.
            write_json(self.directory / "resources.json", resource_header(self.ledger))
            raise
        generation_steps = generation_counter() - generation_before if generation_counter else 0
        self.ledger.settle(
            token,
            physics_steps=(len(result.states) - 1 if kind != "generation"
                           else generation_steps if physics_limit else 0),
            wall_s=time.perf_counter() - wall,
            cpu_s=time.process_time() - cpu,
            status="rejected" if result is None else "complete",
        )
        if generation_counter:
            self.ledger.calls[token]["generation_internal_physics_steps"] = generation_steps
            self.ledger.used["generation_internal_physics_steps"] += generation_steps
        append_record(
            self.directory / "calls.jsonl",
            {"event": "settled", **self.ledger.calls[token]},
        )
        write_json(self.directory / "resources.json", resource_header(self.ledger))
        return result


def save_trace(directory, name, result):
    directory = Path(directory)
    path = directory / (name + ".npz")
    arrays = {"states": result.states, "controls": result.controls}
    diagnostics = result.diagnostics
    keys = (
        sorted(set.intersection(*(set(row) for row in diagnostics)))
        if diagnostics
        else []
    )
    for key in keys:
        arrays["diagnostic_" + key] = np.stack([row[key] for row in diagnostics])
    np.savez_compressed(path, **arrays)
    report = {
        "path": str(path.resolve()),
        "sha256": file_hash(path),
        "input_instance_hash": result.instance.instance_hash,
        "physics_steps": len(result.states) - 1,
    }
    lines = result.instance.event.geometry.centerlines
    if any(np.ptp(np.asarray(line)[:, 1]) > 1e-5 for line in lines):
        report["rss"] = {"status": "not_applicable_nonstraight_geometry"}
    else:
        prefix = (
            precontact_states(result) if hasattr(result, "record") else result.states
        )
        rss = audit_rss(
            prefix,
            result.instance.event.valid,
            result.instance.event.vehicle_dimensions,
        )
        rss_path = directory / (name + ".rss.json.gz")
        rss_path.write_bytes(
            gzip.compress(
                json.dumps(rss, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
        report["rss"] = {
            "status": "audited",
            "path": str(rss_path.resolve()),
            "sha256": file_hash(rss_path),
            "parameter_id": rss["parameter_id"],
            "summary": rss["summary"],
            "schema": rss["schema"],
            "collision_responsibility_assigned": False,
        }
    if hasattr(result, "execution"):
        report.update(
            candidate=asdict(result.execution.candidate),
            success=bool(result.success),
            qualification=result.qualification,
            dependencies=result.dependencies,
        )
    else:
        report["record"] = result.record
    write_json(directory / (name + ".json"), report)
    return report
