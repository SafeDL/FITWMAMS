"""Generate isolated cohorts and load qualified retention samples."""

import csv
import json
import time

import numpy as np
import torch

from tools.artifact_paths import relocate_artifact_references, resolve_artifact_path

from ads.common.instances import (
    GeneratedInstance,
    GeneratedSource,
    InstanceStore,
    UsageLedger,
    array_hash,
    file_hash,
)
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.common.setup import REPO_ROOT, load_world
from ads.common.nuplan.features import rear_offset
from ads.common.nuplan.teacher import demonstration
from hierarchical_world_model.src.qualification import execution_qualification


def check_used_holdout(instance, used):
    if (instance.root_sample_id in used or instance.instance_hash in used
            or instance.parent_id in used
            or array_hash(instance.event.exogenous_state.as_dict(), {}) in used):
        raise ValueError(f"Previously evaluated holdout in generated pool: {instance.root_sample_id}")


def generate_pool(settings, output, *, name, kind, purpose, count):
    started = time.perf_counter()
    sampler, _, _, assets = load_world(settings, distribution=kind)
    ledger = UsageLedger(output / "usage.sqlite")
    store = InstanceStore(output / "instances" / name, purpose=purpose, ledger=ledger)
    if len(store) > count:
        raise ValueError("Generated cohort exceeds the frozen requested size")
    source = GeneratedSource(
        sampler,
        assets,
        master_seed=settings["master_seed"],
        purpose=purpose,
        stream=named_stream(settings["run_kind"], name),
        source_kind=kind,
    )
    path = output / "generation" / (name + ".json")
    previous = json.loads(path.read_text()) if path.exists() else {}
    if previous and previous["assets"] != assets:
        raise ValueError("Generation checkpoint belongs to a different frozen world")
    with (REPO_ROOT / "results/ads/highD/training_inputs/used_holdouts.csv").open(newline="") as stream:
        used = {identity for row in csv.DictReader(stream) for identity in row.values()}
    stored_index = 0
    for instance in store:
        check_used_holdout(instance, used)
        stored_index = max(stored_index, instance.source_metadata["prior_draw_index"] + 1)
    source.index = max(stored_index, previous.get("next_draw_index", 0))
    source.rejections = previous.get("rejections", [])
    before = len(store)
    for start in range(before, count, settings["runtime"]["generation_batch_size"]):
        try:
            for instance in source.sample(
                min(settings["runtime"]["generation_batch_size"], count - start)
            ):
                check_used_holdout(instance, used)
                store.add(instance)
        finally:
            write_json(
                path,
                {
                    "instances": len(store),
                    "qualified_target": count,
                    "assets": assets,
                    "next_draw_index": source.index,
                    "rejections": source.rejections,
                    "rejected_draws": len(source.rejections),
                    "new_instances_total": previous.get("new_instances_total", 0)
                    + len(store)
                    - before,
                    "elapsed_s_total": previous.get("elapsed_s_total", 0.0)
                    + time.perf_counter()
                    - started,
                },
            )
        print(f"Generate {name}: {len(store)}/{count}", flush=True)
    del sampler
    torch.cuda.empty_cache()
    return sorted(store.paths), assets


def qualified(entry):
    row = entry["record"]
    if row["safety_failure"] or row["stalled"] or not entry.get("trajectory"):
        return False
    if "traffic_qualification" not in entry:
        instance = GeneratedInstance.load(entry["instance_path"])
        with np.load(resolve_artifact_path(entry["trajectory"]), allow_pickle=False) as data:
            diagnostics = {
                name: data["diagnostic_" + name]
                for name in ("crashed", "offroad")
                if "diagnostic_" + name in data.files
            }
            entry["traffic_qualification"] = execution_qualification(
                instance.event, data["states"], [diagnostics]
            )
        if entry["traffic_qualification"]["qualified"] and set(diagnostics) != {
            "crashed",
            "offroad",
        }:
            entry["traffic_qualification"] = {
                "qualified": False,
                "reasons": ["missing_execution_diagnostics"],
            }
        if row.get("npc_collision", False):
            entry["traffic_qualification"]["qualified"] = False
            entry["traffic_qualification"]["reasons"].append(
                "recorded_background_collision"
            )
    return entry["traffic_qualification"]["qualified"]


class KeepSamples:
    """Decode only requested frames while all successful frames remain in the pool."""

    def __init__(self, report):
        report = relocate_artifact_references(report)
        self.entries, self.metadata, self.indices = report["keep"], [], []
        protected = set(report["protected_roots"])
        for index, entry in enumerate(self.entries):
            instance = GeneratedInstance.load(entry["instance_path"])
            if (
                instance.root_sample_id in protected
                or instance.purpose in {"development", "final_test"}
                or (
                    instance.source_kind == "empirical_natural"
                    and instance.source_metadata["source_split"] not in {"train", "val"}
                )
                or not qualified(entry)
                or file_hash(entry["trajectory"]) != entry["trajectory_sha256"]
            ):
                raise ValueError("Keep material purpose, safety or provenance changed")
            with np.load(resolve_artifact_path(entry["trajectory"]), allow_pickle=False) as data:
                count = len(data["states"])
            offset = rear_offset(instance.event.vehicle_dimensions)
            for frame in range(0, count - 3, 5):
                self.indices.append((index, frame))
                self.metadata.append(
                    {
                        "scene_id": instance.root_sample_id,
                        "instance_id": instance.instance_hash,
                        "frame_id": frame,
                        "rear_offset_m": offset,
                        "domain": "keep",
                        "label_source": "policy_success",
                        "purpose": "repair",
                        "source_kind": instance.source_kind,
                        "policy_random_mode": entry["record"]["policy_random_mode"],
                        "policy_stream_id": entry["record"]["policy_stream_id"],
                        "reference_risk": float(entry["record"]["event_risk"]),
                    }
                )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        entry_index, frame = self.indices[index]
        entry = self.entries[entry_index]
        instance = GeneratedInstance.load(entry["instance_path"])
        with np.load(resolve_artifact_path(entry["trajectory"]), allow_pickle=False) as data:
            produced = demonstration(
                instance, data["states"], "diffusion_planner", frames=[frame]
            )[0]
        produced.update(self.metadata[index])
        return produced
