"""Freeze new outcome-blind generated inputs for the three-source repair study."""

import fcntl
import json
import os
import sqlite3
from pathlib import Path

import torch
import yaml

from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.common.reporting import write_json
from ads.common.setup import REPO_ROOT, load_world
from ads.diffusion_planner.capability_materials import generate_pool
from ads.search.repair_comparison_search import SEED, SETTINGS
from tools.artifact_paths import resolve_artifact_path

OUTPUT = REPO_ROOT / "results/ads/highD/diffusion_planner/repair"
FINAL = OUTPUT / "independent"
ARCHIVE = REPO_ROOT / "results/ads/highD/failure_search"
HISTORY = REPO_ROOT / "results/ads/highD/training_inputs/baseline_corrections"
PRIOR = REPO_ROOT / "results/ads/highD/training_inputs"
DESIGN = REPO_ROOT / "doc/algorithm_design.md"
RUN = "diffusion_planner_three_source_repair"
WORK = REPO_ROOT / "results/ads/highD/diffusion_planner/repair/execution"

COUNT = 5000
KINDS = ("tail_generated", "natural_generated")
ARMS = ("early", "conservative", "recent")
CANDIDATES = ARMS

# Scientific naming for the three mutually disjoint long-tail failure subsets.
# Keys match the immutable frozen JSON/CSV identifiers so existing digests stay intact.
SUBSET_METADATA = {
    "early": {
        "scientific_id": "baseline_subset",
        "title_zh": "子集 1（基础子集搜索集）",
        "title_en": "Subset 1 (baseline subset search)",
        "acquisition": "Baseline risk-progressive subset search without operator feedback allocation, requalified under the unified full-window protocol (682 -> 419 qualified; 260 train / 31 roots, 111 known-danger val / 8 roots).",
    },
    "conservative": {
        "scientific_id": "full_budget_adaptive",
        "title_zh": "子集 2（满预算自适应搜索集）",
        "title_en": "Subset 2 (full-budget adaptive search)",
        "acquisition": "3-repeat cost-aware adaptive subset search with full 5,000 cumulative ADS calls (2,335 deduplicated qualified failures; 2,005 train / 29 roots, 224 known-danger val / 9 roots).",
    },
    "recent": {
        "scientific_id": "equal_cost_adaptive",
        "title_zh": "子集 3（等预算自适应搜索集）",
        "title_en": "Subset 3 (equal-cost adaptive search)",
        "acquisition": "3-repeat cost-aware adaptive subset search under equal complete-cost cutoff (2,114 qualified failures; 1,433 train / 19 roots, 537 known-danger val / 4 roots).",
    },
}


def read(path):
    return json.loads(resolve_artifact_path(path).read_text())


def reference(path):
    resolved = resolve_artifact_path(path)
    return dict(path=str(resolved.resolve()), sha256=file_hash(resolved))


def verify(ref):
    path = resolve_artifact_path(ref["path"])
    if path == REPO_ROOT / "hierarchical_world_model/config.yaml":
        from hierarchical_world_model.src.evaluation.frozen_assets import verify_frozen_assets

        verify_frozen_assets({"hierarchical_world_model/config.yaml": ref["sha256"]})
    elif file_hash(path) != ref["sha256"]:
        raise ValueError(f"frozen input changed: {path}")
    return path


def cohort_settings(run):
    settings = yaml.safe_load(SETTINGS.read_text())
    return {**settings, "run_kind": run}


def checked_inputs(path, *, purpose, kind, digest):
    if file_hash(path) != digest:
        raise ValueError("frozen evaluation identity manifest changed")
    rows = read(path)
    ids, roots, external = set(), set(), set()
    for row in rows:
        if file_hash(row["path"]) != row["file_sha256"]:
            raise ValueError("evaluation input bytes changed")
        instance = GeneratedInstance.load(row["path"])
        exogenous = array_hash(instance.event.exogenous_state.as_dict(), {})
        if (instance.instance_hash != row["instance_id"] or instance.root_sample_id != row["root"]
                or exogenous != row["exogenous_sha256"] or instance.purpose != purpose
                or instance.source_kind != kind):
            raise ValueError("evaluation instance identity, use or complete random realization differs")
        if row["instance_id"] in ids or row["root"] in roots or exogenous in external:
            raise ValueError("evaluation has related variants rather than independent generated inputs")
        ids.add(row["instance_id"])
        roots.add(row["root"])
        external.add(exogenous)
    return rows


def save_checkpoint(policy, path):
    temporary = path.with_name(path.name + ".tmp")
    policy.save(temporary)
    temporary.replace(path)


def save_once(path, body):
    if path.exists():
        if read(path) != body:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write_json(path, body)


def historical_usage():
    """Collect identities from the original usage ledgers, including historical final panels."""
    any_use, protected = set(), set()
    for directory, children, files in os.walk(OUTPUT.parents[1]):
        children[:] = [name for name in children if name not in {
            "attempts", "source_snapshot", "queries", "samples", "executions", "instances"
        } and Path(directory) / name != OUTPUT]
        if "usage.sqlite" not in files:
            continue
        path = Path(directory) / "usage.sqlite"
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as db:
            for identity, group in db.execute("SELECT identity, group_name FROM usage"):
                any_use.add(identity)
                if group in {"test", "validation"}:
                    protected.add(identity)
    return any_use, protected


def generate():
    completed = OUTPUT / "cohorts/sealed.json"
    if completed.is_file():
        seal = read(completed)
        for ref in seal["purpose_manifests"]["final_test"].values():
            verify(ref)
        return seal
    sealed_prior = read(ARCHIVE / "cohorts/sealed.json")
    official = REPO_ROOT / "ads/diffusion_planner/artifacts/model.pth"
    official_sha256 = file_hash(official)
    directory = WORK / "cohorts"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = cohort_settings(RUN)
        original_settings = ARCHIVE / "search/source_snapshot/ads/configs/safety_enhanced.yaml"
        verify({"path": original_settings, "sha256": sealed_prior["settings_sha256"]})
        contract = dict(master_seed=SEED, settings=reference(SETTINGS), design=reference(DESIGN),
                        stream=RUN, count=COUNT, outcome_queries=0, worlds=sealed_prior["world_assets"],
                        checkpoints={"official": official_sha256})
        save_once(OUTPUT / "cohorts/contract.json", contract)
        used, _ = historical_usage()
        exogenous = set()
        for kind in KINDS:
            for manifest in (
                PRIOR / "prior_independent_panels" / f"{kind}_identities.json",
                *(item[kind]["path"] for item in sealed_prior["purpose_manifests"].values()),
            ):
                exogenous.update(row["exogenous_sha256"] for row in read(manifest))
        torch.set_num_threads(1)
        manifests = {}
        for kind in KINDS:
            sampler, _, _, assets = load_world(settings, distribution=kind)
            del sampler
            if assets != contract["worlds"][kind]:
                raise ValueError(f"Generated world differs from historical {kind} world")
            paths, actual = generate_pool(settings, directory, name=kind, kind=kind,
                                          purpose="final_test", count=COUNT)
            if actual != assets or len(paths) != COUNT:
                raise ValueError("Incomplete or incompatible cohort")
            rows = []
            for path in paths:
                scene = GeneratedInstance.load(path)
                identity = "instance:" + scene.instance_hash
                root = "root:" + scene.root_sample_id
                exo = array_hash(scene.event.exogenous_state.as_dict(), {})
                if (identity in used or root in used or exo in exogenous or scene.parent_id is not None
                        or scene.purpose != "final_test" or scene.source_kind != kind or scene.assets != assets):
                    raise ValueError(f"Invalid or overlapping final scene {path}")
                used.update((root, identity))
                exogenous.add(exo)
                rows.append(dict(instance_id=scene.instance_hash, root=scene.root_sample_id,
                                 path=str(path), file_sha256=file_hash(path), exogenous_sha256=exo))
            manifest = OUTPUT / "cohorts" / f"{kind}_identities.json"
            save_once(manifest, rows)
            manifests[kind] = reference(manifest)
        save_once(OUTPUT / "cohorts/sealed.json", dict(contract=reference(OUTPUT / "cohorts/contract.json"),
                  purpose_manifests={"final_test": manifests}, policies_executed=0, world_assets=contract["worlds"]))



if __name__ == "__main__":
    generate()
