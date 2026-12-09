"""Verify final families and complete external random realizations against archived uses."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ads.common.instances import GeneratedInstance, array_hash, file_hash
from ads.common.setup import REPO_ROOT
from ads.diffusion_planner.repair_cohorts import ARCHIVE, HISTORY, OUTPUT, PRIOR, read, reference, save_once, verify
from ads.diffusion_planner.repair_materials import MATERIALS
from tools.artifact_paths import resolve_artifact_path


def identity(path):
    instance = GeneratedInstance.load(path)
    return instance.instance_hash, instance.parent_id, instance.root_sample_id, array_hash(
        instance.event.exogenous_state.as_dict(), {})


def audit(cohort_path, *, evaluation_protocol=None):
    seal = read(cohort_path)
    final = [r for ref in seal["purpose_manifests"]["final_test"].values() for r in read(verify(ref))]
    ids, roots, exo = ({r[key] for r in final} for key in ("instance_id", "root", "exogenous_sha256"))
    if not len(final) == len(ids) == len(roots) == len(exo):
        raise ValueError("Final cohorts share a physical family or an external realization")
    def check(i, p, r, e):
        if i in ids or p in ids or r in roots or e in exo:
            raise ValueError(f"Historical input intersects final holdout: {i}")
    counts = Counter()
    sources = read(HISTORY / "sources.json")
    jobs = [("early_search", path) for path in sources["paths"].values()]
    for search in [*(PRIOR / "full_budget_search").glob("repeat_*/search"),
                   *(ARCHIVE.parent / "diffusion_planner/search").glob("repeat_*/*/search"),
                   *(ARCHIVE.parent / "carl/search").glob("repeat_*/*/search")]:
        with (search / "attempts.jsonl").open() as f:
            for line in f:
                a = json.loads(line)
                if a["instance_id"]:
                    jobs.append((str(search.relative_to(REPO_ROOT)), search / "attempts" /
                                 f"{a['attempt']:06d}" / "instance.npz"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for (name, _), row in zip(jobs, pool.map(identity, [p for _, p in jobs], chunksize=24), strict=True):
            check(*row)
            counts[name] += 1
    keep_report = read(PRIOR / "full_budget_materials/successful_keep.json")
    manifests = list(keep_report["identity_manifests"].items())
    old = read(ARCHIVE / "cohorts/sealed.json")
    for role in old["purpose_manifests"].values():
        manifests.extend((ref["path"], ref["sha256"]) for ref in role.values())
    for name, digest in manifests:
        if file_hash(name) != digest:
            raise ValueError(f"Historic protected manifest changed: {name}")
        for row in read(resolve_artifact_path(name)):
            check(row["instance_id"], None, row["root"], row["exogenous_sha256"])
            counts[Path(name).name] += 1
    for r in read(MATERIALS / "keep_inventory.json")["rows"]:
        check(r["instance"], r["parent"], r["root"], r["exogenous"])
        counts["all_historical_keep"] += 1
    production = read(PRIOR / "full_budget_search/protocol.json")
    recent = read(ARCHIVE / "search_protocol.json")
    official = read(ARCHIVE / "repair_protocol.json")["official"]["diffusion_planner"]["sha256"]
    if not (production["policy_sha256"] == recent["policies"]["diffusion_planner"] == official):
        raise ValueError("Historical searches used different deployments")
    files = ["ads/common/" + name + ".py" for name in (
        "control", "environment", "world", "evaluation", "observations", "randomness", "expert", "safety")]
    files += ["ads/common/nuplan/policy.py", "ads/common/nuplan/features.py", "ads/common/nuplan/teacher.py",
              "ads/diffusion_planner/label_tracking.py", "hierarchical_world_model/src/qualification.py",
              "hierarchical_world_model/src/highway.py", "hierarchical_world_model/src/takeover.py",
              "hierarchical_world_model/src/shared_evaluation.py"]
    files += [k for k in production["source_manifest"] if k.startswith(("HighwayEnv/highway_env/",
              "hierarchical_world_model/src/stochastic_drivers/", "hierarchical_world_model/src/core/dynamics"))]
    archived = {k: production["source_manifest"][k] for k in files}
    signatures = {k: file_hash(REPO_ROOT / k) for k in files}
    changes = {k for k in files if signatures[k] != archived[k]}
    amendments = {}
    if changes:
        policy = "ads/common/nuplan/policy.py"
        if changes != {policy} or evaluation_protocol is None:
            raise ValueError("Archived physical execution dependencies require rechecking")
        protocol = read(verify(evaluation_protocol))
        retry = protocol["nonfinite_retry_amendment"]
        path = str(REPO_ROOT / policy)
        previous = {r["path"]: r["sha256"] for r in retry["previous_implementations"]}
        current = {r["path"]: r["sha256"] for r in protocol["sources"]}
        if (not retry["registered_before_any_candidate_or_independent_evaluation"]
                or previous.get(path) != archived[policy] or current.get(path) != signatures[policy]):
            raise ValueError("Planner dependency change does not match the frozen non-finite retry amendment")
        amendments["nonfinite_retry"] = dict(
            protocol=evaluation_protocol, path=policy,
            archived_sha256=archived[policy], active_sha256=signatures[policy])
    return dict(cohorts=reference(cohort_path), historic_inputs_checked=dict(counts),
                final_roots=len(final), final_exogenous=len(final), shared=0,
                common_official_sha256=official, archived_physical_execution=archived,
                **({"evaluation_amendments": amendments} if amendments else {}),
                conservative_selection_provenance=production["world_compatibility"]["selection"])


def run():
    save_once(MATERIALS / "isolation.json", audit(OUTPUT / "cohorts/sealed.json"))


if __name__ == "__main__":
    run()
