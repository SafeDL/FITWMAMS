"""Freeze and evaluate five CaRL policies on newly sealed independent panels."""

import csv
import fcntl
import platform
from collections import Counter

import numpy as np
import torch

from ads.carl.policy import CaRLPolicy
from ads.carl.repair_audit import isolation
from ads.carl.repair_evaluation import compare, evaluate
from ads.carl.repair_interaction import CaRLStudentPolicy
from ads.carl.repair_protocol import (
    KEEP,
    KINDS,
    OFFICIAL,
    OUTPUT,
    SEARCH,
    SEED,
    SUBSETS,
    WORK,
    native_manifest,
    read,
    reference,
    save_once,
    verify,
    verify_world,
)
from ads.carl.repair_train import training_report
from ads.common.instances import GeneratedInstance
from ads.common.setup import REPO_ROOT
from ads.diffusion_planner.repair_cohorts import checked_inputs

ARMS = ("official", *SUBSETS)
DIRECTORY = OUTPUT / "independent"
EXECUTIONS = WORK / "evaluation/final_test"
FIELDS = (
    "collision",
    "offroad",
    "collision_or_offroad",
    "full_traffic_safe",
    "npc_collision",
    "stalled",
    "avoidable_stop",
    "sustained_low_speed",
    "progress_m",
    "physics_steps",
    "interaction_type",
    "policy_decisions",
    "front_brake_retained_decisions",
)
CATEGORIES = ("repaired", "maintained", "persistent", "regression")


def event_category(before, after):
    """Only full-traffic-safe outcomes count as clean repairs or preservation."""
    if before["collision_or_offroad"]:
        return "repaired" if after["full_traffic_safe"] else "persistent"
    if after["collision_or_offroad"]:
        return "regression"
    if before["full_traffic_safe"] and after["full_traffic_safe"]:
        return "maintained"
    return "other_traffic_failure"


def policies():
    recipe = read(OUTPUT / "development/recipe_freeze.json")
    interaction = recipe["interaction_projection"]
    paths = {
        arm: training_report(
            arm,
            "final",
            interaction,
            recipe["balanced_retention"],
            recipe["road_edge_retention"],
            recipe["relative_steering_retention"],
        )
        for arm in SUBSETS
    }
    reports = {arm: read(path) for arm, path in paths.items()}
    first = reports[SUBSETS[0]]
    if any(first["retention_samplers"] != r["retention_samplers"] for r in reports.values()):
        raise ValueError("Common material sampling order differs between policies")
    for key in ("native", "keep", "suffix"):
        expected = dict(native=16000, keep=6000, suffix=2000)[key]
        if any(r["exposures"][key] != expected for r in reports.values()):
            raise ValueError("Common material exposure counts differ")
    if any(reports[s]["exposures"]["correction"] != 8000 for s in SUBSETS):
        raise ValueError("Correction exposures differ from declared quota")
    contracts = {arm: read(verify(report["contract"])) for arm, report in reports.items()}
    common = []
    for contract in contracts.values():
        if not contract["correction_enabled"] or contract["quotas"]["correction"] != 32:
            raise ValueError("The correction toggle and quota differ from the policy arm")
        normalized = {
            k: v for k, v in contract.items() if k not in ("subset", "correction_enabled", "quotas")
        }
        normalized["quotas"] = {k: v for k, v in contract["quotas"].items() if k != "correction"}
        common.append(normalized)
    if any(c != common[0] for c in common):
        raise ValueError("Training recipes differ beyond the correction subset")
    if any(r["trainable"] != first["trainable"] for r in reports.values()):
        raise ValueError("Trainable modules differ")
    verify(contracts[SUBSETS[0]]["objective"])
    original = CaRLPolicy.load(OFFICIAL).network.state_dict()
    checks = {}
    for arm, report in reports.items():
        restored = CaRLStudentPolicy.load(verify(report["candidate"])).network.state_dict()
        frozen = [name for name in original if name not in report["trainable"]]
        if any(not torch.equal(original[name], restored[name]) for name in frozen):
            raise ValueError("Frozen parameters changed: " + arm)
        if (
            report["steps"] != 250
            or not report["strict_load"]
            or len(report["losses"]) != 250
            or report["native_strict_load"] == interaction
        ):
            raise ValueError("Incomplete or incompatible CaRL training result")
        checks[arm] = dict(
            frozen_tensors_unchanged=len(frozen),
            strict_load=True,
            native_strict_load=not interaction,
            report=reference(paths[arm]),
        )
        verify(report["deployment"])
    return {"official": reference(OFFICIAL), **{arm: r["deployment"] for arm, r in reports.items()}}, dict(
        common_retention_sampler_identity=first["retention_samplers"],
        exposures={arm: r["exposures"] for arm, r in reports.items()},
        policies=checks,
        objective=contracts[SUBSETS[0]]["objective"],
    )


def source_files():
    directories = (
        "ads/carl",
        "ads/common",
        "hierarchical_world_model/src",
        "normalizing_flow/highD",
        "normalizing_flow/shared",
        "diffusion/highD",
        "diffusion/shared",
        "process_dataset/highD",
        "process_dataset/shared",
        "HighwayEnv/highway_env",
    )
    paths = {p for directory in directories for p in (REPO_ROOT / directory).rglob("*.py")}
    paths.update(
        REPO_ROOT / p
        for p in (
            "ads/diffusion_planner/repair_reached_action_diagnostics.py",
            "ads/diffusion_planner/repair_cohorts.py",
            "ads/diffusion_planner/repair_paper_evidence.py",
            "ads/diffusion_planner/capability_materials.py",
            "ads/failure_search/paired_statistics.py",
            "ads/failure_search/semantic_strata.py",
            "ads/failure_search/paired_behavior.py",
            "tools/artifact_paths.py",
            "tools/evt.py",
            "tools/playback_style.py",
            "ads/configs/highd.yaml",
        )
    )
    return [reference(p) for p in sorted(paths)]


def freeze(models, training, diagnostic):
    path = DIRECTORY / "freeze.json"
    if path.exists():
        body = read(path)
        if (
            body["models"] != models
            or body["training_checks"] != training
            or body["development_control"] != diagnostic
        ):
            raise ValueError("Cannot resume a different frozen experiment")
        for ref in [
            *body["sources"],
            *body["world"]["files"],
            body["protocol"],
            body["cohorts"],
            body["isolation"],
            body["development_control"],
            *body["materials"],
        ]:
            verify(ref)
        return body
    if any(EXECUTIONS.rglob("*.json")):
        raise ValueError("Final policy outputs predate this freeze")
    seal = read(OUTPUT / "cohorts/sealed.json")
    for kind in KINDS:
        ref = seal["purpose_manifests"]["final_test"][kind]
        rows = checked_inputs(ref["path"], purpose="final_test", kind=kind, digest=ref["sha256"])
        if len(rows) != 5000:
            raise ValueError("Expected 5,000 sealed inputs per panel")
        for row in rows:
            scene = GeneratedInstance.load(row["path"])
            if scene.parent_id is not None or scene.assets != seal["world_assets"][kind]:
                raise ValueError("Final input is a variant or uses a different world")
    isolation_path = DIRECTORY / "isolation.json"
    if not isolation_path.exists():
        save_once(isolation_path, isolation())
    evidence = read(isolation_path)
    if (
        evidence["cohorts"] != reference(OUTPUT / "cohorts/sealed.json")
        or evidence["shared"] != 0
        or evidence["final_roots"] != 10000
    ):
        raise ValueError("Incomplete final isolation proof")
    materials = [OUTPUT / "materials/annotated_split.json", KEEP, OUTPUT / "suffixes/materials.json"]
    materials.append(native_manifest())
    materials.extend(verify(ref) for ref in read(materials[0])["banks"].values())
    materials.extend(
        OUTPUT / "materials" / name
        for name in ("storage.json", "keep_isolation.json", "suffix_isolation.json")
    )
    body = dict(
        models=models,
        training_checks=training,
        development_control=diagnostic,
        protocol=reference(DIRECTORY / "protocol.md"),
        cohorts=reference(OUTPUT / "cohorts/sealed.json"),
        isolation=reference(isolation_path),
        materials=[reference(p) for p in materials],
        world=verify_world(),
        sources=source_files(),
        seed=SEED,
        horizon_seconds=5.96,
        policies_before_freeze=0,
        execution_root=str(EXECUTIONS),
        count_per_panel=5000,
        total_policy_executions=40000,
        statistics=dict(
            primary="paired collision and combined violation difference vs official",
            method="paired_discordance_exact_binomial_bonferroni",
            alpha=0.05,
            scope="fixed checkpoints and generated highD world; one optimizer seed",
        ),
        gif_selection=dict(
            categories=CATEGORIES,
            order="lexicographic instance_id; cycle candidates across category slots",
            maximum=16,
            missing_categories="zero; no filler examples",
        ),
        runtime=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
        ),
    )
    save_once(path, body)
    return body


def search_evidence():
    import pandas as pd

    directory = SEARCH / "carl/comparison"
    report = read(directory / "report.json")
    outputs = pd.read_csv(directory / "outputs.csv")
    geometry = read(directory / "trajectory_geometry.json")["coverage"]
    quantity = report["means"]["qualified"]
    gain = quantity["allocated"] / quantity["uniform"] - 1 if quantity["uniform"] else None
    roots = {
        m: [
            int(outputs[(outputs.method == m) & (outputs.repetition == r)].root_id.nunique())
            for r in range(3)
        ]
        for m in ("allocated", "uniform")
    }
    coverage = {}
    for radius in (0.25, 0.5, 1.0, 2.0, 4.0):
        values = {
            m: [r["cover_representatives"] for r in geometry if r["method"] == m and r["radius_m"] == radius]
            for m in roots
        }
        coverage[str(radius)] = dict(
            values=values,
            mean_increased=bool(np.mean(values["allocated"]) > np.mean(values["uniform"])),
            all_repeats_increased=all(
                a > b for a, b in zip(values["allocated"], values["uniform"], strict=True)
            ),
        )
    interruption = SEARCH / "carl/repeat_1/allocated/recovery.json"
    return dict(
        relative_quantity_gain=gain,
        roots=roots,
        geometry=coverage,
        rule_combinations=report["means"]["known_contexts"],
        interruption=reference(interruption) if interruption.exists() else None,
        report=reference(directory / "report.json"),
        behavior_coverage=reference(directory / "behavior_coverage.csv"),
    )


def archive(panels, models):
    results = {s: {} for s in SUBSETS}
    categories = {s: {} for s in SUBSETS}
    summaries, effects, contexts, progress = [], [], [], []
    pairs = DIRECTORY / "paired.csv"
    executions = DIRECTORY / "executions.csv"

    def failure_type(record):
        return (
            "collision+offroad"
            if record["collision"] and record["offroad"]
            else "collision"
            if record["collision"]
            else "offroad"
            if record["offroad"]
            else "none"
        )

    with pairs.open("w", newline="") as paired, executions.open("w", newline="") as long:
        writer, rows = csv.writer(paired), csv.writer(long)
        writer.writerow(
            (
                "panel",
                "instance_id",
                "root",
                "exogenous_sha256",
                "policy_stream_id",
                *[f"{arm}_{f}" for arm in ARMS for f in FIELDS],
                *[f"{s}_{f}" for s in SUBSETS for f in ("outcome_category", "failure_type_transition")],
            )
        )
        rows.writerow(
            (
                "panel",
                "policy",
                "instance_id",
                "root",
                "exogenous_sha256",
                "policy_stream_id",
                "model_sha256",
                "trace_path",
                "trace_sha256",
                *FIELDS,
            )
        )
        for kind, identities in panels.items():
            if len(identities) != 5000 or any(
                len({r[k] for r in identities}) != 5000 for k in ("root", "instance_id", "exogenous_sha256")
            ):
                raise ValueError("Archive requires complete independent 5,000-instance panels")
            measured = {
                arm: [read(EXECUTIONS / kind / arm / (r["instance_id"] + ".json")) for r in identities]
                for arm in ARMS
            }
            for arm, outcomes in measured.items():
                for identity, item in zip(identities, outcomes, strict=True):
                    if item["input"] != identity or item["model"] != models[arm]:
                        raise ValueError("Final execution differs from frozen input/model")
                    verify(item["trace"])
                summaries.append(
                    dict(
                        panel=kind,
                        policy=arm,
                        n=len(outcomes),
                        **{
                            f: sum(r["record"][f] for r in outcomes)
                            for f in (
                                "collision",
                                "offroad",
                                "collision_or_offroad",
                                "full_traffic_safe",
                                "npc_collision",
                                "stalled",
                                "avoidable_stop",
                                "policy_decisions",
                                "front_brake_retained_decisions",
                            )
                        },
                        front_brake_active_instances=sum(
                            r["record"]["front_brake_retained_decisions"] > 0 for r in outcomes
                        ),
                        mean_progress_m=float(np.mean([r["record"]["progress_m"] for r in outcomes])),
                    )
                )
            contrasts = []
            for subset in SUBSETS:
                results[subset][kind] = {"official": compare(measured["official"], measured[subset])}
                contrasts.extend((subset, ref, value) for ref, value in results[subset][kind].items())
            for candidate, reference_arm, metrics in contrasts:
                progress.append(
                    dict(
                        panel=kind,
                        candidate=candidate,
                        reference=reference_arm,
                        safe_reference_instances=metrics["safe_progress_instances"],
                        safe_reference_median_delta_m=metrics["safe_progress_median_delta_m"],
                    )
                )
                contexts.extend(
                    dict(
                        panel=kind,
                        candidate=candidate,
                        reference=reference_arm,
                        interaction=interaction,
                        **counts,
                    )
                    for interaction, counts in metrics["collision_by_interaction"].items()
                )
                for metric in ("collision", "offroad", "collision_or_offroad", "stalled", "avoidable_stop"):
                    value = metrics[metric]
                    effects.append(
                        dict(
                            panel=kind,
                            candidate=candidate,
                            reference=reference_arm,
                            metric=metric,
                            before=value["before"],
                            after=value["after"],
                            eliminated=value["repaired"],
                            added=value["added"],
                            persistent=value["persistent"],
                            before_rate_percent=100 * value["before_rate"],
                            after_rate_percent=100 * value["after_rate"],
                            difference_pp=100 * value["difference_after_minus_before"],
                            ci95_low_pp=100 * value["confidence_interval"][0],
                            ci95_high_pp=100 * value["confidence_interval"][1],
                            one_sided95_upper_pp=100 * value["one_sided_upper"],
                            alpha=value["alpha"],
                            method=value["method"],
                        )
                    )
            counters = {s: Counter() for s in SUBSETS}
            for i, identity in enumerate(identities):
                items = {arm: measured[arm][i] for arm in ARMS}
                if (
                    len(
                        {
                            (r["record"]["assets_hash"], r["record"]["policy_stream_id"])
                            for r in items.values()
                        }
                    )
                    != 1
                ):
                    raise ValueError("Four-policy random realization or world mismatch")
                before = items["official"]["record"]
                labels = []
                for subset in SUBSETS:
                    after = items[subset]["record"]
                    category = event_category(before, after)
                    counters[subset][category] += 1
                    labels.extend((category, failure_type(before) + "->" + failure_type(after)))
                writer.writerow(
                    (
                        kind,
                        identity["instance_id"],
                        identity["root"],
                        identity["exogenous_sha256"],
                        before["policy_stream_id"],
                        *[items[a]["record"][f] for a in ARMS for f in FIELDS],
                        *labels,
                    )
                )
                for arm, item in items.items():
                    rows.writerow(
                        (
                            kind,
                            arm,
                            identity["instance_id"],
                            identity["root"],
                            identity["exogenous_sha256"],
                            item["record"]["policy_stream_id"],
                            item["model"]["sha256"],
                            item["trace"]["path"],
                            item["trace"]["sha256"],
                            *[item["record"][f] for f in FIELDS],
                        )
                    )
            for subset in SUBSETS:
                categories[subset][kind] = {
                    name: counters[subset][name] for name in (*CATEGORIES, "other_traffic_failure")
                }
    for name, table in (
        ("summary", summaries),
        ("paired_effects", effects),
        ("collision_context", contexts),
        ("progress", progress),
    ):
        with (DIRECTORY / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    search = search_evidence()
    report = dict(
        freeze=reference(DIRECTORY / "freeze.json"),
        valid_pairs=10000,
        execution_records=40000,
        missing_pairs=0,
        results=results,
        search=search,
        outcome_categories=categories,
        paired_csv=reference(pairs),
        executions_csv=reference(executions),
        execution_audit=reference(DIRECTORY / "execution_audit.json"),
        summary_csv=reference(DIRECTORY / "summary.csv"),
        paired_effects_csv=reference(DIRECTORY / "paired_effects.csv"),
        collision_context_csv=reference(DIRECTORY / "collision_context.csv"),
        progress_csv=reference(DIRECTORY / "progress.csv"),
    )
    save_once(DIRECTORY / "report.json", report)
    return report


def run():
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "independent.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models, checks = policies()
        from ads.carl.repair_cohorts import generate

        generate()
        diagnostic = read(OUTPUT / "development/recipe_freeze.json")["development"]
        protocol = DIRECTORY / "protocol.md"
        if not protocol.exists():
            protocol.write_text(
                """# CaRL 三子集独立评价协议

三个互斥纠正子集在开发定型后冻结。新生成长尾和常规自然总体各5,000独立实例，四策略（官方原版与三个训练子集修复版）共40,000次执行，窗口5.96s，共享初态、完整外生实现和策略随机流。
评价指标：每个子集修复策略相对官方原版在长尾与常规面板上的碰撞、越界及碰撞或越界联合事件计数、配对率差及精确边缘二项Bonferroni 95%置信区间（alpha=0.05），并记录避让停车、停滞及官方全交通安全子集的行驶进度变化诊断。
全交通修复须149步全窗几何及后端诊断均安全。失效类型转换、持续失效及新增回归全部保留于逐例CSV与原始轨迹。GIF按两面板四类结局各最多2例，共最多16组；在类内循环候选并取字典序首例，缺失类别不补造。
""",
                encoding="utf-8",
            )
        frozen = freeze(models, checks, diagnostic)
        seal = read(verify(frozen["cohorts"]))
        panels = {kind: read(verify(seal["purpose_manifests"]["final_test"][kind])) for kind in KINDS}
        for kind, identities in panels.items():
            for arm, model in models.items():
                evaluate(identities, verify(model), EXECUTIONS / kind / arm, purpose="final_test")
        from ads.carl.repair_audit import executions as audit_executions

        audit_executions()
        report = archive(panels, models)
        from ads.carl.repair_paper_evidence import independent

        independent()
    return report


if __name__ == "__main__":
    run()
