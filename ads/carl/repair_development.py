"""One prespecified recipe, developed on the full-budget subset before parallel fitting."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ads.carl.front_brake_policy import CaRLFrontBrakePolicy, protects, target_acceleration
from ads.carl.policy import CaRLPolicy
from ads.carl.repair_evaluation import compare, dangerous_identities, evaluate
from ads.carl.repair_interaction import CONTEXT_SIZE, CaRLStudentPolicy, corridor_context
from ads.carl.repair_keep import requested_accelerations
from ads.carl.repair_objective import actor, actuator
from ads.carl.repair_protocol import (
    INPUTS,
    KEEP,
    KINDS,
    OFFICIAL,
    OUTPUT,
    SEED,
    SUBSETS,
    WORK,
    development,
    native_manifest,
    read,
    reference,
    save_once,
    settings,
    verify,
)
from ads.carl.repair_samples import Samples, collate
from ads.carl.repair_train import train, variant_name
from ads.common.environment import PolicyEnvironment
from ads.common.instances import GeneratedInstance, json_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.world import FrozenWorldFactory


def freeze_anchors():
    """Freeze outcome-blind held-out actor anchors across retention and correction strata."""
    path = OUTPUT / "development/fixed_anchors.json"
    if path.exists():
        return read(path)
    split = read(OUTPUT / "materials/annotated_split.json")
    keep = read(KEEP)
    corrections = read(verify(split["banks"][SUBSETS[1] + "/validation"]))["entries"]
    banks = {
        "correction": Samples(corrections, domain="correction"),
        "keep": Samples(keep["validation"], domain="keep"),
    }
    selected = []
    for domain, samples in banks.items():
        grouped = defaultdict(list)
        strata = (
            ("following_braking", "lateral_avoidance", "free_flow", "open_road_overbraking")
            if domain == "keep"
            else ("critical_window",)
        )
        for label in strata:
            grouped.clear()
            for i, m in enumerate(samples.metadata):
                if m[label]:
                    grouped[m["scene_id"]].append(i)
            roots = sorted(grouped, key=lambda root: json_hash([SEED, domain, label, root]))[:64]
            for root in roots:
                i = grouped[root][0]
                m = samples.metadata[i]
                row = samples.entries[m["entry"]]
                selected.append(
                    dict(
                        domain=domain,
                        root=root,
                        instance_id=m["instance_id"],
                        frame=m["frame_id"],
                        stratum=label,
                        labels=row["anchor_labels"],
                        tensors=row["tensors"],
                        anchor=m["anchor"],
                        length=samples[i]["length"],
                        steps=samples[i]["steps"],
                    )
                )
    native = read(native_manifest())["scenes"]["development"]
    for r in native:
        selected.append(
            dict(
                domain="native_development",
                root=r["source"]["token"],
                instance_id=r["source"]["token"],
                tensors=dict(path=r["path"], sha256=r["sha256"]),
                anchor=0,
                frame=0,
                length=5.176,
                steps=5,
            )
        )
    report = dict(
        seed=SEED,
        selection="First eligible anchor on each of up to 64 seeded held-out roots per stratum",
        correction_split=split["banks"][SUBSETS[1] + "/validation"],
        keep=reference(KEEP),
        anchors=selected,
    )
    save_once(path, report)
    return report


def evaluate_anchors(candidate, tag):
    """Report physical request errors and action shifts on fixed held-out anchors."""
    torch.set_num_threads(1)
    spec = freeze_anchors()
    policies = dict(
        official=CaRLPolicy.load(OFFICIAL, device="cuda"),
        student=CaRLStudentPolicy.load(candidate, device="cuda"),
    )
    for policy in policies.values():
        policy.network.eval()
    rows = []
    for r in spec["anchors"]:
        with np.load(verify(r["tensors"])) as z:
            if r["domain"] == "native_development":
                features = {k: z[k] for k in z.files}
                features["interaction"] = np.zeros(CONTEXT_SIZE, np.float32)
                target = None
            else:
                features = {k[2:]: z[k][r["anchor"]] for k in z.files if k.startswith("X/")}
                target = z["Y"][r["anchor"]]
        if "labels" in r:
            with np.load(verify(r["labels"])) as labels:
                features["interaction"] = labels["interaction"][r["anchor"]]
        item = dict(
            features=features,
            target=np.zeros(2, np.float32) if target is None else target,
            length=r["length"],
            steps=r["steps"],
        )
        batch = collate([item], "cuda")
        with torch.no_grad():
            actions = {k: actor(p.network, batch["features"])[0] for k, p in policies.items()}
            requests = {
                k: actuator(a, batch["features"]["measurements"], batch["length"])[0, : r["steps"]]
                for k, a in actions.items()
            }
            desired = (
                requests["official"]
                if target is None
                else actuator(
                    batch["target"], batch["features"]["measurements"], batch["length"]
                )[0, : r["steps"]]
            )
            error = {k: (v - desired).abs().mean(0).cpu().tolist() for k, v in requests.items()}
        commands = {k: a.cpu().numpy() for k, a in actions.items()}
        accelerations = {
            k: requested_accelerations(a, features["measurements"][None])[0]
            for k, a in commands.items()
        }
        old_steer, new_steer = (abs(commands[k][0, 1]) for k in ("official", "student"))
        rows.append(
            dict(
                domain=r["domain"],
                stratum=r.get("stratum", r["domain"]),
                root=r["root"],
                instance_id=r["instance_id"],
                frame=r["frame"],
                action={k: a[0].tolist() for k, a in commands.items()},
                mae_acceleration_mps2_yaw_rps=error,
                acceleration_delta_mps2=float(accelerations["student"] - accelerations["official"]),
                steering_magnitude_ratio=(
                    float(new_steer / old_steer) if old_steer >= 0.025 else None
                ),
            )
        )
    summary = {}
    for domain in sorted({r["stratum"] for r in rows}):
        subset = [r for r in rows if r["stratum"] == domain]
        roots = sorted({r["root"] for r in subset})
        release = [r["acceleration_delta_mps2"] for r in subset]
        ratios = [
            r["steering_magnitude_ratio"]
            for r in subset
            if r["steering_magnitude_ratio"] is not None
        ]
        summary[domain] = dict(
            roots=len(roots),
            anchors=len(subset),
            root_equal_mae={
                policy: np.mean(
                    [
                        np.mean(
                            [
                                r["mae_acceleration_mps2_yaw_rps"][policy]
                                for r in subset
                                if r["root"] == root
                            ],
                            axis=0,
                        )
                        for root in roots
                    ],
                    axis=0,
                ).tolist()
                for policy in policies
            },
            acceleration_median_delta_mps2=float(np.median(release)),
            acceleration_release_fraction=float(np.mean(np.asarray(release) > 0)),
            steering_magnitude_median_ratio=float(np.median(ratios)) if ratios else None,
        )
    report = dict(
        anchors=reference(OUTPUT / "development/fixed_anchors.json"),
        candidate=reference(candidate),
        summaries=summary,
        rows=rows,
        selection_tuning=False,
    )
    save_once(OUTPUT / "development" / (tag + "_anchors.json"), report)
    return report


def decision_acceleration(action, measurements):
    with torch.no_grad():
        value = actuator(
            torch.as_tensor(action, dtype=torch.float64)[None],
            torch.as_tensor(measurements, dtype=torch.float64)[None],
            torch.tensor([5.176], dtype=torch.float64),
        )
    return float(value[0, -1, 0])


def diagnose_regressions(candidate, tag, directory_name):
    """Determine whether development regressions meet the prespecified braking trigger."""
    torch.set_num_threads(1)
    if Path(candidate).suffix == ".json":
        student = CaRLFrontBrakePolicy.load(candidate, device="cuda")
    else:
        student = CaRLStudentPolicy.load(candidate, device="cuda")
    official = CaRLPolicy.load(OFFICIAL, device="cuda")
    factory = FrozenWorldFactory(settings()["world_config"], device="cpu")
    examples = []
    for kind in KINDS:
        directory = WORK / "evaluation/development" / directory_name / kind
        for p in sorted((directory / tag).glob("*.json")):
            after = read(p)
            before = read(INPUTS / "development" / kind / "official" / p.name)
            if before["record"]["collision"] or not after["record"]["collision"]:
                continue
            instance = GeneratedInstance.load(after["input"]["path"])
            with np.load(before["trace"]["path"]) as z:
                baseline_states = z["states"]
            context = PolicyRandomContext("carl", SEED, "development", instance.instance_hash)
            student.reset(context)
            official.reset(context)
            env = PolicyEnvironment(
                "carl", [instance], factory, purpose="development", random_events=False
            )
            obs, _ = env.reset()
            terminated, truncated = env.initial_failure, False
            timeline = []
            while not (terminated or truncated):
                frame = int(env.world.reference_index)
                decision = student.decision
                official.decision = decision
                action = student.predict(obs)[0]
                original = official.predict(obs)[0]
                raw = action
                if hasattr(student, "candidate"):
                    student.candidate.decision = decision
                    raw = student.candidate.predict(obs)[0]
                event = instance.event
                current, _ = corridor_context(
                    event.valid, event.vehicle_dimensions, env._states()
                )
                previous = (
                    corridor_context(
                        event.valid, event.vehicle_dimensions, baseline_states[frame]
                    )[0]
                    if frame < len(baseline_states)
                    else None
                )
                a = target_acceleration(raw, obs["measurements"])
                b = target_acceleration(original, obs["measurements"])
                qualifies = protects(current, a, b)
                timeline.append(
                    dict(
                        frame=frame,
                        front=current,
                        baseline_front=previous,
                        candidate_acceleration=a,
                        official_on_reached_acceleration=b,
                        deployed_acceleration=target_acceleration(action, obs["measurements"]),
                        candidate_decision_end_acceleration=decision_acceleration(
                            raw, obs["measurements"]
                        ),
                        official_decision_end_acceleration=decision_acceleration(
                            original, obs["measurements"]
                        ),
                        qualifies=bool(qualifies),
                    )
                )
                obs, _, terminated, truncated, _ = env.step(action)
            np.testing.assert_array_equal(
                np.array(env.physics_states), np.load(after["trace"]["path"])["states"]
            )
            examples.append(
                dict(
                    kind=kind,
                    instance_id=instance.instance_hash,
                    timeline=timeline,
                    bitwise_replay_equal=True,
                    new_reached_following_braking_regression=any(
                        t["qualifies"] for t in timeline
                    ),
                )
            )
    report = dict(
        candidate=reference(candidate),
        tag=tag,
        examples=examples,
        new_reached_following_braking_regressions=sum(
            r["new_reached_following_braking_regression"] for r in examples
        ),
    )
    save_once(OUTPUT / "development" / (tag + "_regressions.json"), report)
    return report


def known_danger(subset, model, variant):
    identities = dangerous_identities(subset)
    directory = WORK / "evaluation/development" / variant / "known_danger" / subset
    before = evaluate(identities, OFFICIAL, directory / "official", purpose="development")
    after = evaluate(identities, verify(model), directory / "student", purpose="development")
    per_root = defaultdict(
        lambda: dict(instances=0, clean_repairs=0, remaining_collisions=0, offroad=0)
    )
    for a, b in zip(before, after, strict=True):
        if not a["record"]["collision"]:
            raise ValueError("A known-danger qualification no longer reproduces the official collision")
        row = per_root[b["input"]["root"]]
        row["instances"] += 1
        row["clean_repairs"] += int(b["record"]["full_traffic_safe"])
        row["remaining_collisions"] += int(b["record"]["collision"])
        row["offroad"] += int(b["record"]["offroad"])
    clean = sum(r["clean_repairs"] for r in per_root.values())
    roots = sum(r["clean_repairs"] > 0 for r in per_root.values())
    return dict(
        instances=len(after),
        clean_repairs=clean,
        roots=len(per_root),
        clean_repaired_roots=roots,
        instance_repair_fraction=clean / len(after),
        root_repair_fraction=roots / len(per_root),
        per_root=dict(per_root),
        inference="Descriptive related variants and independent held-out roots",
    )


def compare_representation(
    interaction,
    balanced_retention=False,
    road_edge=False,
    relative_steering=False,
):
    variant = variant_name(interaction, balanced_retention, road_edge, relative_steering)
    expanded = SUBSETS[1]
    path = OUTPUT / "development" / variant / "comparison.json"
    if path.exists():
        body = read(path)
        for model in body["models"].values():
            verify(model)
        return body
    reports = {
        expanded: train(
            expanded,
            stage="final",
            interaction=interaction,
            balanced_retention=balanced_retention,
            road_edge=road_edge,
            relative_steering=relative_steering,
        )
    }
    models = {arm: report["deployment"] for arm, report in reports.items()}
    results = {}
    for kind in KINDS:
        identities = development(kind)
        before = [
            read(INPUTS / "development" / kind / "official" / (r["instance_id"] + ".json"))
            for r in identities
        ]
        for row in before:
            if row["model"] != reference(OFFICIAL):
                raise ValueError("Development baseline is not the frozen official policy")
            verify(row["trace"])
        after = {
            arm: evaluate(
                identities,
                verify(model),
                WORK / "evaluation/development" / variant / kind / arm,
                purpose="development",
            )
            for arm, model in models.items()
        }
        results[kind] = dict(expanded_vs_official=compare(before, after[expanded]))
    known = known_danger(expanded, models[expanded], variant)
    tag = variant + "_" + expanded
    regressions = diagnose_regressions(verify(models[expanded]), tag, variant)
    fixed = {
        arm: evaluate_anchors(verify(report["candidate"]), variant + "_" + arm)["summaries"]
        for arm, report in reports.items()
    }
    drift = fixed[expanded]
    following = drift["following_braking"]["acceleration_median_delta_mps2"]
    steering = drift["lateral_avoidance"]["steering_magnitude_median_ratio"]
    open_road = drift["open_road_overbraking"]["acceleration_median_delta_mps2"]
    tail, natural = (results[k]["expanded_vs_official"] for k in KINDS)
    front = natural["collision_by_interaction"]["front_tracking"]
    checks = dict(
        tail_collision_reduced=tail["collision"]["after"] < tail["collision"]["before"],
        tail_offroad_reduced=tail["offroad"]["after"] < tail["offroad"]["before"],
        routine_front_collision_not_increased=front["after"] <= front["before"],
        routine_union_not_increased=(
            natural["collision_or_offroad"]["after"] <= natural["collision_or_offroad"]["before"]
        ),
        following_braking_retained=following <= 0.15,
        lateral_avoidance_retained=0.8 <= steering <= 1.2,
        open_road_braking_released=open_road > 0.0,
    )
    body = dict(
        models=models,
        results=results,
        known_danger=known,
        fixed_anchors=fixed,
        regressions=regressions,
        interaction_projection=interaction,
        anchor_gate=dict(
            max_following_acceleration_mps2=0.15,
            steering_ratio=[0.8, 1.2],
            min_open_road_acceleration_mps2=0.0,
        ),
        checks=checks,
        passed=all(checks.values()),
    )
    if balanced_retention:
        body["balanced_retention"] = True
    if road_edge:
        body["road_edge_retention"] = True
    if relative_steering:
        body["relative_steering_retention"] = True
    save_once(path, body)
    return body


def run():
    torch.set_num_threads(1)
    split = read(OUTPUT / "materials/annotated_split.json")
    if not split["requirements_passed"]:
        raise ValueError(
            "Three-bank qualification, isolation and sampling requirements have not been met"
        )
    from ads.carl.repair_audit import material_isolation, world

    if not (OUTPUT / "materials/keep_isolation.json").exists():
        material_isolation("keep")
    if not (OUTPUT / "diagnostics/world_compatibility.json").exists():
        world()
    freeze_anchors()
    train(SUBSETS[1], stage="initial")
    from ads.carl.repair_suffixes import run as suffixes

    suffixes()
    if not (OUTPUT / "materials/suffix_isolation.json").exists():
        material_isolation("suffix")
    comparisons = [compare_representation(interaction) for interaction in (False, True)]

    def development_rank(row):
        tail, routine = (row["results"][kind]["expanded_vs_official"] for kind in KINDS)
        return (
            not row["passed"],
            tail["collision"]["after"],
            routine["collision_by_interaction"]["front_tracking"]["after"],
            tail["offroad"]["after"],
            row["interaction_projection"],
        )

    selected = min(comparisons, key=development_rank)
    gate = dict(
        **selected,
        selection_subset=SUBSETS[1],
        new_final_policy_queries=0,
        representation_comparisons=[
            reference(OUTPUT / "development" / variant_name(flag) / "comparison.json")
            for flag in (False, True)
        ],
        representation_order=[
            "development gate",
            "tail collision",
            "routine front tracking collision",
            "tail offroad",
            "native features on tie",
        ],
    )
    gate_path = OUTPUT / "development/gate.json"
    save_once(gate_path, gate)
    balanced, road_edge, relative_steering = False, False, False
    for use_road_edge, use_relative_steering, rationale in (
        (
            False,
            False,
            "Separate following and lateral retention; isolate the reached suffix to braking and increase verified open-road release supervision.",
        ),
        (
            True,
            False,
            "Prioritize successful inward steering near the outer road edges and strengthen verified open-road release supervision.",
        ),
        (
            True,
            True,
            "Strengthen magnitude-relative retention on successful official steering under the road-edge recipe.",
        ),
    ):
        if gate["passed"]:
            break
        balanced, road_edge, relative_steering = True, use_road_edge, use_relative_steering
        trial = compare_representation(
            True,
            balanced_retention=True,
            road_edge=road_edge,
            relative_steering=relative_steering,
        )
        variant = variant_name(True, True, road_edge, relative_steering)
        trial_path = OUTPUT / "development" / variant / "comparison.json"
        gate = dict(
            **trial,
            selection_subset=SUBSETS[1],
            new_final_policy_queries=0,
            preceding_development=reference(gate_path),
            comparison=reference(trial_path),
            rationale=rationale,
        )
        gate_path = OUTPUT / "development" / variant / "gate.json"
        save_once(gate_path, gate)
    if not gate["passed"]:
        print("Development gate not passed. Final panels remain unopened.", gate["checks"], flush=True)
        return gate
    from ads.carl.repair_independent import source_files

    save_once(
        OUTPUT / "development/recipe_freeze.json",
        dict(
            development=reference(gate_path),
            sources=source_files(),
            chosen_on=SUBSETS[1],
            no_cross_subset_tuning=True,
            interaction_projection=gate["interaction_projection"],
            balanced_retention=balanced,
            road_edge_retention=road_edge,
            relative_steering_retention=relative_steering,
        ),
    )
    interaction = gate["interaction_projection"]
    for subset in (SUBSETS[0], SUBSETS[2]):
        report = train(
            subset,
            stage="final",
            interaction=interaction,
            balanced_retention=balanced,
            road_edge=road_edge,
            relative_steering=relative_steering,
        )
        own = known_danger(
            subset,
            report["deployment"],
            variant_name(interaction, balanced, road_edge, relative_steering),
        )
        save_once(OUTPUT / "development" / (subset + "_known_danger.json"), own)
    return gate


if __name__ == "__main__":
    run()
