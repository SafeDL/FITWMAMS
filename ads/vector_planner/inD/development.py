"""Evaluate the five inD development release conditions on frozen paired inputs."""

import argparse
from itertools import islice

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import ENDPOINTS, atomic_json, locked
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.independent_power import exact_paired_power
from ads.common.new_ads_admission import assess, score, world_assets
from ads.common.observations import from_local
from ads.failure_search.paired_statistics import binary_summary
from ads.vector_planner.inD import (
    admission,
    conditional,
    data,
    materials,
    model,
    panels,
    repair,
    search,
)
from ads.vector_planner.inD.world import rollout
from hierarchical_world_model.exid_ind.curved_world import DT, CurvedWorld, tangent
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import installed_artifact_references

OUTPUT = panels.REPAIR / "development"
EVALUATION = data.RUN / "evaluation"
INDEPENDENT_SIZE = 5000
VAL_LIMIT = .05
VAL_COLLISION_LIMIT = 7
MARGIN = .50


def checkpoint(seed, step, arm):
    if arm == repair.ARMS[0]:
        path = search.frozen_base()
        return path, sha256(path)
    if step not in repair.STEPS or arm not in repair.ARMS[1:]:
        raise ValueError("Expected a registered VectorPlanner repair checkpoint")
    folder = panels.REPAIR / str(seed) / arm
    receipt = data.read(folder / "weights.json")
    protocol = folder.parent / "protocol.json"
    path = folder / f"weights_{step}.pth"
    if (receipt["arm"] != arm or receipt["loss_sha256"] != sha256(folder / "training.csv")
            or receipt["protocol_sha256"] != sha256(protocol)
            or receipt["architecture"] != conditional.ARCHITECTURE
            or receipt["trainable_parameters"] != data.read(protocol)["trainable_parameters"]):
        raise ValueError("Optimizer output does not match its frozen training protocol")
    return path, receipt["checkpoints"][path.name]


def candidate(seed, step, arm):
    path, digest = checkpoint(seed, step, arm)
    if sha256(path) != digest:
        raise ValueError("Optimizer checkpoint differs from its frozen receipt")
    return path


def evaluation_folder(seed, step, arm):
    return OUTPUT / arm if arm == repair.ARMS[0] else OUTPUT / str(seed) / str(step) / arm


def runtime_sha256():
    return {"development": sha256(__file__), "conditional": sha256(conditional.__file__)}


def installed_runtime(pins):
    return installed_artifact_references(pins, dataset="inD", source_files={
        "development": __file__, "conditional": conditional.__file__,
    })


def generated(policy, items, assets, *, mode):
    while group := list(islice(items, 16)):
        worlds = rollout(group, assets, policy, mode=mode)
        for (meta, *_), world in zip(group, worlds, strict=True):
            yield dict(assess_final_world(meta, world, "inD"), fallback=0)


def val(policy, obs, assets):
    cohort = data.read(data.VAL)
    rows = sorted(cohort["selected"], key=lambda row: (row["recording_id"], row["slot_index"]))
    if len(rows) != 96 or any(obs.split["recordings"][str(row["recording_id"])]["split"] != "val" for row in rows):
        raise ValueError("Expected the fixed 96 recording-held-out Val windows")
    outcomes, poses = [], []
    times = np.arange(1, 16) / 10.
    for first in range(0, len(rows), admission.BATCH):
        block = rows[first:first + admission.BATCH]
        worlds, choices = admission.replay(policy, obs, assets, block)
        for row, world, decisions in zip(block, worlds, choices, strict=True):
            result, _ = assess(row, world, decisions, revised=True)
            outcomes.append(result)
        samples, truths = [], []
        for row in block:
            _, scene, ref, past = admission.entry(obs, row)
            samples.append(model.observe(CurvedWorld(scene, ref, assets), past))
            first, last = scene.activity[0]
            if first != 0 or last < int(np.ceil(times[-1] / DT)):
                raise ValueError("Incomplete observed ego horizon for Val ADE")
            xy = ref[0, :last + 1, :2]
            grid = np.arange(len(xy)) * DT
            truths.append(np.column_stack([np.interp(times, grid, xy[:, axis]) for axis in (0, 1)]))
        with torch.inference_mode():
            forecast = policy.native_sample(samples, None).cpu().numpy()[:, :len(times)]
        if not np.isfinite(forecast).all():
            raise ValueError("Nonfinite forecast on fixed Val inputs")
        for sample, truth, plan, result in zip(samples, truths, forecast, outcomes[-len(block):], strict=True):
            heading, offset = sample["heading"], sample["offset"]
            direction = tangent(heading)
            rear = sample["position"] - offset * direction
            center = from_local(plan[:, :2] + offset * plan[:, 2:4], np.r_[rear, direction])
            result["ade_1_5s_m"] = float(np.linalg.norm(center - truth, axis=-1).mean())
        poses.extend(forecast[:, :, :2])
    return outcomes, np.stack(poses), score(cohort, outcomes, revised=True)


def run_arm(seed, step, arm, device):
    release = OUTPUT / "release.json"
    if release.is_file():
        decision = data.read(release)
        if decision["seed"] == seed and decision["status"] == "development_gate_failed":
            read_evaluation(seed, step, arm)
            return
    weights = candidate(seed, step, arm)
    folder = evaluation_folder(seed, step, arm)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "evaluation.json"
    if dest.is_file() and arm == repair.ARMS[0]:
        read_evaluation(seed, step, arm)
        return
    inputs = dict(dataset="inD", arm=arm, device=device, world_sha256=sha256(panels.WORLD_FREEZE),
                  weights_sha256=sha256(weights), val_sha256=sha256(data.VAL),
                  panel_sha256=sha256(OUTPUT / "panel.json"), runtime_sha256=runtime_sha256(),
                  shared_inference_shield=False)
    if dest.is_file():
        receipt = data.read(dest)
        if dict(receipt["inputs"], runtime_sha256=installed_runtime(receipt["inputs"]["runtime_sha256"])) != inputs or any(sha256(folder / name) != digest for name, digest in receipt["tables"].items()):
            raise ValueError("Frozen development outputs differ from their evaluation receipt")
        return
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policy = conditional.load_policy(device, weights)
    tables = {}
    for kind in panels.KINDS:
        path = folder / f"{kind}.csv"
        frame = pd.DataFrame(generated(policy, panels.entries(obs, OUTPUT, kind), assets, mode="development"))
        if len(frame) != panels.DEV_SIZE or frame.instance_id.duplicated().any():
            raise ValueError("Development roster did not execute one-to-one")
        frame.to_csv(path, index=False)
        tables[path.name] = sha256(path)
        print(seed, step, arm, kind, {key: int(frame[key].sum()) for key in ENDPOINTS}, flush=True)
    outcomes, forecast, by_task = val(policy, obs, assets)
    frame = pd.DataFrame(outcomes)
    path = folder / "val.csv"
    frame.to_csv(path, index=False)
    forecast_path = folder / "val_forecasts.npz"
    np.savez_compressed(forecast_path, instance=frame.instance_id.to_numpy(dtype=str), xy=forecast)
    tables.update({p.name: sha256(p) for p in (path, forecast_path)})
    atomic_json(dest, dict(inputs=inputs, tables=tables, val_checks=admission.checks(frame, by_task),
                           val_tasks=by_task, val_ade_1_5s_m=float(frame.ade_1_5s_m.mean())))


def read_evaluation(seed, step, arm):
    folder = evaluation_folder(seed, step, arm)
    receipt = data.read(folder / "evaluation.json")
    _, digest = checkpoint(seed, step, arm)
    inputs = receipt["inputs"]
    if (inputs["dataset"] != "inD" or inputs["arm"] != arm or inputs["shared_inference_shield"]
            or inputs["weights_sha256"] != digest or inputs["world_sha256"] != sha256(panels.WORLD_FREEZE)
            or inputs["val_sha256"] != sha256(data.VAL)
            or inputs["panel_sha256"] != sha256(OUTPUT / "panel.json")
            or installed_runtime(inputs["runtime_sha256"]) != runtime_sha256()
            or any(sha256(folder / name) != digest for name, digest in receipt["tables"].items())):
        raise ValueError("Development receipt changed after evaluation")
    frames = {kind: pd.read_csv(folder / f"{kind}.csv").set_index("instance_id", verify_integrity=True).sort_index()
              for kind in (*panels.KINDS, "val")}
    val_ade = frames["val"].ade_1_5s_m
    if len(val_ade) != 96 or not np.isfinite(val_ade).all() or not np.isclose(
            val_ade.mean(), receipt["val_ade_1_5s_m"], rtol=0., atol=1e-12):
        raise ValueError("Val ADE differs from the frozen 96-window evidence")
    with np.load(folder / "val_forecasts.npz", allow_pickle=False) as forecast:
        order = pd.Index(forecast["instance"]).get_indexer(frames["val"].index)
        if (order < 0).any():
            raise ValueError("Forecast identities differ from the held Val cohort")
        prediction = forecast["xy"][order]
    return receipt, frames, prediction


def align(before, after, source):
    if (not before.index.equals(after.index) or (source in panels.KINDS
            and not before[list(materials.isolation.KEYS)].equals(after[list(materials.isolation.KEYS)]))):
        raise ValueError("Policy arms did not use identical root and exogenous inputs")


def common_safe_progress(before, after):
    both_safe = ~(before.violation | after.violation) & before.world_valid_prefix & after.world_valid_prefix
    return dict(pairs=int(both_safe.sum()),
                difference_m=float((after.progress_m[both_safe] - before.progress_m[both_safe]).mean())
                if both_safe.any() else None)


def tail_changes(before, after):
    progress = common_safe_progress(before, after)
    changes = dict(common_safe_pairs=progress["pairs"], common_safe_progress_difference_m=progress["difference_m"])
    for name, moved, endpoints in (("added", after.collision & ~before.collision, after),
                                   ("eliminated", before.collision & ~after.collision, before)):
        changes[name] = dict(collision_sector=endpoints.collision_sector[moved].value_counts().to_dict(),
                             progress_difference_m=float((after.progress_m[moved] - before.progress_m[moved]).mean())
                             if moved.any() else None)
    return changes


def progress_passes(differences):
    return all(delta is not None and delta >= -MARGIN for delta in differences)


def tail_gates(statistics, powers, attribution):
    tail = [statistics[arm]["tail"] for arm in repair.ARMS[:2]]
    minimum = int(np.ceil(.031 * panels.DEV_SIZE))
    composite = [row["violation"] for row in tail]
    collision = [row["collision"] for row in tail]
    return dict(
        tail=all(x["repaired"] - x["added"] >= minimum and x["repaired"] >= 1.5 * x["added"] for x in composite)
             and all(x["repaired"] > x["added"] for x in collision)
             and progress_passes(attribution[arm]["common_safe_progress_difference_m"] for arm in repair.ARMS[:2]),
        power=all(powers[arm]["violation"]["power"] >= .80 for arm in repair.ARMS[:2]),
    )


def val_gate(val_checks, shift, statistics, progress):
    collision = statistics[repair.ARMS[0]]["val"]["collision"]
    return (all(val_checks.values()) and shift <= VAL_LIMIT
            and collision["after"] <= VAL_COLLISION_LIMIT and collision["difference_after_minus_before"] <= 0.
            and progress_passes(progress[arm]["difference_m"] for arm in repair.ARMS[:2]))


def compare(seed, step):
    evaluations = {arm: read_evaluation(seed, step, arm) for arm in repair.ARMS}
    receipt, after, forecast = evaluations[repair.ARMS[2]]
    statistics, powers, natural_progress, val_progress, attribution = {}, {}, {}, {}, {}
    for arm in repair.ARMS[:2]:
        _, before, _ = evaluations[arm]
        for source in after:
            align(before[source], after[source], source)
        statistics[arm] = {source: {key: binary_summary(before[source][key], after[source][key]) for key in ENDPOINTS}
                           for source in after}
        powers[arm] = {"violation": exact_paired_power(before["tail"].violation, after["tail"].violation,
                                                      INDEPENDENT_SIZE, shrinkage=.70, upper_only=True)}
        attribution[arm] = tail_changes(before["tail"], after["tail"])
        natural_progress[arm] = common_safe_progress(before["natural"], after["natural"])
        val_progress[arm] = common_safe_progress(before["val"], after["val"])
    shift = float(np.linalg.norm(forecast - evaluations[repair.ARMS[0]][2], axis=-1).mean())
    checks = dict(
        **tail_gates(statistics, powers, attribution),
        natural=all(statistics[arm]["natural"][key]["difference_after_minus_before"] <= 0.
                    for arm in repair.ARMS[:2] for key in ("violation", "collision"))
                and progress_passes(x["difference_m"] for x in natural_progress.values()),
        val=val_gate(receipt["val_checks"], shift, statistics, val_progress),
        isolation_and_fallback=all(not frames[source]["fallback" if source in panels.KINDS else "official_fallbacks"].any()
                                   for _, frames, _ in evaluations.values() for source in frames)
                               and data.read(search.ROOT / "verification.json")["excluded_identity_overlap"] == 0,
    )
    result = dict(passed=all(checks.values()), checks=checks, seed=seed, update=step,
                  paired=statistics, power=powers, natural_common_safe_progress=natural_progress, tail_attribution=attribution,
                  tail_common_safe_progress_m={arm: value["common_safe_progress_difference_m"]
                                               for arm, value in attribution.items()},
                  val_common_safe_progress=val_progress,
                  val_common_safe_progress_m={arm: value["difference_m"] for arm, value in val_progress.items()},
                  mild_acceleration_floor_mps2=repair.MILD_ACCELERATION,
                  val_plan_shift_1_5s_m=shift, val_checks=receipt["val_checks"],
                  val_ade_1_5s_m={arm: evidence[0]["val_ade_1_5s_m"] for arm, evidence in evaluations.items()},
                  evaluation_sha256={arm: sha256(evaluation_folder(seed, step, arm) / "evaluation.json")
                                     for arm in repair.ARMS})
    return result


def best_update(outcomes):
    def rank(result):
        margin = min(row[endpoint]["repaired"] - row[endpoint]["added"]
                     for row in (arm["tail"] for arm in result["paired"].values())
                     for endpoint in ("violation", "collision"))
        power = min(endpoint["power"] for arm in result["power"].values() for endpoint in arm.values())
        return margin, power, -result["update"]

    passing = max((result for result in outcomes if result["passed"]), key=rank, default=None)
    return passing["update"] if passing else None


def verify_release():
    path = OUTPUT / "release.json"
    receipt = data.read(path)
    if (receipt["seed"] != SEED or receipt["model"] != "vector_planner" or receipt["dataset"] != "inD"
            or receipt["shared_inference_shield"] or receipt["world_sha256"] != sha256(panels.WORLD_FREEZE)
            or receipt["independent_seals_at_decision"] or receipt["independent_executions_at_decision"]
            or set(receipt["decisions_sha256"]) != {str(step) for step in repair.STEPS}):
        raise ValueError("Invalid frozen inD VectorPlanner development release")
    outcomes = []
    for step in repair.STEPS:
        decision = OUTPUT / str(SEED) / str(step) / "decision.json"
        original = data.read(decision)
        if sha256(decision) != receipt["decisions_sha256"][str(step)] or original != compare(SEED, step):
            raise ValueError(f"Frozen inD development differs at update {step}")
        outcomes.append(original)
    selected = best_update(outcomes)
    status = "development_gate_failed" if selected is None else "weights_frozen"
    if receipt["selected_update"] != selected or receipt["status"] != status:
        raise ValueError("The release does not match the paired development decisions")
    if selected is None:
        if EVALUATION.exists() or "weights_sha256" in receipt:
            raise ValueError("The failed development gate cannot release a policy or enroll independent instances")
    elif receipt["weights_sha256"] != {arm: sha256(candidate(SEED, selected, arm)) for arm in repair.ARMS}:
        raise ValueError("Released inD weights differ from their frozen identities")
    return receipt


def decide():
    path = OUTPUT / "release.json"
    if path.is_file():
        return verify_release()
    if EVALUATION.exists():
        raise ValueError("A fresh development decision requires zero independent seals and executions")
    outcomes = [compare(SEED, step) for step in repair.STEPS]
    for result in outcomes:
        step = result["update"]
        atomic_json(OUTPUT / str(SEED) / str(step) / "decision.json", result)
        print(SEED, step, result["checks"], "Val shift", result["val_plan_shift_1_5s_m"], flush=True)
    selected = best_update(outcomes)
    payload = dict(seed=SEED, model="vector_planner", dataset="inD", selected_update=selected,
                   status="weights_frozen" if selected is not None else "development_gate_failed",
                   independent_seals_at_decision=0, independent_executions_at_decision=0,
                   shared_inference_shield=False, world_sha256=sha256(panels.WORLD_FREEZE),
                   decisions_sha256={str(step): sha256(OUTPUT / str(SEED) / str(step) / "decision.json")
                                     for step in repair.STEPS})
    if selected is not None:
        payload["weights_sha256"] = {arm: sha256(candidate(SEED, selected, arm)) for arm in repair.ARMS}
    atomic_json(path, payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=repair.ARMS)
    parser.add_argument("--step", type=int, choices=repair.STEPS, default=repair.STEPS[0])
    parser.add_argument("--seed", type=int, choices=repair.SEEDS, default=SEED)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.arm is None:
        with locked(OUTPUT / ".release.lock"):
            print(decide())
    else:
        with locked(evaluation_folder(args.seed, args.step, args.arm) / ".evaluation.lock"):
            run_arm(args.seed, args.step, args.arm, args.device)
