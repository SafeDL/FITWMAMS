"""Run the canonical inD VectorPlanner Base on the fixed 96-window Val cohort."""

import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from ads.common.cross_domain_admission import atomic_json as freeze
from ads.common.cross_domain_admission import locked
from ads.common.cross_domain_gate_a import native_history, pack_recorded_reference
from ads.common.lanelet_planner import DECISION_FRAMES
from ads.common.new_ads_adaptation_data import actor_slots
from ads.common.new_ads_admission import evidence as window_evidence
from ads.common.new_ads_admission import score, world_assets
from ads.flow_planner.rounD.gate_a_adapters import TRACKER_CONFIG, NativeTracker
from ads.vector_planner.inD import data, model, train
from ads.vector_planner.inD.world import observer, rollout
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld, tangent
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import (
    PROJECT_ROOT,
    relocated_source_digest,
    resolve_artifact_path,
)

BATCH = 8


def entry(obs, row):
    recording, slot = row["recording_id"], row["slot_index"]
    scene, states, coordinates = obs.scene(recording, slot)
    actors = actor_slots(obs.run, recording)[slot, :len(scene.route_keys)]
    history = native_history("inD", recording, row["frame"], actors)
    return row, scene, pack_recorded_reference(scene, states, coordinates), history


def replay(policy, obs, assets, rows):
    choices = [[] for _ in rows]
    def capture(i, frame, observed, plan, world):
        plan = plan[:10]
        heading = observed["heading"]
        yaw = heading + plan[:, 2]
        basis = np.stack((tangent(heading), tangent(heading + np.pi / 2)))
        anchor = observed["position"] - observed["offset"] * tangent(heading)
        center = anchor + plan[:, :2] @ basis + observed["offset"] * tangent(yaw)
        poses = np.column_stack((center, yaw))
        slots = np.flatnonzero(world.present[frame, 1:]) + 1
        rear = (world.trace[frame, slots, :2] - world.trace[frame, 0, :2]) @ tangent(heading) < 0
        choices[i].append(dict(frame=frame, decision=frame // DECISION_FRAMES, decision_delay_s=0.,
            plan_rear_relative_xyyaw_10hz=plan.tolist(), plan_center_world_xyyaw_10hz=poses.tolist(),
            plan_lateral_to_route_m_10hz=world.scene.paths[0].to_frenet(poses)[:, 1].tolist(),
            plan_footprint_on_drivable_10hz=world.scene.graph.on_road(poses, world.size[0]).tolist(),
            actor=None, official_fallback="", fallback_site="", rear_visible=bool(rear.any())))
    entries = [entry(obs, row) for row in rows]
    return rollout(entries, assets, policy, capture=capture), choices


def pair_offroad(baseline, candidate):
    if not baseline.index.equals(candidate.index) or not baseline[["task", "site_id"]].equals(candidate[["task", "site_id"]]):
        raise ValueError("External and candidate outcomes do not pair by window, site and maneuver")
    eliminated = int((baseline.offroad & ~candidate.offroad).sum())
    added = int((~baseline.offroad & candidate.offroad).sum())
    p = binomtest(eliminated, eliminated + added, alternative="greater").pvalue if eliminated + added else 1.
    return dict(
        before=int(baseline.offroad.sum()), after=int(candidate.offroad.sum()),
        eliminated=eliminated, added=added, one_sided_p=p,
    )


def checks(current, by_task):
    right_at_site_3 = current.site_id.eq(3) & current.task.eq("right")
    if not right_at_site_3.any():
        raise ValueError("The registered site 3 right-turn windows are missing")
    return dict(
        zero_fallback=int(current.official_fallbacks.sum()) == 0,
        all_unconstrained_progress=all(by_task[task]["unconstrained_metric"]["passed"] for task in train.TASKS),
        site_3_right_not_worse=int(current.loc[right_at_site_3, "offroad"].sum()) <= 1,
        val_violation_ceiling=int(current.violation.sum()) <= 24,
    )



def fixed_input(policy, obs, assets, rows):
    evidence = {}
    for task in train.TASKS:
        row = next(row for row in rows if row["task"] == task)
        _, scene, ref, past = entry(obs, row)
        sample = observer(policy)(CurvedWorld(scene, ref, assets), past)
        with torch.inference_mode():
            a = policy.native_sample([sample], None).cpu().numpy()
            b = policy.native_sample([sample], None).cpu().numpy()
        np.testing.assert_array_equal(a, b)
        if a.shape != (1, 80, 4) or not np.isfinite(a).all():
            raise ValueError("Invalid fixed-input trajectory")
        evidence[task] = dict(instance_id=row["instance_id"], output_shape=list(a.shape), max_abs_difference=0.)
    return evidence


def run(device):
    torch.set_num_threads(1)
    checkpoint = train.OUT / "candidate.pth"
    protocol_path = train.ADMISSION_DIR / "preregistration.json"
    protocol, receipt = data.read(protocol_path), data.read(train.OUT / "training.json")
    if (protocol["model"] != "vector_planner" or protocol["admission"] != train.ADMISSION or protocol["seed"] != SEED
            or protocol["shared_inference_shield"] or receipt["sha256"] != sha256(checkpoint)
            or receipt["protocol_sha256"] != sha256(protocol_path) or not receipt["strict_reload"]
            or receipt["examples_sha256"] != sha256(train.OUT / "input_receipt.json")
            or receipt["loss_sha256"] != sha256(train.OUT / "training_loss.csv")
            or receipt["updates"] != train.UPDATES or not .50 <= receipt["perturbed_fraction"] <= .67
            or any(sha256(resolve_artifact_path(key, base=PROJECT_ROOT)) != relocated_source_digest(key, value, dataset="inD") for key, value in protocol["sources"].items())):
        raise ValueError("Candidate is not the fully trained and strictly reloaded registered VectorPlanner")
    obs = data.Observations("inD", data.WORLD)
    expected = {
        "val_cohort_sha256": data.VAL,
        "old_val_sha256": train.FLOW_VAL,
        "world_sha256": data.WORLD / "world_assets/frozen.json",
    }
    if any(sha256(path) != protocol[field] for field, path in expected.items()):
        raise ValueError("An archived comparator, Val roster or frozen world source changed")
    cohort = data.read(data.VAL)
    rows = sorted(cohort["selected"], key=lambda r: (r["recording_id"], r["slot_index"]))
    if (Counter(r["task"] for r in rows) != dict.fromkeys(train.TASKS, 32)
            or len({r["instance_id"] for r in rows}) != 96
            or any(obs.split["recordings"][str(r["recording_id"])]["split"] != "val" for r in rows)):
        raise ValueError("Expected the original 96 independent-by-recording Val windows")
    assets = world_assets(obs)
    policy = model.VectorPolicy(device, checkpoint)
    dest = train.ADMISSION_DIR / "revalidation"
    deployment = dest / "deployment.json"
    freeze(deployment, dict(
        dataset="inD", model="vector_planner", seed=SEED, weights_sha256=sha256(checkpoint),
        world_sha256=protocol["world_sha256"], physical_hz=25, plan_hz=5, device=device,
        shared_inference_shield=False, registration_sha256=sha256(protocol_path),
        lqr_config_sha256=sha256(TRACKER_CONFIG),
        lqr_runtime_sha256=sha256(NativeTracker.__init__.__code__.co_filename),
        fixed_input_parity=fixed_input(policy, obs, assets, rows),
    ))
    digest = sha256(deployment)
    result = {key: [] for key in ("outcomes", "decisions", "frames")}
    for start in range(0, 96, BATCH):
        group = rows[start:start + BATCH]
        paths = [dest / "windows" / (row["instance_id"].replace(":", "_") + ".json") for row in group]
        pending = [(row, path) for row, path in zip(group, paths, strict=True) if not path.is_file()]
        if pending:
            worlds, actions = replay(policy, obs, assets, [row for row, _ in pending])
            for (row, path), world, decisions in zip(pending, worlds, actions, strict=True):
                freeze(path, window_evidence(row, world, decisions, digest))
        for row, path in zip(group, paths, strict=True):
            block = data.read(path)
            if block["deployment_sha256"] != digest or block["outcome"]["instance_id"] != row["instance_id"]:
                raise ValueError(f"Unpaired Val evaluation at {path}")
            result["outcomes"].append(block["outcome"])
            for field in ("decisions", "frames"):
                result[field].extend(dict(instance_id=row["instance_id"], **x) for x in block[field])
        print("vector_planner Val", min(start + BATCH, 96), "/96", flush=True)
    hashes = {}
    for key, records in result.items():
        path = dest / f"val_{key}.csv"
        pd.DataFrame(records).to_csv(path, index=False)
        hashes[path.name] = sha256(path)
    current = pd.DataFrame(result["outcomes"]).set_index("instance_id", verify_integrity=True).sort_index()
    flow = pd.read_csv(train.FLOW_VAL).set_index("instance_id", verify_integrity=True).sort_index()
    pairs = pair_offroad(flow, current)
    site_rows = current.site_id.eq(3) & current.task.eq("right")
    if pairs["before"] != 7 or int(flow.loc[site_rows, "offroad"].sum()) != 1:
        raise ValueError("The archived Flow-Planner ceilings differ from the registered baseline")
    by_task = score(cohort, result["outcomes"], revised=True)
    criteria = checks(current, by_task)
    passed = all(criteria.values())
    counts = {key: int(current[key].sum()) for key in ("violation", "offroad", "collision", "official_fallbacks")}
    site3 = dict(windows=int(site_rows.sum()), offroad=int(current.loc[site_rows, "offroad"].sum()))
    freeze(dest / "admission.json", dict(
        model="vector_planner", val_windows=len(current), world_sha256=protocol["world_sha256"],
        counts=counts, by_task=by_task, site_3_right=site3, checks=criteria, passed=passed,
        offroad_pairs=pairs, tables_sha256=hashes, deployment_sha256=digest,
    ))
    freeze(train.ADMISSION_DIR / "base_decision.json", dict(
        status="base_frozen" if passed else "admission_failed", model="vector_planner",
        selected_update=train.UPDATES,
        frozen_base_path=str(checkpoint.relative_to(PROJECT_ROOT)) if passed else None,
        frozen_base_sha256=sha256(checkpoint) if passed else None,
        candidate_sha256=sha256(checkpoint), val_windows=len(current),
        admission_sha256=sha256(dest / "admission.json"), protocol_sha256=sha256(protocol_path),
    ))
    print("vector_planner", counts, "site 3 right", site3, criteria, flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with locked(data.RUN / ".admission.lock"):
        run(args.device)
