"""Compare trained and deployed parameters at the same qualified decisions."""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from ads.common.control import NuplanTrajectoryController
from ads.common.instances import GeneratedInstance
from ads.common.randomness import PolicyRandomContext
from ads.diffusion_planner.label_tracking import LabelTracker
from ads.diffusion_planner.repair_cohorts import OUTPUT, read, verify
from ads.search.paired_materials import tensor_samples


RESULTS = OUTPUT / "action_aligned"


def select_anchors(split, holdout):
    plan = []
    panels = {
        "train": read(verify(split["banks"]["conservative/training"])),
        "development": holdout["panels"]["conservative"],
    }
    for partition, refs in panels.items():
        selected = {}
        for ref in refs:
            row = read(verify(ref))
            if not row["qualified"]:
                raise ValueError("Diagnostics require a qualified full-window demonstration")
            frames = [item["frame"] for item in row["decision_evidence"]
                      if item["segment_speeds_mps"][0] is not None
                      and (item["frame"] == 0 or item["frame"] < row["critical_frame"])]
            if not frames or frames[0] != 0:
                raise ValueError("Missing verified initial anchor")
            key = row["root_id"], row["action"]
            if key not in selected or row["instance_id"] < selected[key]["instance_id"]:
                selected[key] = dict(partition=partition, root=key[0], action=key[1],
                                     instance_id=row["instance_id"], material=ref,
                                     frames=sorted({0, max(frames)}))
        plan.extend(selected[key] for key in sorted(selected))
    return plan


def tracker_action(event, state, plan):
    tracker = NuplanTrajectoryController(event)
    tracker.current_ego = state.copy()
    tracker.update_target(plan)
    control = tracker.control(state)
    speed = float(np.linalg.norm(state[2:4]))
    return dict(target_mps=tracker.speeds[:2].tolist(),
                requested_acceleration=1.5 * (tracker.target_speed_mps - speed),
                acceleration=float(control[0]), yaw=float(control[1]))


def observe(selection, models, seed):
    row = read(verify(selection["material"]))
    instance = GeneratedInstance.load(row["instance_path"])
    if (instance.instance_hash != selection["instance_id"]
            or instance.root_sample_id != selection["root"]):
        raise ValueError("Anchor instance identity changed")
    with np.load(verify(row["witness"]), allow_pickle=False) as trace:
        witness = trace["states"]
    label = LabelTracker(instance, witness)
    context = PolicyRandomContext("diffusion_planner", seed, "search", instance.instance_hash)
    if context.identity != row["stream"]:
        raise ValueError("Recorded noise context differs")
    for sample, evidence in zip(tensor_samples(verify(row["tensors"])), row["decision_evidence"], strict=True):
        frame = sample["frame_id"]
        if frame not in selection["frames"]:
            continue
        if frame != evidence["frame"] or frame % 5:
            raise ValueError("Anchor is not a recorded replan decision")
        state = witness[frame, 0]
        np.testing.assert_allclose(np.linalg.norm(state[2:4]), evidence["observed_speed_mps"], atol=1e-4)
        event = instance.event
        scene = SimpleNamespace(elapsed_s=frame * .04, states=witness[frame], valid=event.valid,
                                dimensions=event.vehicle_dimensions, geometry=event.geometry)
        observation = {"scene": scene, "features": sample["features"]}
        label_plan = label.predict(observation)[0]
        actions = {"label": tracker_action(instance.event, state, label_plan)}
        expected = evidence["segment_speeds_mps"][:2]
        for measured, saved in zip(actions["label"]["target_mps"], expected):
            if saved is not None:
                np.testing.assert_allclose(measured, saved, rtol=0, atol=2e-4)
        for name, policy in models.items():
            policy.reset(context)
            policy.decision = frame // 5
            plan = policy.predict(observation)[0]
            actions[name] = tracker_action(instance.event, state, plan)
        yield dict(partition=selection["partition"], root=selection["root"],
                   instance_id=instance.instance_hash, action=selection["action"], frame=frame,
                   observed_mps=evidence["observed_speed_mps"], context=evidence["road"], **actions)


def summarize(rows, name):
    report = {}
    for partition in ("train", "development"):
        groups = defaultdict(list)
        for row in rows:
            if row["partition"] == partition:
                groups[row["root"]].append(row)
        roots = {}
        for root, observations in sorted(groups.items()):
            expected = np.array([r["label"]["acceleration"] for r in observations])
            original = np.array([r["official"]["acceleration"] for r in observations])
            candidate = np.array([r[name]["acceleration"] for r in observations])
            old_error, new_error = abs(original - expected), abs(candidate - expected)
            desaturation = (original <= -8) & (expected > -8)
            roots[root] = dict(anchors=len(observations), eligible_desaturations=int(desaturation.sum()),
                               corrected_desaturations=int((desaturation & (candidate > -8)
                                                           & (new_error < old_error)).sum()),
                               original_mae=float(old_error.mean()), candidate_mae=float(new_error.mean()),
                               target_speed_change_mps=float(np.mean([
                                   r[name]["target_mps"][0] - r["official"]["target_mps"][0]
                                   for r in observations])))
        report[partition] = dict(roots=roots, improved_roots=sum(
            r["candidate_mae"] < r["original_mae"] for r in roots.values()), desaturated_roots=sum(
            r["corrected_desaturations"] > 0 for r in roots.values()))
    return report
