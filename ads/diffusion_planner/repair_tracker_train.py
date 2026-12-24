"""Fit one projected student to the speed and steering executed by the tracker."""

from pathlib import Path

import torch

from ads.common.instances import GeneratedInstance, array_hash, file_hash, json_hash
from ads.common.nuplan.features import rear_offset
from ads.common.setup import load_policy
from ads.diffusion_planner.capability_materials import KeepSamples
from ads.diffusion_planner.prepare_data import load_training_samples
from ads.diffusion_planner.reached_states import ReachedSamples
from ads.diffusion_planner.repair import train
from ads.diffusion_planner.repair_action_diagnostics import RESULTS, observe, summarize
from ads.diffusion_planner.repair_cohorts import (
    ARMS,
    read,
    reference,
    save_checkpoint,
    save_once,
    verify,
)
from ads.diffusion_planner.repair_student_replay import REPLAY_WORK
from ads.failure_search.paired_materials import tensor_samples

DEVICE = "cuda"
UPDATES = 250
WORK = REPLAY_WORK / "tracker_supervision"
REPORT = RESULTS / "tracker_supervision"


class Corrections:
    def __init__(self, refs):
        self.samples, self.metadata = [], []
        seen = set()
        for ref in refs:
            row = read(verify(ref))
            if not row["qualified"] or file_hash(row["tensors"]["path"]) != row["tensors"]["sha256"]:
                raise ValueError("Corrective material identity or qualification changed")
            for i, s in enumerate(tensor_samples(row["tensors"]["path"])):
                anchor = array_hash({**{"X/" + k: v for k, v in s["features"].items()}, "Y": s["target"],
                                     "mask": s["future_valid"]}, {})
                if anchor != row["anchor_exact"][i] or s["frame_id"] != row["frame_ids"][i]:
                    raise ValueError("Corrective anchor identity changed")
                if anchor in seen:
                    continue
                seen.add(anchor)
                frame = s["frame_id"]
                critical = row["critical_frame"]
                stage = ("start" if frame == 0 else "approach" if frame <= critical else "after")
                meta = dict(scene_id=row["root_id"], instance_id=row["instance_id"], frame_id=frame,
                            label_source="expert", domain="correction", purpose="repair",
                            anchor_exact=anchor, critical_window=max(0, critical - 25) <= frame <= critical,
                            action=row["action"], stage=stage, rear_offset_m=row["rear_offset_m"])
                self.samples.append({**s, **meta})
                self.metadata.append(meta)

    def __getitem__(self, i):
        return self.samples[i]

    def __len__(self):
        return len(self.samples)


def materialize(plan, arm):
    split = read(verify(plan["split"]))
    keep_spec = read(verify(split["keep_source"]))
    keep_indices = read(verify(split["keep_indices"]))
    protected_keep = set(keep_spec["protected_roots"]) | set(split["connected_roots"]["roots_to_component"])
    keep = KeepSamples({**keep_spec, "keep": [keep_spec["keep"][i] for i in keep_indices],
                        "protected_roots": sorted(protected_keep)})
    stats = read(verify(plan["normalization"]))
    if len(keep) != stats["observations"]:
        raise ValueError("Successful keep samples no longer match the normalization pool")
    holdout = read(verify(plan["holdout"]))["panels"]
    protected = {read(verify(ref))["root_id"] for refs in holdout.values() for ref in refs}
    corrections = Corrections(read(verify(split["banks"][arm + "/training"])))
    native = load_training_samples(verify(plan["native"]))
    material = dict(native=native, keep=keep, new_failure=corrections)
    if "reached_training" in plan:
        entries = read(verify(plan["reached_training"]))["entries"]
        if set(r["scene_id"] for r in keep.metadata) & protected:
            raise ValueError("Held-out roots were included in success retention")
        training_roots = {r["scene_id"] for r in keep.metadata}
        offsets = {}
        for entry in entries:
            instance = GeneratedInstance.load(entry["instance_path"])
            if instance.root_sample_id not in training_roots:
                raise ValueError("Reached suffix is outside the frozen training-only keep pool")
            offsets[instance.root_sample_id] = rear_offset(instance.event.vehicle_dimensions)
        reached = ReachedSamples(entries, protected_roots=protected)
        for row in reached.metadata:
            row["rear_offset_m"] = offsets[row["scene_id"]]
        material["reached_keep"] = reached
    return material, protected, stats


def split_actions(official, candidate, plan):
    anchors = read(verify(plan["fixed_anchors"]))
    rows = [row for item in anchors["selection"] for row in observe(
        item, {"official": official, "candidate": candidate}, plan["seed"])]
    summary = summarize(rows, "candidate")
    holdout = summary["development"]
    by_root = {}
    for row in rows:
        if row["partition"] == "development":
            root = by_root.setdefault(row["root"], {"official": [], "candidate": []})
            for name, errors in root.items():
                errors.append(abs(row[name]["yaw"] - row["label"]["yaw"]))
    yaw = {name: sum(sum(root[name]) / len(root[name]) for root in by_root.values()) / len(by_root)
           for name in ("official", "candidate")}
    passed = (2 * holdout["improved_roots"] > len(holdout["roots"])
              and holdout["desaturated_roots"] >= 2
              and yaw["candidate"] <= yaw["official"] + .02)
    return dict(summary=summary, yaw_mae_root_equal_rad_s=yaw, gate_passed=passed, rows=rows)


def fit(contract, arm, *, work=WORK, report=REPORT):
    if arm not in ARMS:
        raise ValueError("Unregistered correction source")
    directory = work / "training" / arm
    path = report / (arm + "_training.json")
    protocol = reference(report / "protocol.json")
    if path.exists():
        result = read(path)
        if verify(result["protocol"]) != Path(protocol["path"]):
            raise ValueError("Trained model belongs to a different repair protocol")
        verify(result["candidate"])
        return result
    material, protected, scaling = materialize(contract, arm)
    front_inventory = contract.get("front_braking_keep")
    braking_keys = set()
    if front_inventory is not None:
        inventory = read(verify(front_inventory))
        braking_keys = {(r["root"], r["instance_id"], str(frame))
                        for r in inventory["cases"] for frame in r["frames"]}
        for sample in material["keep"].metadata:
            key = sample["scene_id"], sample["instance_id"], str(sample["frame_id"])
            sample["critical_window"] = key in braking_keys
        if sum(r["critical_window"] for r in material["keep"].metadata) != inventory["anchors"]:
            raise ValueError("Protective braking selection differs from the frozen keep pool")
    partial = directory / "partial.pth"
    save_once(directory / "contract.json", dict(arm=arm, protocol=protocol))
    official = verify(contract["official"])
    model = load_policy("diffusion_planner", partial if partial.is_file() else official, device=DEVICE)
    completed = (model.repair_state or {}).get("gradient_updates", 0)
    if completed == 0:
        model.enable_measured_speed(scaling["mean"], scaling["std"])

    def checkpoint(policy, _updates):
        save_checkpoint(policy, partial)

    def progress(step, total, losses):
        print(f"{arm} {step}/{total} tracker loss={losses['correction_loss']:.4f} "
              f"retention={losses['retention_loss']:.4f}", flush=True)

    schedule = contract["schedule"]
    if completed < UPDATES:
        train(model, material, updates=UPDATES - completed, phase_updates=UPDATES, phase_offset=completed,
              seed=contract["seed"], protected_roots=protected,
              learning_rate=schedule["learning_rate"], ema_decay=schedule["ema_decay"],
              correction_weight=contract["correction_weight"],
              align_tracker=True, braking_keep=front_inventory is not None,
              progress=progress, checkpoint=checkpoint)
    state = model.repair_state
    if state["schema"] != contract["rule"] or state["gradient_updates"] != UPDATES:
        raise ValueError("Expected the completed projected student")
    destination = directory / "deployment/candidate.pth"
    model.export_native(destination)
    reloaded = load_policy("diffusion_planner", destination, device=DEVICE)
    if model.config != reloaded.config or any(
            not torch.equal(reloaded.network.state_dict()[k].cpu(), value)
            for k, value in model.training_state.items()):
        raise ValueError("Candidate does not contain the deployed student parameters")
    result = dict(protocol=protocol, candidate=reference(destination), checkpoint=reference(partial),
                  updates=state["gradient_updates"], objective=state["schema"],
                  final_loss=state["losses"][-1], trainable=state["trainable_parameters"],
                  retention_samplers={k: json_hash(v) for k, v in state["samplers"].items()
                                      if k in ("native", "keep", "reached_keep")})
    if front_inventory is not None:
        sampler = state["samplers"]["keep"]
        braking_visits = sum(n for i, n in sampler["visits"].items()
                             if tuple(sampler["keys"][int(i)]) in braking_keys)
        braking_quota = 8 if "reached_keep" in material else 16
        if braking_visits != braking_quota * UPDATES:
            raise ValueError("Protective braking exposures differ from the declared quota")
        result["protective_braking_visits"] = braking_visits
    if "reached_keep" in material:
        count = state["exposure"]["reached_keep"]["exposures"]
        if count != 8 * UPDATES:
            raise ValueError("Reached-state exposure differs from the declared quota")
        result["reached_keep_visits"] = count
    save_once(path, result)
    return result
