"""Projected, symmetric pure-weight fine-tuning of the exiD CaRL highway Base."""

import argparse
import fcntl
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.carl.base_adaptation import aligned
from ads.carl.exiD.highway_action_forecast import scores as origin_scores
from ads.carl.exiD.highway_base import arm_weight
from ads.carl.exiD.highway_development import (
    ROOT,
    STAGES,
    read,
    val_scores,
    validate_cohort,
)
from ads.carl.exiD.highway_review import before_seal
from ads.carl.exiD.ramp_cohort import TASKS, WORLD
from ads.carl.exiD.training_inputs import load_batch
from ads.carl.lanelet import CaRLLanelet
from ads.carl.repair_objective import actor, configure
from ads.carl.repair_objective import loss as native_loss
from ads.carl.repair_protocol import native_manifest
from ads.carl.repair_samples import collate, native
from ads.common.constraints import constrain_step, flatten_gradients
from ads.common.native_policy_evaluation import ARMS
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import (
    recorded_protocol,
    relocated_source_digest,
    resolve_artifact_path,
)

UPDATES = 250
STABILITY_SEEDS = (SEED + 1, SEED + 2)
STABILITY_OUTPUT = ROOT / "repair/seed_stability"
FEATURE_KEYS = ("bev_semantics", "measurements", "value_measurements")
KEEP_BUCKETS = ("high_speed_cruise", "following_brake", "curved_ramp", "edge_recovery")


def cyclic(size, count, rng):
    if not size:
        raise ValueError("Training stratum has no samples")
    return np.concatenate([rng.permutation(size) for _ in range((count + size - 1) // size)])[:count]


def recorded_stream(input_folder):
    """Keep only sampled Train examples, with their original reconstruction digests."""
    folder = ROOT / "repair/recorded_keep"
    folder.mkdir(parents=True, exist_ok=True)
    index = ROOT / "base_adaptation/training_examples.csv"
    cohort = ROOT / "base_adaptation/train_cohort.json"
    train = read(cohort)["selected"]
    allowed = {r["instance_id"] for r in train if r["split"] == "train"}
    table = pd.read_csv(index)
    if len(allowed) != 5600 or set(table.instance_id) != allowed:
        raise ValueError("Recorded keep inputs differ from the admitted Train cohort")
    rng = np.random.default_rng(SEED)
    streams, rows = [], []
    for task in TASKS:
        # Alternate factual and near-boundary recovery on every maneuver.
        for recovery in (False, True):
            part = table.loc[table.task.eq(task) & table.edge_recovery.eq(recovery)].to_dict("records")
            draws = cyclic(len(part), UPDATES, rng)
            streams.append([part[i]["file"] for i in draws])
            for i in sorted(set(draws)):
                item = part[i]
                filename = item["file"]
                path = folder / filename
                if not path.exists():
                    if input_folder is None or sha256(input_folder / filename) != item["sha256"]:
                        raise ValueError(f"Rebuilt input required for {filename}")
                    shutil.copyfile(input_folder / filename, path)
                if sha256(path) != item["sha256"]:
                    raise ValueError(f"Recorded input changed at {path}")
                rows.append(item)
    result = folder / "roster.json"
    freeze(
        result,
        {
            "source_sha256": sha256(index),
            "train_sha256": sha256(cohort),
            "selected": rows,
            "draws": [list(d) for d in zip(*streams, strict=True)],
        },
    )
    return read(result)


def schedule(material, obs_draws, replay, *, seed=SEED, output=ROOT / "repair"):
    anchors = material["anchors"]
    lookup = {r["file"]: r for r in anchors}
    if len(lookup) != len(anchors):
        raise ValueError("Training examples must have unique source files")
    available = defaultdict(lambda: defaultdict(list))
    by_case = defaultdict(list)
    cases = {r["instance_id"]: r for r in material["cases"]}
    for r in anchors:
        if sha256(Path(r["file"])) != r["sha256"]:
            raise ValueError(f"Training input digest differs: {r['file']}")
        identity, bucket = r["instance_id"], r["bucket"]
        if bucket in ("yield", "clear"):
            if identity not in cases:
                raise ValueError("Unselected correction case")
            alt = r.get("alternative")
            if alt:
                other = lookup[alt]
                if (
                    other["instance_id"] != identity
                    or other["frame"] != r["frame"]
                    or other["bucket"] == bucket
                    or other.get("alternative") != r["file"]
                ):
                    raise ValueError("Alternative directions do not share one intervention onset")
                if bucket == "yield":
                    with np.load(resolve_artifact_path(r["file"])) as left, np.load(resolve_artifact_path(alt)) as right:
                        for field in FEATURE_KEYS:
                            np.testing.assert_array_equal(left[field][0], right[field][0])
                        for field in ("initial", "length", "hold"):
                            np.testing.assert_array_equal(left[field], right[field])
            by_case[identity].append(r)
        elif bucket in KEEP_BUCKETS:
            available[bucket][identity].append(r["file"])
        else:
            raise ValueError(f"Unexpected training group {bucket}")
    if set(by_case) != set(cases):
        raise ValueError("Missing executed correction labels")
    rng = np.random.default_rng(seed + 1)
    native_draws = cyclic(len(replay), UPDATES * 16, rng).reshape(UPDATES, 16)
    keys = sorted(cases)
    case_draws = cyclic(len(keys), UPDATES * 12, rng).reshape(UPDATES, 12)
    streams = []
    for bucket in KEEP_BUCKETS:
        group = available[bucket]
        identities = sorted(group)
        stream = []
        for idx in cyclic(len(identities), UPDATES * 2, rng):
            files = group[identities[idx]]
            stream.append(str(rng.choice(files)))
        streams.append(np.asarray(stream).reshape(UPDATES, 2))
    keep, correction = [], []
    for i in range(UPDATES):
        keep.append(
            {
                "native": native_draws[i].tolist(),
                "recorded": obs_draws[i],
                "generated": [str(f) for stream in streams for f in stream[i]],
            }
        )
        selected = []
        for slot, j in enumerate(case_draws[i]):
            options = by_case[keys[j]]
            onset = min(r["frame"] for r in options)
            if slot % 4 != 3:
                options = [r for r in options if r["frame"] == onset]
            row = options[int(rng.integers(len(options)))]
            selected.append(row["file"])
        correction.append(selected)
    freeze(output / "keep_stream.json", {"seed": seed, "draws": keep})
    freeze(output / "correction_stream.json", {"seed": seed, "draws": correction})
    return lookup, keep, correction


def execution_loss(network, files, device, assets, teacher=None):
    batch = load_batch(Path(), [resolve_artifact_path(f) for f in files], device)
    features = {k: batch[k].flatten(0, 1) for k in FEATURE_KEYS}
    actions, distribution = actor(network, features)
    actions = actions.reshape(-1, 2, 2)
    scaled = (actions - batch["target"]) * actions.new_tensor([1.0, 9.0])
    command = F.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=0.1, reduction="none").mean((1, 2))
    traj = aligned(
        actions, batch["initial"], batch["hold"], batch["length"], assets.control, assets.speed_limit
    )
    delta = (traj - batch["future"]) * actions.new_tensor([1.0, 8.0, 15.0, 3.0])
    pose = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.1, reduction="none").mean((1, 2))
    cost = command + pose
    if teacher is not None:
        with torch.no_grad():
            _, reference = actor(teacher, features)
        kl = torch.distributions.kl_divergence(reference, distribution).reshape(len(files), -1).mean(1)
        cost = cost + 0.01 * kl
    return cost


def verify_alignment(anchors, assets, manifest):
    """Replay the labels through the train-time dynamics and compare all five states."""
    errors = defaultdict(list)
    for i in range(0, len(anchors), 32):
        group = anchors[i : i + 32]
        batch = load_batch(Path(), [resolve_artifact_path(r["file"]) for r in group], "cpu")
        result = aligned(
            batch["target"],
            batch["initial"],
            batch["hold"],
            batch["length"],
            assets.control,
            assets.speed_limit,
        )
        actual = batch["future"]
        torch.testing.assert_close(result, actual, rtol=0.0, atol=3e-5)
        for r, delta in zip(group, (result - actual).abs().amax(1).numpy(), strict=True):
            errors[r["bucket"]].append(delta)
    freeze(
        ROOT / "repair/execution_alignment.json",
        {
            "materials_sha256": sha256(manifest),
            "training_dynamics_sha256": sha256(Path(aligned.__code__.co_filename)),
            "coordinates": ["local_x_m", "local_y_m", "yaw_rad", "speed_mps"],
            "groups": {
                key: {
                    "anchors": len(values),
                    "physics_steps": 5 * len(values),
                    "max_abs_error": np.max(values, axis=0).tolist(),
                }
                for key, values in sorted(errors.items())
            },
        },
    )


def correction_loss(network, files, by_file, device, assets, direction_weight, case_weights):
    losses = execution_loss(network, files, device, assets)
    paired = [i for i, file in enumerate(files) if by_file[file].get("alternative")]
    if paired:
        other = [by_file[files[i]]["alternative"] for i in paired]
        second = execution_loss(network, other, device, assets)
        first = losses[paired]
        target = torch.minimum(first, second)
        for pos, i in enumerate(paired):
            r = by_file[files[i]]
            preference = r.get("preference", 0)
            if preference not in (-1, 0, 1):
                raise ValueError("Undefined directional evidence")
            if preference:
                preferred = first[pos] if (preference < 0) == (r["bucket"] == "yield") else second[pos]
                target = target.index_add(
                    0, torch.tensor([pos], device=device), (direction_weight * preferred).view(1)
                )
        losses = losses.index_copy(0, torch.tensor(paired, device=device), target)
    return (losses * losses.new_tensor([case_weights[by_file[f]["instance_id"]] for f in files])).mean()


def revision_config(stage):
    if stage == STAGES[0]:
        return None
    path = ROOT / "repair/development/decision.json"
    prior = read(path)
    if prior["decision"] != "targeted_revision" or prior["focus"] not in (
        "collision",
        "offroad",
        "retention",
    ):
        raise ValueError("A single development-reviewed deficit must authorize the targeted fit")
    if any(sha256(path.parent / f) != v for f, v in prior["evidence_sha256"].items()):
        raise ValueError("Changed evidence for targeted repair")
    return {"decision_sha256": sha256(path), "focus": prior["focus"]}


def fit(stage, device, requested, *, replicate_seed=None):
    if replicate_seed is None:
        before_seal(ROOT)
    elif (replicate_seed not in STABILITY_SEEDS or stage != STAGES[0] or requested != ARMS[2]):
        raise ValueError("Seed stability uses the original pure-weight repair protocol")
    seed = SEED if replicate_seed is None else replicate_seed
    revision = revision_config(stage)
    base = arm_weight(ROOT, stage, "Base")
    selected = ROOT / "repair/materials.json"
    material = read(selected)
    if material["base_sha256"] != sha256(base):
        raise ValueError("Wrong material Base")
    obs = Observations("exiD", WORLD)
    assets = world_assets(obs)
    rows = validate_cohort(obs)
    monitor = [next(r for r in rows if r["task"] == t) for t in TASKS]
    production = ROOT / stage
    folder = production
    stream_folder = ROOT / "repair"
    ancestry = {}
    if replicate_seed is None:
        recorded = recorded_stream(None)
    else:
        folder = STABILITY_OUTPUT / str(seed)
        stream_folder = folder
        original = production / "paired_training.json"
        recipe = read(original)
        if (recipe["material_sha256"] != sha256(selected) or recipe["base_sha256"] != sha256(base)
                or recipe["native_manifest_sha256"] != sha256(native_manifest())
                or recipe["updates"] != UPDATES or recipe["seed"] != SEED
                or recipe["targeted_revision"] is not None or recipe["inference_shield"]
                or recipe["lr"] != [1e-5, 1e-6] or recipe["repair_weight"] != 0.25
                or recipe["direction_weight"] != 0.15 or recipe["teacher_kl"] != 0.01
                or len(material["cases"]) != 500 or material["directional_instances"] != 979):
            raise ValueError("Seed study must inherit the exact admitted repair and retention inputs")
        roster = ROOT / "repair/recorded_keep/roster.json"
        recorded = read(roster)
        for item in recorded["selected"]:
            if sha256(roster.parent / item["file"]) != item["sha256"]:
                raise ValueError(f"Changed recorded keep sample {item['file']}")
        # Preserve every admitted recorded-keep observation and its frequency across updates.
        order = np.random.default_rng(seed).permutation(len(recorded["draws"]))
        recorded["draws"] = [recorded["draws"][i] for i in order]
        ancestry = {"original_training_sha256": sha256(original), "recorded_roster_sha256": sha256(roster)}
    replay = native()
    folder.mkdir(parents=True, exist_ok=True)
    by_file, stream, corrections = schedule(material, recorded["draws"], replay, seed=seed, output=stream_folder)
    if replicate_seed is None:
        verify_alignment(material["anchors"], assets, selected)
    keep_stream = stream_folder / "keep_stream.json"
    correction_stream = stream_folder / "correction_stream.json"
    teacher = CaRLLanelet(device, checkpoint=base).policy.network
    teacher.eval().requires_grad_(False)
    names = configure(CaRLLanelet("cpu", checkpoint=base).policy.network)
    protocol = folder / "paired_training.json"
    focus = revision["focus"] if revision else None
    # Targeted exposure acts only on previously identified failures. All regular draws stay identical.
    case_weights = {
        r["instance_id"]: (1.5 if focus in ("collision", "offroad") and r[focus] else 1.0)
        for r in material["cases"]
    }
    tau = 0.08 if focus == "retention" else 0.15
    training_protocol = {
        "model": "carl",
        "seed": seed,
        "arms": list(ARMS) if replicate_seed is None else [requested],
        "updates": UPDATES,
        "base_sha256": sha256(base),
        "material_sha256": sha256(selected),
        "keep_stream": sha256(keep_stream),
        "correction_stream": sha256(correction_stream),
        "native_manifest_sha256": sha256(native_manifest()),
        "native_replay_windows": len(replay),
        "trainable": names,
        "lr": [1.0e-5, 1.0e-6],
        "repair_weight": 0.25,
        "direction_weight": tau,
        "targeted_revision": revision,
        "focused_class_multiplier": 1.5 if focus in ("collision", "offroad") else 1.0,
        "teacher_kl": 0.01,
        "retention_gradients": ["native nuPlan", "recorded and generated exiD"],
        "val_monitor_ids": [r["instance_id"] for r in monitor],
        "inference_shield": False,
        "objective": "Five executed 25 Hz steps; lower verified cost at shared onset plus visible directional preference.",
        **ancestry,
        "source_sha256": {
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(aligned.__code__.co_filename),
                Path(constrain_step.__code__.co_filename),
                Path(native_loss.__code__.co_filename),
            )
        },
    }
    freeze(protocol, recorded_protocol(protocol, training_protocol, dataset="exiD",
                                     source_files={"highway_training.py": __file__}))
    weights_dir = base.parent.parent / stage if replicate_seed is None else folder
    for arm in ARMS:
        if requested and requested != arm:
            continue
        output = folder / arm
        output.mkdir(exist_ok=True)
        receipt = output / "receipt.json"
        if receipt.exists():
            weight = arm_weight(ROOT, stage, arm) if replicate_seed is None else output / "weights.pth"
            cached = read(receipt)
            if (
                cached["protocol_sha256"] != sha256(protocol)
                or cached["weights_sha256"] != sha256(weight)
                or cached["keep_stream"] != sha256(keep_stream)
                or cached["updates"] != (0 if arm == ARMS[0] else UPDATES)
            ):
                raise ValueError("Training protocol changed")
            continue
        evidence = {
            "arm": arm,
            "protocol_sha256": sha256(protocol),
            "keep_stream": sha256(keep_stream),
        }
        if arm == ARMS[0]:
            freeze(receipt, dict(**evidence, weights=str(base), weights_sha256=sha256(base), updates=0))
            continue
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        model = CaRLLanelet(device, checkpoint=base)
        network = model.policy.network
        actual_names = configure(network)
        if actual_names != names:
            raise ValueError("Arm architecture changed")
        params = [p for p in network.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(params, lr=1.0e-5, weight_decay=1.0e-4)
        history, validation = [], []
        partial = output / "partial.pth"
        if partial.exists():
            state = torch.load(partial, map_location=device, weights_only=False)
            if state["evidence"] != evidence:
                raise ValueError("Interrupted optimizer belongs to another protocol")
            network.load_state_dict(state["weights"])
            optim.load_state_dict(state["optimizer"])
            history, validation = state["history"], state["validation"]
        for i in range(len(history), UPDATES):
            rate = 1.0e-5 + (1.0e-6 - 1.0e-5) * i / (UPDATES - 1)
            for group in optim.param_groups:
                group["lr"] = rate
            draws = stream[i]
            batch = collate([replay[j] for j in draws["native"]], device)
            a, metrics = native_loss(network, teacher, batch)
            optim.zero_grad(set_to_none=True)
            a.backward()
            native_grad = flatten_gradients(params)
            retained = [ROOT / "repair/recorded_keep" / f for f in draws["recorded"]]
            regular = execution_loss(network, retained, device, assets, teacher).mean()
            generated = execution_loss(network, draws["generated"], device, assets, teacher).mean()
            keep = (regular + generated) * 0.5
            optim.zero_grad(set_to_none=True)
            keep.backward()
            domain_grad = flatten_gradients(params)
            gradient = native_grad + domain_grad
            tail_value = None
            if arm == ARMS[2]:
                tail = correction_loss(network, corrections[i], by_file, device, assets, tau, case_weights)
                optim.zero_grad(set_to_none=True)
                tail.backward()
                gradient = gradient + 0.25 * flatten_gradients(params)
                tail_value = tail.item()
            offset = 0
            for param in params:
                param.grad = gradient[offset : offset + param.numel()].reshape_as(param)
                offset += param.numel()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            before = torch.cat([p.detach().reshape(-1) for p in params])
            optim.step()
            projection = constrain_step(params, before, [native_grad, domain_grad])
            history.append(
                {
                    "update": i + 1,
                    "lr": rate,
                    "native_loss": a.item(),
                    "teacher_kl": metrics["kl"],
                    "keep_loss": keep.item(),
                    "recorded_loss": regular.item(),
                    "generated_loss": generated.item(),
                    "repair_loss": tail_value,
                    "grad_norm": norm.item(),
                    "step_norm": projection["actual_step_norm"],
                    "native_projected_dot": projection["actual_normalized_dots"][0],
                    "exid_projected_dot": projection["actual_normalized_dots"][1],
                }
            )
            if (i + 1) % 50 == 0:
                observed = val_scores(model, obs, assets, monitor)
                origin = origin_scores(model, obs, assets, monitor)
                validation.extend(
                    dict(update=i + 1, **r, origin_action_ade_m=o["ade_1_5s_m"])
                    for r, o in zip(observed, origin, strict=True)
                )
            if (i + 1) % 25 == 0:
                tmp = partial.with_suffix(".part")
                torch.save(
                    {
                        "evidence": evidence,
                        "weights": network.state_dict(),
                        "optimizer": optim.state_dict(),
                        "history": history,
                        "validation": validation,
                    },
                    tmp,
                )
                tmp.replace(partial)
                print(arm, history[-1], flush=True)
        target = weights_dir / arm / "weights.pth"
        pending = target.with_suffix(".part")
        model.policy.export_native(pending)
        check = CaRLLanelet("cpu", checkpoint=pending).policy.network.state_dict()
        if any(not torch.equal(v.cpu(), check[k]) for k, v in network.state_dict().items()):
            raise ValueError("Reloaded weights differ from final optimizer step")
        changed = [k for k, v in teacher.state_dict().items() if not torch.equal(v.cpu(), check[k])]
        if not changed or set(changed) - set(names):
            raise ValueError("Unexpected changes to frozen layers")
        pending.replace(target)
        pd.DataFrame(history).to_csv(output / "training_loss.csv", index=False)
        pd.DataFrame(validation).to_csv(output / "val_monitor.csv", index=False)
        freeze(
            receipt,
            dict(
                **evidence,
                weights=str(target),
                weights_sha256=sha256(target),
                updates=len(history),
                changed_tensors=changed,
                loss_sha256=sha256(output / "training_loss.csv"),
                monitor_sha256=sha256(output / "val_monitor.csv"),
            ),
        )
        partial.unlink()


def score_arm(stage, arm, device):
    """Persist each full recorded validation evaluation when its deployment is available."""
    from ads.carl.exiD.highway_development import VAL_COHORT

    folder = ROOT / stage / "development"
    folder.mkdir(parents=True, exist_ok=True)
    obs = Observations("exiD", WORLD)
    selected = validate_cohort(obs)
    for name in (arm,) if arm else ARMS:
        path = folder / "retention" / (name + ".json")
        weight = arm_weight(ROOT, stage, name)
        contract = {"arm": name, "weights_sha256": sha256(weight), "cohort_sha256": sha256(VAL_COHORT)}
        forecast = folder / "origin_action" / (name + ".json")
        if not forecast.exists():
            rows = origin_scores(CaRLLanelet(device, checkpoint=weight), obs, world_assets(obs), selected)
            freeze(
                forecast,
                dict(
                    **contract,
                    windows=rows,
                    inference_calls_per_window=1,
                    source_sha256=sha256(Path(origin_scores.__code__.co_filename)),
                ),
            )
        projected = read(forecast)
        if any(projected[k] != v for k, v in contract.items()) or relocated_source_digest(
            origin_scores.__code__.co_filename, projected["source_sha256"], dataset="exiD") != sha256(
            Path(origin_scores.__code__.co_filename)
        ):
            raise ValueError("Origin-only action projection evidence changed")
        if path.exists():
            result = read(path)
            if any(result[k] != v for k, v in contract.items()):
                raise ValueError("Existing recorded retention scores name a different arm")
            continue
        adapter = CaRLLanelet(device, checkpoint=weight)
        rows = val_scores(adapter, obs, world_assets(obs), selected)
        freeze(
            path,
            dict(**contract, windows=rows, method="Integrated native actions conditioned on factual states"),
        )
    sources = [folder / "retention" / (name + ".json") for name in ARMS]
    if not all(p.is_file() for p in sources):
        return
    scores = []
    weights = {}
    for name, path in zip(ARMS, sources, strict=True):
        r = read(path)
        weights[name] = sha256(arm_weight(ROOT, stage, name))
        if weights[name] != r["weights_sha256"] or r["cohort_sha256"] != sha256(VAL_COHORT):
            raise ValueError("Retained score contract differs across arms")
        scores.extend(dict(arm=name, **row) for row in r["windows"])
    table = pd.DataFrame(scores)
    wide = table.pivot(index="instance_id", columns="arm", values="ade_1_5s_m")
    if (
        wide.shape != (128, 3)
        or set(wide.index) != {r["instance_id"] for r in selected}
        or not np.isfinite(wide.to_numpy()).all()
    ):
        raise ValueError("Incomplete 128-window recorded Val comparison")
    table.to_csv(folder / "val_retention.csv", index=False)
    freeze(
        folder / "val_retention.json",
        {
            "windows": 128,
            "weights": weights,
            "mean_ade_m": wide.mean().to_dict(),
            "paired_change_m": wide.sub(wide.Base, axis=0).mean().to_dict(),
            "cohort_sha256": sha256(VAL_COHORT),
            "table_sha256": sha256(folder / "val_retention.csv"),
            "method": "Integrated 10 Hz deterministic commands sampled on factual observations; 15 positions up to 1.5 s.",
        },
    )
    check = []
    paired = {}
    for name in ARMS:
        file = folder / "origin_action" / (name + ".json")
        rec = read(file)
        if rec["weights_sha256"] != weights[name] or rec["cohort_sha256"] != sha256(VAL_COHORT):
            raise ValueError("Origin-only scores differ from enrolled deployments")
        check.extend(dict(arm=name, **r) for r in rec["windows"])
        paired[name] = sha256(file)
    table = pd.DataFrame(check)
    predicted = table.pivot(index="instance_id", columns="arm", values="ade_1_5s_m")
    if not predicted.index.equals(wide.index) or not np.isfinite(predicted.to_numpy()).all():
        raise ValueError("Origin-only ADE comparison uses a different Val set")
    table.to_csv(folder / "origin_action_ade.csv", index=False)
    freeze(
        folder / "origin_action_ade.json",
        {
            "windows": len(predicted),
            "arms": paired,
            "mean_ade_m": predicted.mean().to_dict(),
            "paired_change_m": predicted.sub(predicted.Base, axis=0).mean().to_dict(),
            "source_sha256": sha256(folder / "origin_action_ade.csv"),
            "cohort_sha256": sha256(VAL_COHORT),
            "method": "First normalized CaRL action held for 1.5 s. Actual HighwayEnv ego steps at 25 Hz; 15 observed centers scored at 10 Hz.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "train", "retention"))
    cli.add_argument("--input-folder", type=Path)
    cli.add_argument("--stage", choices=STAGES, default=STAGES[0])
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--replicate-seed", type=int, choices=STABILITY_SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.replicate_seed is not None and (
        args.action != "train" or args.stage != STAGES[0] or args.arm != ARMS[2]
    ):
        cli.error("--replicate-seed requires train --arm 'Pure-Weight Tail-Repaired' on the repair stage")
    if args.action == "prepare":
        recorded_stream(args.input_folder)
    elif args.action == "retention":
        score_arm(args.stage, args.arm, args.device)
    else:
        lock_folder = ROOT / "repair" if args.replicate_seed is None else STABILITY_OUTPUT / str(args.replicate_seed)
        lock_folder.mkdir(parents=True, exist_ok=True)
        with (lock_folder / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit(args.stage, args.device, args.arm, replicate_seed=args.replicate_seed)
