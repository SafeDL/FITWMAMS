"""Reproduce the budget-matched fit on certified reached-state sequences."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.common.instances import file_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.diffusion_planner.constraints import constrain_step, flatten_gradients
from ads.flow_planner.rounD.conditional_repair_policy import CONDITION_GAIN, ConditionalFlowPlanner, ConditionalRepair
from ads.flow_planner.rounD.experiment_paths import TRAINING
from ads.flow_planner.rounD.flow_lqr import lqr_rollout
from ads.flow_planner.rounD.flow_lqr_objective import masked_mean
from ads.flow_planner.policy import FlowPlannerCandidate
from ads.flow_planner.rounD.gate_a import world_setup
from process_dataset.rounD.config import SEED
from tools.artifact_paths import read_artifact_json

DEST = TRAINING / "joint_sequence_refit"
PROTOCOL = DEST / "training_protocol.json"
BATCHES = DEST / "training_batches.npz"
KEEP_RECEIPT = TRAINING / "conditional_repair/weights.json"
RECEIPT = DEST / "weights.json"
SHARED_LAYERS = ("model_decoder.post_fusion.", "model_decoder.final_layer.", "model_decoder.dit.blocks.3.")
EXPERT_LAYERS = ("conditional_repair.brake.", "conditional_repair.pace.")
RATE = 9.e-6
EXPERT_RATE = 3.e-4
ROUTER_RATE = 1.e-3
HISTORY_DECAY = .95
NATIVE_ADE_WEIGHT = .25
RETENTION_DEADBAND = .01
ROUTING_GRADIENT_LIMIT = .5
COMMAND_SCALE = (2., .25)
MIN_DIRECTION = .25
MARGIN_FRACTION = .75
MARGIN_WEIGHT = .90
PACE_WEIGHT = .30
LIMIT_STEPS = 15
MIXTURE_WEIGHT = .40


class ExecutionGradientRepair(ConditionalRepair):
    """Use the inference mixture in forward; isolate expert credit in backward."""

    owner = None

    def forward(self, context, labels=None):
        if self.owner is None:
            return super().forward(context, labels)
        if labels is not None:
            raise ValueError("An execution-aligned training row must use the learned mixture")
        logits = self.router(context)
        route = logits.softmax(dim=-1)
        brake, pace = self.brake(context), self.pace(context)
        brake = torch.where(self.owner[:, None] == 1, brake, brake.detach())
        pace = torch.where(self.owner[:, None] == 2, pace, pace.detach())
        return CONDITION_GAIN * (route[:, 1:2] * brake + route[:, 2:3] * pace), logits


class NativeAlignedRepair(ExecutionGradientRepair):
    retaining_native = False

    def forward(self, context, labels=None):
        if not self.retaining_native:
            return super().forward(context, labels)
        if labels is not None or self.owner is not None:
            raise ValueError("Native retention uses the actual learned route")
        logits = self.router(context)
        probabilities = logits.softmax(dim=-1)
        correction = probabilities[:, 1:2] * self.brake(context) + probabilities[:, 2:3] * self.pace(context)
        return CONDITION_GAIN * correction, logits


class NativeAlignedPlanner(ConditionalFlowPlanner):
    def __init__(self, device):
        super().__init__(device)
        original = self.network.conditional_repair
        adapted = NativeAlignedRepair(self.network.model_decoder.hidden_dim).to(self.device)
        adapted.load_state_dict(original.state_dict(), strict=True)
        self.network.conditional_repair = adapted

    def for_execution_fit(self, rows, contexts, owner):
        expert = self.network.conditional_repair
        if expert.owner is not None or len(rows) != len(owner):
            raise ValueError("Invalid execution fit context")
        expert.owner = owner
        try:
            return self.native_sample(rows, contexts, track_grad=True)
        finally:
            expert.owner = None

    @contextmanager
    def through_native_route(self):
        self.network.conditional_repair.retaining_native = True
        try:
            yield
        finally:
            self.network.conditional_repair.retaining_native = False


def protected_execution_gradient(execution, retention):
    energy = retention.square().sum().clamp_min(1.e-12)
    uphill = (execution @ retention).clamp_max(0.)
    return execution - (uphill / energy) * retention


def bounded_execution_gradient(label, execution):
    label_norm = label.norm()
    scale = (ROUTING_GRADIENT_LIMIT * label_norm / execution.norm().clamp_min(1.e-12)).clamp_max(1.)
    return label + scale * execution, float(scale)


def streams(samples):
    return [(PolicyRandomContext("flow_planner", SEED, "training", row["instance_id"]), row["frame_id"] // 5) for row in samples]


def tensor(policy, samples, name, *, dtype=torch.float32):
    return torch.as_tensor(np.stack([row[name] for row in samples]), device=policy.device, dtype=dtype)


def preserve_loss(policy, teacher, samples):
    contexts = streams(samples)
    with torch.no_grad():
        anchor = teacher.native_sample(samples, contexts)
    trajectory = policy.native_sample(samples, contexts, track_grad=True)
    target = tensor(policy, samples, "target")
    valid = tensor(policy, samples, "valid", dtype=torch.bool)
    movement = F.smooth_l1_loss(trajectory[..., :2], anchor[..., :2], reduction="none", beta=.5).mean(-1)
    observed = F.smooth_l1_loss(trajectory[..., :2], target[..., :2], reduction="none", beta=.5).mean(-1)
    return masked_mean(movement + .20 * observed, valid)


def gradient(loss, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    result = flatten_gradients(parameters)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Nonfinite repair gradient")
    return result


def set_gradient(parameters, vector):
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.grad = vector[offset:end].reshape_as(parameter).clone()
        offset = end


def ordinary_retention(policy, teacher, samples):
    with torch.no_grad():
        base = teacher.native_sample(samples, streams(samples))
    plan = policy.native_sample(samples, streams(samples), track_grad=True)
    truth = tensor(policy, samples, "target")
    valid = tensor(policy, samples, "valid", dtype=torch.bool)
    heading = truth[..., 2]
    normal = torch.stack((-heading.sin(), heading.cos()), dim=-1)
    teacher_gap = ((plan[..., :2] - base[..., :2]) * normal).sum(-1)
    path_gap = ((plan[..., :2] - truth[..., :2]) * normal).sum(-1)
    zero = torch.zeros_like(teacher_gap)
    return masked_mean(F.smooth_l1_loss(teacher_gap, zero, reduction="none", beta=.5)
                       + .20 * F.smooth_l1_loss(path_gap, zero, reduction="none", beta=.5), valid)


def native_objective(learner, teacher, rows):
    contexts = streams(rows)
    with torch.no_grad():
        anchor = teacher.native_sample(rows, contexts)
    trajectory = learner.native_sample(rows, contexts, track_grad=True)[..., :2]
    target = tensor(learner, rows, "target")[..., :2]
    valid = tensor(learner, rows, "valid", dtype=torch.bool)
    moved = F.smooth_l1_loss(trajectory, anchor[..., :2], reduction="none", beta=.5).mean(-1)
    observed = F.smooth_l1_loss(trajectory, target, reduction="none", beta=.5).mean(-1)
    short = torch.linalg.vector_norm((trajectory - target)[:, :15], dim=-1)
    return masked_mean(moved + .20 * observed, valid) + NATIVE_ADE_WEIGHT * masked_mean(short, valid[:, :15])


def running_direction(current, previous):
    unit = current / current.norm().clamp_min(1.e-12)
    return unit if previous is None else HISTORY_DECAY * previous + (1. - HISTORY_DECAY) * unit


def keep_success(learner, teacher, rows, control):
    contexts = [(PolicyRandomContext('flow_planner', *row['policy_stream']),
                 row['frame_id'] // 5) for row in rows]
    with torch.no_grad():
        anchor = teacher.native_sample(rows, contexts)
    output = learner.native_sample(rows, contexts, track_grad=True)
    valid = tensor(learner, rows, "valid", dtype=torch.bool)
    moving = F.smooth_l1_loss(output[..., :2], anchor[..., :2], reduction="none", beta=.5).mean(-1)
    state = [tensor(learner, rows, key) for key in ("speed", "steering", "length", "offset")]
    actuators, _ = lqr_rollout(output, *state, control)
    command = tensor(learner, rows, "command")
    scale = command.new_tensor(COMMAND_SCALE)
    excess = (((actuators - command) / scale).abs() - RETENTION_DEADBAND).clamp_min(0.)
    executed = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="mean", beta=.35)
    return masked_mean(moving, valid) + .20 * executed


def clear_masks(conflict, pending, pace_supported):
    clear = ~(conflict | pending)
    return clear, clear & pace_supported


def causal_execution_loss(policy, items, control):
    prediction = policy.native_sample(items, streams(items), track_grad=True)
    flags = {"command_valid", "endpoint_valid", "valid", "conflict", "pending", "pace_supported"}
    names = ("speed", "steering", "length", "offset", "command", "command_valid", "endpoints", "endpoint_valid",
             "target", "valid", "conflict", "pending", "pace_supported")
    b = {key: tensor(policy, items, key, dtype=torch.bool if key in flags else torch.float32) for key in names}

    actual, progress = lqr_rollout(prediction, b["speed"], b["steering"], b["length"], b["offset"], control)
    command, target = b["command"], b["target"]
    valid_command, valid_endpoint = b["command_valid"], b["endpoint_valid"]
    clear, pace = clear_masks(b["conflict"], b["pending"], b["pace_supported"])
    before = b["speed"][:, None]
    desire = command[..., 0]
    accel = actual[..., 0]
    align_accel = valid_command & (clear[:, None] | desire.le(.05))
    needs_brake = valid_command & b["conflict"][:, None] & desire.lt(-.10)
    needs_pace = valid_command & pace[:, None] & (desire.gt(.10) | (desire.ge(-.10) & before.ge(4.)))
    align_speed = valid_endpoint & (clear[:, None] | b["endpoints"][..., 2].le(before + .05))

    accel_loss = masked_mean(F.smooth_l1_loss(accel / 2, desire / 2, reduction="none", beta=.35), align_accel)
    steering = F.smooth_l1_loss(actual[..., 1] / .25, command[..., 1] / .25, reduction="none")
    steering_loss = masked_mean(steering, valid_command)
    too_late = (accel - desire).clamp_min(0.) / 2
    too_slow = (desire - accel).clamp_min(0.) / 2
    brake_loss = masked_mean(F.smooth_l1_loss(too_late, torch.zeros_like(too_late), reduction="none", beta=.25), needs_brake)
    pace_loss = masked_mean(F.smooth_l1_loss(too_slow, torch.zeros_like(too_slow), reduction="none", beta=.25), needs_pace)

    def norm_loss(delta, mask, beta):
        return masked_mean(F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=beta), mask)

    angle = target[..., 2]
    normal, tangent = torch.stack((-angle.sin(), angle.cos()), dim=-1), torch.stack((angle.cos(), angle.sin()), dim=-1)
    goal = b["endpoints"]
    lateral = ((progress[..., :2] - goal[..., :2]) * normal[:, [4, 9, 14]]).sum(-1)
    lateral_loss = norm_loss(lateral, valid_endpoint, .30)
    speed_loss = norm_loss(progress[..., 2] - goal[..., 2], align_speed, .50)
    delta = prediction[..., :2] - target[..., :2]
    fit_lateral = norm_loss((delta * normal).sum(-1), b["valid"], .40)
    short = slice(0, LIMIT_STEPS)
    fit_progress = norm_loss((delta[:, short] * tangent[:, short]).sum(-1), b["valid"][:, short] & pace[:, None], .50)
    return (accel_loss + .45 * steering_loss + .40 * speed_loss + .55 * lateral_loss + .20 * fit_lateral
            + .16 * fit_progress + .90 * brake_loss + PACE_WEIGHT * pace_loss)


def direction_loss(prediction, failed, witness, valid):
    """Reward movement from the failed commands toward the same-state safe commands."""
    scale = prediction.new_tensor(COMMAND_SCALE)
    mask = valid[..., None] if valid.ndim == 2 else valid
    count = mask.any(dim=-1).sum(dim=1).clamp_min(1.)
    delta = ((witness - failed) / scale) * mask
    displacement = ((prediction - failed) / scale) * mask
    norm = (delta.square().sum((1, 2)) / count).clamp_min(1.e-8).sqrt()
    alignment = (displacement * delta).sum((1, 2)) / (count * norm)
    shortfall = (MARGIN_FRACTION * norm - alignment).clamp_min(0.)
    value = F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), reduction="none", beta=.35)
    return masked_mean(value, norm >= MIN_DIRECTION)


def reached_objective(learner, items, control):
    contexts = streams(items)
    for index, row in enumerate(items):
        if "policy_stream" in row:
            seed, mode, identity = row["policy_stream"]
            contexts[index] = (PolicyRandomContext("flow_planner", seed, mode, identity), row["frame_id"] // 5)
    plans = learner.native_sample(items, contexts, track_grad=True)
    proxy = SimpleNamespace(device=learner.device, native_sample=lambda *_args, **_kwargs: plans)
    loss = causal_execution_loss(proxy, items, control)
    support = [i for i, row in enumerate(items) if "failed_command" in row]
    if not support:
        return loss, loss.detach() * 0.
    selected = [items[i] for i in support]
    state = [tensor(learner, selected, key) for key in ("speed", "steering", "length", "offset")]
    actual, _ = lqr_rollout(plans[support], *state, control)
    fail, safe = [tensor(learner, selected, key) for key in ("failed_command", "command")]
    valid = tensor(learner, selected, "paired_valid", dtype=torch.bool)
    relative = direction_loss(actual, fail, safe, valid)
    return loss + MARGIN_WEIGHT * relative, relative


def select_witness(anchor, commands, endpoints):
    options = anchor.get("response_set")
    if not options:
        return anchor
    progress = max(row["verified_progress_m"] for row in options)

    def score(row):
        valid = row["command_valid"]
        goals = row["command"][valid]
        dif = np.abs(commands[valid] - goals) / (2., .25)
        if row["conflict"] or row["pending"]:
            dif[:, 0] *= goals[:, 0] <= .05
        timing = row["endpoint_valid"]
        xy = endpoints[timing, :2] - row["endpoints"][timing, :2]
        angles = row["target"][[4, 9, 14], 2][timing]
        lateral = np.abs(-xy[:, 0] * np.sin(angles) + xy[:, 1] * np.cos(angles))
        cost = float(dif.mean()) + .4 * float(lateral.mean() if len(lateral) else 0.)
        return cost + .025 * min(10., progress - row["verified_progress_m"])

    return min(options, key=score)


def route_target(row, label):
    result = [0., 0., 0.]
    progress = row.get("neutral_progress_m")
    if progress is None:
        result[label] = 1.
    else:
        directional = max(option["verified_progress_m"] for option in row["response_set"])
        best = max(progress, directional)
        result[0] = math.exp(-(best - progress) / 5.)
        result[label] = math.exp(-(best - directional) / 5.)
    return result


def route_loss(logits, supported):
    log_weights = supported.masked_fill(supported.eq(0), 1.).log().masked_fill(supported.eq(0), -torch.inf)
    return -(logits.log_softmax(dim=-1) + log_weights).logsumexp(dim=-1).mean()


def fit_joint_execution(learner, rows, actuator, owners):
    contexts = streams(rows)
    for index, row in enumerate(rows):
        if "policy_stream" in row:
            contexts[index] = (PolicyRandomContext("flow_planner", *row["policy_stream"]), row["frame_id"] // 5)
    prediction = learner.for_execution_fit(rows, contexts, owners)
    state = [tensor(learner, rows, name) for name in ("speed", "steering", "length", "offset")]
    with torch.no_grad():
        commands, endpoints = lqr_rollout(prediction.detach(), *state, actuator)
    selected = [select_witness(row, command, points) for row, command, points in
                zip(rows, commands.cpu().numpy(), endpoints.cpu().numpy(), strict=True)]
    proxy = SimpleNamespace(device=learner.device, native_sample=lambda *_args, **_kwargs: prediction)
    loss, _ = reached_objective(proxy, selected, actuator)
    return loss, selected


def update_route(learner, optimizer, keep, original, selected, owners, execution, native):
    router = learner.network.conditional_repair.router
    keep_scores, scores = (router(learner.context(samples)) for samples in (keep, original))
    neutral = torch.zeros(len(keep), device=learner.device, dtype=torch.long)
    losses, joint = [], []
    for row, action, owner, logits in zip(original, selected, owners, scores, strict=True):
        if "joint_probability" in action:
            target = logits.new_tensor(action["joint_probability"])
            joint.append(F.kl_div(logits.log_softmax(-1), target, reduction="sum"))
        elif row.get("on_policy"):
            # Both arms inherit the earlier execution-only handling of two-cycle data.
            continue
        elif "target_brake_fraction" in row:
            odds = logits[owner] - logits[[j for j in range(3) if j != owner]].logsumexp(0)
            losses.append(F.binary_cross_entropy_with_logits(odds, logits.new_tensor(row["target_brake_fraction"])))
        else:
            allowed = logits.new_tensor(route_target(row, owner))[None]
            losses.append(route_loss(logits[None], allowed))
    principal = .5 * (F.cross_entropy(keep_scores, neutral) + torch.stack(losses).mean())
    extra = torch.stack(joint).mean() if joint else principal.new_tensor(0.)
    loss = principal + MIXTURE_WEIGHT * extra
    params = tuple(router.parameters())
    supervised = gradient(loss, optimizer, params)
    scale = (supervised.norm() / native.norm().clamp_min(1.e-12)).clamp_max(1.)
    protected = protected_execution_gradient(execution, native)
    combined, execution_scale = bounded_execution_gradient(supervised, protected)
    set_gradient(params, combined + scale * native)
    optimizer.step()
    return {"router_loss": float(loss.detach()), "joint_kl": float(extra.detach()), "execution_router_scale": execution_scale}


def batches():
    """Read the sampled safe reached states and the six native cases per update."""
    from ads.flow_planner.rounD.training_batches import NATIVE_MANIFEST, native_samples

    protocol = read_artifact_json(PROTOCOL)
    if (file_hash(BATCHES) != protocol["batches_sha256"]
            or file_hash(NATIVE_MANIFEST) != protocol["native_manifest_sha256"]):
        raise ValueError("Joint-sequence training inputs changed")
    replay = {row["instance_id"]: row for row in native_samples("replay")}
    with np.load(BATCHES, allow_pickle=False) as archive:
        schedule = json.loads(archive["schedule"].tobytes())
        arrays = {}

        def decode(value):
            if isinstance(value, dict):
                if set(value) == {"array"}:
                    key = value["array"]
                    if key not in arrays:
                        arrays[key] = archive[key]
                    return arrays[key]
                return {key: decode(item) for key, item in value.items()}
            if isinstance(value, list):
                return [decode(item) for item in value]
            return value

        rows = [decode(row) for row in schedule["rows"]]
    steps = schedule["updates"]
    if [item["step"] for item in steps] != list(range(protocol["initial_updates"], protocol["updates"][0])):
        raise ValueError("Joint-sequence update order changed")
    for step in steps:
        result = dict(step, native=[replay[key] for key in step["native"]])
        sizes = {"free_flow": 6, "critical": 3, "retention": 3, "correction": 8, "offroad": 2}
        for name, count in sizes.items():
            if len(step[name]) != count or any(not 0 <= index < len(rows) for index in step[name]):
                raise ValueError(f"Unexpected {name} count at update {step['step']}")
            result[name] = [rows[index] for index in step[name]]
        if len(result["native"]) != 6 or len(result["owners"]) != 8 or set(result["owners"]) - {1, 2}:
            raise ValueError(f"Invalid native or expert assignment at update {step['step']}")
        yield result


def train(initial_weights, destination, device):
    protocol = read_artifact_json(PROTOCOL)
    published = read_artifact_json(RECEIPT)
    matched = read_artifact_json(KEEP_RECEIPT)
    if file_hash(initial_weights) != protocol["initial_weights_sha256"]:
        raise ValueError("Use the original matched continuation initialization")
    checkpoint = torch.load(initial_weights, map_location="cpu", weights_only=True)
    start, end = protocol["initial_updates"], published["updates"]
    if checkpoint["updates"] != start or published["trainable_parameters"] != matched["trainable_parameters"]:
        raise ValueError("Checkpoint step or matched training capacity changed")
    destination.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    behavior = ConditionalFlowPlanner(device)
    learner, teacher = NativeAlignedPlanner(device), FlowPlannerCandidate(device)
    behavior.network.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    learner.network.load_state_dict(behavior.network.state_dict(), strict=True)
    behavior.network.requires_grad_(False)
    teacher.network.requires_grad_(False)

    names = published["trainable_parameters"]
    by_name = dict(learner.network.named_parameters())
    for name, parameter in by_name.items():
        parameter.requires_grad_(name in names)
    shared = [by_name[name] for name in names if name.startswith(SHARED_LAYERS)]
    experts = [by_name[name] for name in names if name.startswith(EXPERT_LAYERS)]
    route = tuple(learner.network.conditional_repair.router.parameters())
    values = (*shared, *experts)
    shared_size = sum(value.numel() for value in shared)
    if {id(value) for value in (*values, *route)} != {id(by_name[name]) for name in names}:
        raise ValueError("Unexpected optimizer parameter groups")
    main = torch.optim.AdamW([{"params": shared, "lr": RATE}, {"params": experts, "lr": EXPERT_RATE}], weight_decay=0.)
    router = torch.optim.AdamW(route, lr=ROUTER_RATE, weight_decay=1.e-4)
    actuator = world_setup()[0].control
    neutral = torch.zeros(2, dtype=torch.long, device=device)
    native_memory, route_memory, history = None, None, []

    def gradients(loss):
        router.zero_grad(set_to_none=True)
        main_grad = gradient(loss, main, values)
        return main_grad, flatten_gradients(route)

    for batch in batches():
        step = batch["step"]
        scale = .1 + .9 * .5 * (1. + math.cos(math.pi * step / end))
        main.param_groups[0]["lr"], main.param_groups[1]["lr"] = RATE * scale, EXPERT_RATE * scale
        router.param_groups[0]["lr"] = ROUTER_RATE * scale
        free, critical, native = (batch[key] for key in ("free_flow", "critical", "native"))
        free_gradient, _ = gradients(ordinary_retention(learner, teacher, free))
        critical_gradient, _ = gradients(preserve_loss(learner, teacher, critical))
        with learner.through_native_route():
            native_loss = native_objective(learner, teacher, native)
            keep_loss = keep_success(learner, behavior, batch["retention"], actuator)
        native_gradient, native_route = gradients(native_loss)
        keep_gradient, keep_route = gradients(keep_loss)
        critical_gradient = .5 * (critical_gradient + keep_gradient)

        owners = batch["owners"]
        rows = batch["correction"]
        objective, selected = fit_joint_execution(learner, rows, actuator, torch.tensor(owners, device=device))
        execution_gradient, execution_route = gradients(objective)
        execution_gradient[:shared_size].zero_()
        # The shared off-road targets use the supervised neutral route.
        def neutral_sample(rows, contexts, **options):
            return learner.native_sample(rows, contexts, route_labels=neutral, **options)

        offroad, _ = reached_objective(SimpleNamespace(device=device, native_sample=neutral_sample),
                                       batch["offroad"], actuator)
        road_gradient, _ = gradients(offroad)
        native_memory = running_direction(native_gradient, native_memory)
        route_memory = running_direction(native_route, route_memory)
        before = torch.cat([value.detach().flatten() for value in values])
        set_gradient(values, .5 * free_gradient + .75 * critical_gradient + .75 * native_gradient
                     + .8 * execution_gradient + .2 * road_gradient)
        torch.nn.utils.clip_grad_norm_(values, 2.)
        main.step()
        constrain_step(values, before, (native_gradient, critical_gradient, native_memory))
        before = torch.cat([value.detach().flatten() for value in route])
        diagnostics = update_route(learner, router, free + critical + native, rows, selected, owners,
                                   execution_route, native_route)
        projection = constrain_step(route, before, (native_route, keep_route, route_memory))
        history.append({"update": step + 1, "native_loss": float(native_loss.detach()),
                        "retention_loss": float(keep_loss.detach()), "execution_loss": float(objective.detach()),
                        "joint_targets": json.dumps([row["joint_probability"] for row in selected if "joint_probability" in row]),
                        "route_native_displacement": projection["actual_normalized_dots"][0], **diagnostics})
        if (step + 1) % 25 == 0:
            print(f"Completed {step + 1}/{end} updates", flush=True)

    path = destination / "model.pth"
    torch.save({"ema_state_dict": learner.network.state_dict(), "arm": published["arm"],
                "updates": end, "protocol_sha256": file_hash(PROTOCOL)}, path)
    ledger = destination / "training.csv"
    pd.DataFrame(history).to_csv(ledger, index=False)
    write_json(destination / "receipt.json", {"arm": published["arm"], "updates": end, "sha256": file_hash(path),
                                               "training_sha256": file_hash(ledger),
                                               "protocol_sha256": file_hash(PROTOCOL)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial_weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args.initial_weights, args.destination, args.device)
