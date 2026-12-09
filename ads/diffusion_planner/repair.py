"""Native DP repair with scene-balanced replay, a fixed teacher and local updates."""

import time

import numpy as np
import torch

from ads.common.instances import file_hash
from ads.diffusion_planner.constraints import constrain_step, flatten_gradients
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.repair_objective import tracker_label_counts, tracker_objective
from ads.diffusion_planner.sampling import BalancedSampler
from ads.common.nuplan.assets import official_path
from ads.common.nuplan.losses import diffusion_batch, diffusion_loss, mean_valid

TRAINABLE_PREFIXES = (
    "decoder.decoder.dit.blocks.2.",
    "decoder.decoder.dit.final_layer.",
)
UPDATE_RULE = "dp_native_teacher_own_reference_projected_adamw_ema_v1"
TRACKER_UPDATE_RULE = "dp_tracker_signals_projected_student_v1"
BRAKING_KEEP_UPDATE_RULE = "dp_tracker_signals_braking_keep_projected_student_v1"
REACHED_KEEP_UPDATE_RULE = "dp_tracker_signals_reached_keep_projected_student_v1"


def _assign_flat(parameters, vector):
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            count = parameter.numel()
            parameter.copy_(
                vector[offset : offset + count].reshape_as(parameter).to(parameter)
            )
            offset += count
    if offset != vector.numel():
        raise ValueError("Reference vector does not match parameter count")


def gradients_at(parameters, reference, objectives):
    """Return flattened gradients and loss values evaluated at `reference`."""
    parameters = list(parameters)
    saved_values = torch.cat([p.detach().reshape(-1) for p in parameters]).clone()
    saved_gradients = [
        None if p.grad is None else (p.grad, p.grad.detach().clone())
        for p in parameters
    ]
    devices = sorted(
        {p.device.index or 0 for p in parameters if p.device.type == "cuda"}
    )
    gradients, values = [], []
    try:
        with torch.random.fork_rng(devices=devices):
            _assign_flat(parameters, reference)
            for objective in objectives:
                for parameter in parameters:
                    parameter.grad = None
                values.append(float(objective()))
                gradients.append(flatten_gradients(parameters).clone())
    finally:
        _assign_flat(parameters, saved_values)
        for parameter, saved in zip(parameters, saved_gradients):
            if saved is None:
                parameter.grad = None
            else:
                buffer, value = saved
                buffer.copy_(value)
                parameter.grad = buffer
    return gradients, values


def normalized_schedule(updates, reference_updates, learning_rate, ema_decay):
    """Cover the full pool without scaling the learning-rate integral or EMA age."""

    def mass(count):
        return np.maximum(0.1, 1 - np.arange(count) / count).sum()

    return {
        "reference_updates": reference_updates,
        "physical_updates": updates,
        "learning_rate": float(learning_rate * mass(reference_updates) / mass(updates)),
        "ema_decay": float(ema_decay ** (reference_updates / updates)),
        "reference_learning_rate_sum": float(learning_rate * mass(reference_updates)),
        "reference_ema_retention": float(ema_decay**reference_updates),
    }


def configure_local_updates(policy):
    prefixes = TRAINABLE_PREFIXES
    if hasattr(policy.network.decoder, "speed_projection"):
        prefixes += ("decoder.speed_projection.",)
    names = []
    for name, parameter in policy.network.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if parameter.requires_grad:
            names.append(name)
    if not names or not all(
        any(name.startswith(prefix) for name in names) for prefix in prefixes
    ):
        raise ValueError("DP checkpoint does not expose the registered local modules")
    return names


def training_mode(policy, enabled):
    policy.network.eval()
    if enabled:
        policy.network.decoder.decoder.dit.blocks[2].train()
        policy.network.decoder.decoder.dit.final_layer.train()


def retention_loss(student, teacher, samples, *, denominators=None):
    """Same native noisy input/time; eval removes dropout without detaching student."""
    training_mode(student, False)
    inputs, trajectories, time, _, valid, _, _ = diffusion_batch(student, samples)
    with torch.no_grad():
        expected = teacher.denoise(inputs, trajectories, time)[:, :, 1:]
    prediction = student.denoise(inputs, trajectories, time)[:, :, 1:]
    error = (prediction - expected).square().sum(-1)
    if denominators is None:
        return mean_valid(error[:, 0], valid[:, 0]) + mean_valid(
            error[:, 1:], valid[:, 1:]
        )
    return (error[:, 0] * valid[:, 0]).sum() / max(denominators[0], 1) + (
        error[:, 1:] * valid[:, 1:]
    ).sum() / max(denominators[1], 1)


def valid_counts(samples):
    counts = np.zeros(2, dtype=np.int64)
    for sample in samples:
        valid = np.asarray(sample["future_valid"], bool)
        counts += (valid[0].sum(), valid[1:11].sum())
    return counts.tolist()


def evaluate_losses(policy, teacher, pools, *, seed=20260926, micro_batch_size=8):
    """Fixed-noise diagnostics without advancing training RNG or enabling dropout."""
    devices = [policy.device.index or 0] if policy.device.type == 'cuda' else []
    report = {}
    training_mode(policy, False)
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for name, samples in pools.items():
            denominators = valid_counts(samples)
            parts, value = {}, 0.0
            for start in range(0, len(samples), micro_batch_size):
                micro = samples[start:start + micro_batch_size]
                loss = (retention_loss(policy, teacher, micro, denominators=denominators)
                        if name in ('keep', 'native_teacher') else diffusion_loss(
                            policy, micro, denominators=denominators, components=parts))
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite fixed validation objective')
                value += float(loss)
            report[name] = {'loss': value, 'samples': len(samples),
                            'valid_ego_neighbor_positions': denominators, **parts}
    return report


def train(
    policy,
    banks,
    *,
    updates,
    seed,
    phase_updates=None,
    phase_offset=0,
    micro_batch_size=8,
    learning_rate=1e-5,
    ema_decay=0.999,
    retention_coefficient=1.0,
    checkpoint=None,
    progress=None,
    protected_roots=(),
    correction_weight=0.25,
    critical_visits=2,
    phase_index=1,
    align_tracker=False,
    braking_keep=False,
):
    """Fine-tune with 64 native / 32 successful-keep / 32 expert samples."""
    started = time.perf_counter()
    phase_updates = updates if phase_updates is None else phase_updates
    speed_repair = "repair_speed" in policy.config
    rule = "dp_measured_speed_near_term_v1" if speed_repair else UPDATE_RULE
    if align_tracker:
        if not speed_repair:
            raise ValueError("Tracker supervision requires the measured-speed inputs")
        rule = TRACKER_UPDATE_RULE
    if braking_keep:
        if not align_tracker:
            raise ValueError("Protective braking sampling requires tracker supervision")
        rule = BRAKING_KEEP_UPDATE_RULE
    reached_keep = banks.get("reached_keep")
    if reached_keep is not None:
        if not braking_keep or len(reached_keep) < 8:
            raise ValueError("Reached-state retention requires both braking replay and eight valid anchors")
        rule = REACHED_KEEP_UPDATE_RULE
    corrections = banks.get("new_failure", ()) if speed_repair else [
        sample
        for sample in banks.get("new_failure", [])
        if sample["label_source"] == "expert"
        and np.asarray(sample["future_valid"])[0].any()
    ]
    if not 0 <= correction_weight <= 0.25:
        raise ValueError("correction weight must lie in [0, .25]")
    if not corrections and correction_weight:
        return {
            "gradient_updates": 0,
            "skipped": "no_qualified_demonstrations",
            "elapsed_s": time.perf_counter() - started,
        }
    if not banks.get("native") or not banks.get("keep"):
        raise ValueError(
            "Prepare native and successful highway retention material before repair"
        )
    previous_state = policy.repair_state or {}
    if previous_state and previous_state.get('schema') != rule:
        raise ValueError('Repair update rule changed; initialize this recipe from the original ADS')
    done_before = previous_state.get("gradient_updates", 0)
    previous_phase = previous_state.get("phase_index", phase_index)
    new_phase = bool(previous_state and phase_index == previous_phase + 1)
    if (phase_index < 1 or phase_index > 2 or
            (previous_state and phase_index not in (previous_phase, previous_phase + 1))
            or (new_phase and phase_offset != 0)):
        raise ValueError("Repair permits at most two consecutive declared phases")
    phase_start = done_before if new_phase else previous_state.get("phase_start", 0)
    if new_phase and done_before != previous_state['phase_start'] + previous_state['phase_updates']:
        raise ValueError('finish the frozen first phase before starting the second')
    if phase_offset != done_before - phase_start:
        raise ValueError("phase offset must match the committed optimizer updates")
    if phase_offset + updates > phase_updates:
        raise ValueError("updates exceed the frozen phase schedule")
    if updates < 1 or not 0 < learning_rate <= 1e-5 or not 0 < ema_decay < 1:
        raise ValueError(
            "Repair needs positive updates, learning rate <= 1e-5 and EMA decay in (0, 1)"
        )
    if policy.training_state is not None:
        policy.network.load_state_dict(policy.training_state, strict=True)
    names = configure_local_updates(policy)
    teacher = DiffusionPlannerPolicy.load(
        official_path("diffusion_planner"), device=str(policy.device)
    )
    teacher.network.eval().requires_grad_(False)
    teacher_hash = file_hash(official_path("diffusion_planner"))
    if previous_state and (
        previous_state.get("schema") != rule
        or previous_state["teacher_sha256"] != teacher_hash
        or previous_state["trainable_parameters"] != names
        or previous_state.get("correction_weight", 0.25) != correction_weight
        or previous_state.get("retention_coefficient") != retention_coefficient
        or (not new_phase and previous_state.get("ema_decay") != ema_decay)
        or (not new_phase and previous_state.get("phase_updates") != phase_updates)
        or (not new_phase and previous_state.get("learning_rate") != learning_rate)
        or previous_state.get("seed") != seed
    ):
        raise ValueError("Repair update rule, teacher, parameters or schedule changed")
    parameters = [p for p in policy.network.parameters() if p.requires_grad]
    frozen = {
        k: v.detach().cpu().clone()
        for k, v in policy.network.state_dict().items()
        if k not in names
    }
    ema = {k: v.clone() for k, v in policy.ema_state.items()}
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    if policy.optimizer_state is not None:
        optimizer.load_state_dict(policy.optimizer_state)
    material = {
        "native": banks["native"],
        "keep": banks["keep"],
    }
    if correction_weight:
        material["correction"] = corrections
    if reached_keep is not None:
        material["reached_keep"] = reached_keep
    states = previous_state.get("samplers", {})
    samplers = {
        name: BalancedSampler(
            values,
            seed + (3 if name == "reached_keep" else index),
            state=states.get(name),
            protected_roots=protected_roots,
            key_windows=name == "correction" or (name == "keep" and braking_keep),
            critical_visits=critical_visits,
        )
        for index, (name, values) in enumerate(material.items())
        if not (speed_repair and name == "correction")
    }
    if speed_repair and correction_weight:
        from ads.diffusion_planner.repair_objective import ActionSampler
        samplers["correction"] = ActionSampler(corrections, seed + 2, state=states.get("correction"),
                                               protected_roots=protected_roots)
    trainable = [
        (name, p) for name, p in policy.network.named_parameters() if p.requires_grad
    ]
    ema_parameters = [torch.nn.Parameter(ema[name].to(policy.device).clone(), requires_grad=False)
                      for name, _ in trainable]
    torch.manual_seed(seed + done_before)
    losses = []

    def deploy_snapshot(done):
        for (name, _), parameter in zip(trainable, ema_parameters):
            ema[name] = parameter.detach().cpu().clone()
        policy.training_state = {
            k: v.detach().cpu().clone() for k, v in policy.network.state_dict().items()
        }
        policy.optimizer_state = optimizer.state_dict()
        deployed = policy.training_state if align_tracker else ema
        policy.ema_state = {k: v.clone() for k, v in deployed.items()}
        policy.repair_state = {
            "schema": rule,
            "teacher_sha256": teacher_hash,
            "trainable_parameters": names,
            "seed": seed,
            "gradient_updates": done,
            "phase_index": phase_index,
            "phase_start": phase_start,
            "phase_updates": phase_updates,
            "learning_rate": learning_rate,
            "critical_visits": critical_visits,
            "retention_coefficient": retention_coefficient,
            "ema_decay": ema_decay,
            "correction_weight": correction_weight,
            "training_elapsed_s": previous_state.get("training_elapsed_s", 0.0)
            + time.perf_counter()
            - started,
            "batch_quotas": {
                "native": 64,
                "keep": 32,
                "correction": 32 if correction_weight else 0,
                **({"reached_keep_within_keep": 8} if reached_keep is not None else {}),
            },
            "successful_reference": "official_initial_deployment",
            "samplers": {
                name: sampler.state_dict() for name, sampler in samplers.items()
            },
            "exposure": {name: sampler.report() for name, sampler in samplers.items()},
            "losses": previous_state.get("losses", []) + list(losses),
            "rng_cpu": torch.get_rng_state().tolist(),
            "rng_cuda": (
                torch.cuda.get_rng_state(policy.device).tolist()
                if policy.device.type == "cuda"
                else None
            ),
        }
        if not align_tracker:
            policy.network.load_state_dict(ema, strict=True)
        training_mode(policy, False)

    if "rng_cpu" in previous_state:
        torch.set_rng_state(torch.tensor(previous_state["rng_cpu"], dtype=torch.uint8))
        if policy.device.type == "cuda" and previous_state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(
                torch.tensor(previous_state["rng_cuda"], dtype=torch.uint8),
                policy.device,
            )

    def accumulate(samples, objective, coefficient):
        denominator = valid_counts(samples)
        value = 0.0
        for start in range(0, len(samples), micro_batch_size):
            micro = samples[start : start + micro_batch_size]
            loss = objective(micro, denominator)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite DP repair objective")
            (coefficient * loss).backward()
            value += float(loss.detach())
        return value

    for update in range(updates):
        done = done_before + update
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * max(
                0.1, 1 - (phase_offset + update) / phase_updates
            )
        native = samplers["native"].draw(64)
        if reached_keep is None:
            keep = samplers["keep"].draw(32)
            reached = []
        else:
            keep = samplers["keep"].draw(8, pool="critical") + samplers["keep"].draw(16, pool="other")
            reached = samplers["reached_keep"].draw(8)
        corrected = samplers["correction"].draw(32) if correction_weight else []
        optimizer.zero_grad(set_to_none=True)
        native_parts, correction_parts = {}, {}
        if speed_repair:
            from ads.common.randomness import named_stream
            native_seed = named_stream(seed, done, "native")
            keep_seed = named_stream(seed, done, "keep")
            torch.manual_seed(native_seed)
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = (torch.cuda.get_rng_state(policy.device).clone()
                    if policy.device.type == "cuda" else None)

        def native_objective(micro, denominator, parts=native_parts):
            training_mode(policy, True)
            supervised = diffusion_loss(
                policy, micro, denominators=denominator, components=parts
            )
            retained = retention_loss(policy, teacher, micro, denominators=denominator)
            parts['teacher'] = parts.get('teacher', 0.0) + float(retained.detach())
            return supervised + retention_coefficient * retained

        def keep_objective(micro, denominator):
            retained = retention_loss(policy, teacher, micro, denominators=denominator)
            if align_tracker:
                retained = retained + tracker_objective(
                    policy, micro, seed, teacher=teacher, denominators=(2 * len(keep), len(keep))
                )
            return retained

        native_value = accumulate(native, native_objective, 0.5)
        native_gradient = flatten_gradients(parameters).clone()
        optimizer.zero_grad(set_to_none=True)
        if speed_repair:
            torch.manual_seed(keep_seed)
        keep_share = len(keep) / 32
        keep_value = keep_share * accumulate(
            keep,
            keep_objective,
            0.25 * retention_coefficient * keep_share,
        )
        reached_value = 0.
        if reached:
            reached_counts = tracker_label_counts(reached)
            reached_value = accumulate(
                reached, lambda micro, _: tracker_objective(policy, micro, seed, denominators=reached_counts),
                0.25 * retention_coefficient * (1. - keep_share),
            )
            keep_value += (1. - keep_share) * reached_value
        keep_gradient = flatten_gradients(parameters).clone()
        combined = native_gradient + keep_gradient
        offset = 0
        for parameter in parameters:
            parameter.grad = combined[offset:offset + parameter.numel()].reshape_as(parameter).clone()
            offset += parameter.numel()
        def corrective_objective(micro, denominator, parts=correction_parts):
            if align_tracker:
                return tracker_objective(policy, micro, seed, denominators=tracking_counts)
            training_mode(policy, True)
            return diffusion_loss(
                policy, micro, denominators=denominator, components=parts
            )

        if speed_repair and correction_weight:
            torch.manual_seed(named_stream(seed, done, "correction"))
        tracking_counts = tracker_label_counts(corrected) if align_tracker and correction_weight else None
        correction_value = (
            accumulate(corrected, corrective_objective, correction_weight)
            if correction_weight
            else 0.0
        )
        near_value = 0.
        if speed_repair and correction_weight and not align_tracker:
            from ads.diffusion_planner.repair_objective import near_term_loss
            offset = 4 * (done % 8)
            near = near_term_loss(policy, corrected[offset:offset + 4], seed)
            if not torch.isfinite(near):
                raise FloatingPointError("Non-finite near-term speed objective")
            (correction_weight * near).backward()
            near_value = float(near.detach())
            correction_value += near_value
        gradient = float(
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        )
        before = torch.cat([p.detach().reshape(-1) for p in parameters]).clone()
        ema_report = {}
        if not align_tracker:
            ema_before = torch.cat([p.detach().reshape(-1) for p in ema_parameters]).clone()

            def ema_native(samples=native, objective=native_objective):
                return accumulate(samples,
                                  lambda micro, denom: objective(micro, denom, parts={}),
                                  0.5)

            def ema_keep(samples=keep):
                if speed_repair:
                    torch.manual_seed(keep_seed)
                return accumulate(samples, keep_objective, 0.25 * retention_coefficient)

            devices = [policy.device.index or 0] if policy.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.set_rng_state(rng_cpu)
                if rng_cuda is not None:
                    torch.cuda.set_rng_state(rng_cuda, policy.device)
                ema_gradients, ema_reference_losses = gradients_at(
                    parameters, ema_before, [ema_native, ema_keep])
        optimizer.step()
        student_constraint = constrain_step(parameters, before,
                                            [native_gradient, keep_gradient])
        if not align_tracker:
            with torch.no_grad():
                for (_, parameter), averaged in zip(trainable, ema_parameters):
                    averaged.add_(parameter.detach() - averaged, alpha=1 - ema_decay)
            ema_report = dict(
                ema_constraint=constrain_step(ema_parameters, ema_before, ema_gradients),
                ema_reference_losses=ema_reference_losses, ema_gradient_reference="ema_before_update",
            )
        losses.append(
            {
                "update": done + 1,
                "native_loss": native_value,
                "retention_loss": keep_value,
                "correction_loss": correction_value,
                **({"near_term_loss": near_value} if speed_repair and not align_tracker else {}),
                **({"tracker_label_counts": tracking_counts} if tracking_counts else {}),
                **({"reached_keep_loss": reached_value} if reached else {}),
                "gradient_norm": gradient,
                "update_rule": rule,
                "native_supervised_loss": native_parts.get('ego', 0.0) + native_parts.get('neighbors', 0.0),
                "native_teacher_loss": native_parts.get('teacher', 0.0),
                "student_constraint": student_constraint,
                **ema_report,
                "correction_ego_loss": correction_parts.get("ego", 0.0),
                "correction_neighbor_loss": correction_parts.get("neighbors", 0.0),
                "total_loss": 0.5 * native_value
                + 0.25 * retention_coefficient * keep_value
                + correction_weight * correction_value,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "ema_decay": ema_decay,
            }
        )
        if progress and ((update + 1) % 10 == 0 or update + 1 == updates):
            progress(done + 1, done_before + updates, losses[-1])
        checkpoint_interval = 25 if align_tracker else 500 if speed_repair else 50
        if checkpoint and (done + 1) % checkpoint_interval == 0 and update + 1 < updates:
            deploy_snapshot(done + 1)
            checkpoint(policy, done + 1)
            policy.network.load_state_dict(policy.training_state, strict=True)
    for key, value in frozen.items():
        if not torch.equal(
            value, policy.network.state_dict()[key].detach().cpu()
        ) or not torch.equal(value, ema[key]):
            raise AssertionError(f"Frozen DP state changed: {key}")
    deploy_snapshot(done_before + updates)
    if checkpoint:
        checkpoint(policy, done_before + updates)
    return {
        "gradient_updates": updates,
        "cumulative_updates": done_before + updates,
        "batch_size": 128 if correction_weight else 96,
        "micro_batch_size": micro_batch_size,
        "category_samples": {
            k: updates * n
            for k, n in (
                ("native", 64),
                ("keep", 32),
                ("correction", 32 if correction_weight else 0),
            )
        },
        "exposure": policy.repair_state["exposure"],
        "trainable_parameters": names,
        "trainable_elements": sum(p.numel() for p in parameters),
        "teacher_sha256": teacher_hash,
        "retention_coefficient": retention_coefficient,
        "losses": losses,
        "frozen_state_unchanged": True,
        "deployment": "student" if align_tracker else "student_ema",
        "update_rule": rule,
        "successful_reference": "official_initial_deployment",
        "elapsed_s": time.perf_counter() - started,
    }
