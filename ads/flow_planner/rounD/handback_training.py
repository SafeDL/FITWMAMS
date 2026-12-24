"""Train the same Flow Planner and retention-only reference on paired draws."""

import json
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ads.common import handback_fit as fit
from ads.common import handback_plan as plan
from ads.common.constraints import constrain_step, flatten_gradients
from ads.comparison.protocol import SEED
from ads.flow_planner.rounD import conditional_repair as released
from ads.flow_planner.rounD import handback_native as native
from ads.flow_planner.rounD import joint_sequence_refit as joint

UPDATES = 1000
BATCH = 8


def retention():
    replay = native.replay()
    schedule = native.schedule()
    keep = json.loads(
        (joint.KEEP_RECEIPT.parent / "training_protocol.json").read_text()
    )
    assert keep["updates"] == [UPDATES] and keep["keep_per_update"] == [6, 6, 6]
    updates = schedule["updates"]
    assert [x["step"] for x in updates] == list(range(800, 1000))
    rows = {}
    with np.load(joint.BATCHES, allow_pickle=False) as archive:

        def decode(obj):
            if isinstance(obj, dict):
                if set(obj) == {"array"}:
                    return archive[obj["array"]]
                return {k: decode(v) for k, v in obj.items()}
            return obj

        for step in updates:
            # Read no old failure labels or teacher-controlled retention scenes.
            for idx in step["free_flow"] + step["critical"]:
                if idx not in rows:
                    rows[idx] = decode(schedule["rows"][idx])
    for i in range(UPDATES):
        current = updates[i % 200]
        free = [rows[j] for j in current["free_flow"]]
        critical = [
            rows[j] for j in current["critical"] + updates[(i + 100) % 200]["critical"]
        ]
        nuplan = [replay[k] for k in current["native"]]
        assert len(free) == len(critical) == len(nuplan) == 6
        yield free, critical, nuplan


def setup():
    torch.manual_seed(SEED)
    teacher = joint.FlowPlannerCandidate("cuda")
    teacher.network.requires_grad_(False)
    learner = joint.NativeAlignedPlanner("cuda")
    receipt = released.release()[1][released.KEEP]
    names = receipt["trainable_parameters"]
    params = dict(learner.network.named_parameters())
    for key, p in params.items():
        p.requires_grad_(key in names)
    shared = [params[k] for k in names if k.startswith(joint.SHARED_LAYERS)]
    experts = [params[k] for k in names if k.startswith(joint.EXPERT_LAYERS)]
    router = list(learner.network.conditional_repair.router.parameters())
    assert {id(v) for v in shared + experts + router} == {id(params[k]) for k in names}
    optimizer = torch.optim.AdamW(
        [
            {"params": shared, "lr": joint.RATE},
            {"params": experts, "lr": joint.EXPERT_RATE},
            {"params": router, "lr": joint.ROUTER_RATE, "weight_decay": 1e-4},
        ],
        weight_decay=0.0,
    )
    return teacher, learner, optimizer, (shared, experts, router)


def step(i, setup, keep, samples, assets):
    teacher, learner, optimizer, (shared, experts, router) = setup
    params = shared + experts + router
    scale = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / UPDATES))
    for group, lr in zip(
        optimizer.param_groups,
        (joint.RATE, joint.EXPERT_RATE, joint.ROUTER_RATE),
        strict=True,
    ):
        group["lr"] = lr * scale
    free, critical, native_batch = keep

    def gradient(value):
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        return flatten_gradients(params)

    free_loss = joint.ordinary_retention(learner, teacher, free)
    a = gradient(free_loss)
    critical_loss = joint.preserve_loss(learner, teacher, critical)
    b = gradient(critical_loss)
    with learner.through_native_route():
        native_loss = joint.native_objective(learner, teacher, native_batch)
    c = gradient(native_loss)
    total = 0.5 * a + 0.75 * b + 0.75 * c
    tail_value = 0.0
    labels = [0] * 18
    if samples:
        owner = [s["owner"] for s in samples[:BATCH]] + [0] * (len(samples) - BATCH)
        pose = learner.for_execution_fit(
            samples, [s["context"] for s in samples], torch.tensor(owner, device="cuda")
        )
        tail = fit.mean(plan.cost(pose, samples, assets), BATCH)
        g = gradient(tail)
        g[: sum(v.numel() for v in shared)] = 0
        total += 0.25 * g
        tail_value = tail.item()
        labels.extend(owner)
    context = learner.context(free + critical + native_batch + samples)
    logits = learner.network.conditional_repair.router(context)
    route_loss = F.cross_entropy(logits, torch.tensor(labels, device="cuda"))
    total += gradient(route_loss)
    joint.set_gradient(params, total)
    norm = torch.nn.utils.clip_grad_norm_(params, 2.0, error_if_nonfinite=True)
    before = torch.cat([p.detach().reshape(-1) for p in params])
    optimizer.step()
    constrain_step(params, before, (a, b, c))
    return {
        "update": i + 1,
        "ordinary": free_loss.item(),
        "critical": critical_loss.item(),
        "native": native_loss.item(),
        "correction": tail_value,
        "router": route_loss.item(),
        "norm": norm.item(),
    }


def train(dest, pool, assets):
    if fit.complete(dest):
        return
    dest.mkdir(exist_ok=True, parents=True)
    state = setup()
    stream = list(fit.draws(pool, BATCH, UPDATES)) if pool is not None else []
    log = []
    start = perf_counter()
    for i, keep in enumerate(retention()):
        samples = (
            fit.sample(pool, stream[i * BATCH : (i + 1) * BATCH]) if stream else []
        )
        log.append(
            {**step(i, state, keep, samples, assets), "seconds": perf_counter() - start}
        )
        if (i + 1) % 100 == 0:
            print(dest.name, log[-1], flush=True)
    assert len(log) == UPDATES
    fit.save(dest, state[1].network.state_dict(), stream, log)


def policy(path):
    student = released.ConditionalFlowPlanner("cuda")
    student.network.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return student
