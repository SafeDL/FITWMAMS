"""使用 ΔF>0 自然去重样本与各域原生多步损失微调 7 套新权重（外加 rounD 纯保持验证）。"""

import argparse
import itertools
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.carl import repair_objective, repair_samples
from ads.carl.exiD import handback_training as exid
from ads.common import counterfactual_world
from ads.common import handback_fit as fit
from ads.common.constraints import constrain_step, flatten_gradients
from ads.comparison import closed_loop_acceptance as acceptance
from ads.comparison import closed_loop_supply as supply
from ads.comparison import closed_loop_training as legacy_training
from ads.comparison import multistep_materials as multistep
from ads.comparison import natural_repair_selection as selection
from ads.comparison.highD import handback_training as high
from ads.comparison.protocol import ADS, SEED, freeze, sha256
from ads.flow_planner.rounD import conditional_repair as round_released
from ads.flow_planner.rounD import handback_training as ring
from ads.flow_planner.rounD import joint_sequence_refit as joint
from ads.vector_planner.inD import handback_training as urban
from ads.vector_planner.inD import repair as ind_train

ROUND_KEEP_START = 600
ROUND_END = 1000
ROUND_UPDATES = ROUND_END - ROUND_KEEP_START
ROUND_BATCH = 8
ROUND_EMA_DECAY = 0.975
KEEP_VERIFY = "keep_verify"
ALL_GROUPS = tuple(supply.GROUPS)
UPDATES = {
    "highD": high.keep.STEPS,
    "exiD": exid.UPDATES,
    "rounD": ROUND_UPDATES,
    "inD": urban.UPDATES,
}
BATCHES = {
    "highD": high.BATCH,
    "exiD": exid.BATCH,
    "rounD": ROUND_BATCH,
    "inD": urban.BATCH,
}


def train_dir(group, out_root=ADS):
    return (
        Path(out_root)
        .joinpath(*supply.GROUPS[group])
        .joinpath("closed_loop/natural_repair/training")
    )


def load_multistep_pool(group, table, obs, assets, adapter, *, supply_root=ADS):
    domain, planner = supply.GROUPS[group]
    root = supply.folder(group, supply_root)
    examples = []
    for row in table.assign(group=group).to_dict("records"):
        assert (
            Path(row["path"]).resolve().is_relative_to((root / "discovery").resolve())
        )
        item, _ = supply.load_item(row, obs)
        path = root / "cases" / row["instance_id"] / (row["arm"] + ".npz")
        assert row["found"] and row["trace_sha256"] == sha256(path)
        if domain == "exiD":
            sample = multistep.exid_multistep_material(item, path, row, adapter, assets)
        else:
            with np.load(path, allow_pickle=False) as trace:
                data = {k: trace[k] for k in trace.files}
            if domain == "highD":
                sample = high.material(item, planner, row, data)
            elif domain == "rounD":
                sample = multistep.round_multistep_material(item, row, data, assets)
            else:
                sample = multistep.ind_multistep_material(item, row, data, assets)
        examples.append(sample)
    return examples


def _round_state_dict(path):
    assert sha256(path) == acceptance.NATURAL_SHA256["rounD"]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt["ema_state_dict"] if isinstance(ckpt, dict) and "ema_state_dict" in ckpt else ckpt


def _round_setup(device="cuda"):
    torch.manual_seed(SEED)
    state = _round_state_dict(ADS / "rounD/flow_planner/weights/natural_keep/model.pth")
    behavior = round_released.ConditionalFlowPlanner(device)
    learner = joint.NativeAlignedPlanner(device)
    teacher = joint.FlowPlannerCandidate(device)
    behavior.network.load_state_dict(state, strict=True)
    learner.network.load_state_dict(state, strict=True)
    # 解除纯保持训练造成的中性路由饱和，两个专家的零输出保持初始轨迹不变。
    learner.network.conditional_repair = joint.NativeAlignedRepair(
        learner.network.model_decoder.hidden_dim
    ).to(device)
    behavior.network.requires_grad_(False)
    teacher.network.requires_grad_(False)

    names = json.loads(joint.RECEIPT.read_text())["trainable_parameters"]
    by_name = dict(learner.network.named_parameters())
    for name, parameter in by_name.items():
        parameter.requires_grad_(name in names)
    shared = [by_name[name] for name in names if name.startswith(joint.SHARED_LAYERS)]
    experts = [by_name[name] for name in names if name.startswith(joint.EXPERT_LAYERS)]
    route = tuple(learner.network.conditional_repair.router.parameters())
    values = (*shared, *experts)
    assert {id(p) for p in (*values, *route)} == {id(by_name[name]) for name in names}
    main_opt = torch.optim.AdamW(
        [
            {"params": shared, "lr": joint.RATE},
            {"params": experts, "lr": joint.EXPERT_RATE},
        ],
        weight_decay=0.0,
    )
    route_opt = torch.optim.AdamW(route, lr=joint.ROUTER_RATE, weight_decay=1e-4)
    ema = {name: by_name[name].detach().clone() for name in names}
    shared_size = sum(p.numel() for p in shared)
    return behavior, learner, teacher, main_opt, route_opt, (shared_size, route, values), names, ema


def _round_step(step_idx, ctx, keep, samples, assets, memory, device="cuda"):
    behavior, learner, teacher, main_opt, route_opt, (shared_size, route, values), names, ema = ctx
    native_memory, route_memory = memory
    cosine = 1.0 + math.cos(math.pi * step_idx / ROUND_UPDATES)
    shared_scale = 0.1 + 0.086 * 0.5 * cosine
    expert_scale = min(1.0, (step_idx + 1) / 20.0) * (0.15 + 0.85 * 0.5 * cosine)
    main_opt.param_groups[0]["lr"] = joint.RATE * shared_scale
    main_opt.param_groups[1]["lr"] = joint.EXPERT_RATE * expert_scale
    route_opt.param_groups[0]["lr"] = joint.ROUTER_RATE * expert_scale

    free, critical_all, native_batch = keep
    critical, anchor = critical_all[:3], critical_all[3:]

    def grads(loss):
        route_opt.zero_grad(set_to_none=True)
        main_g = joint.gradient(loss, main_opt, values)
        return main_g, flatten_gradients(route)

    free_loss = joint.ordinary_retention(learner, teacher, free)
    free_grad, _ = grads(free_loss)
    critical_loss = joint.preserve_loss(learner, teacher, critical)
    critical_grad, _ = grads(critical_loss)
    with learner.through_native_route():
        native_loss = joint.native_objective(learner, teacher, native_batch)
        anchor_loss = joint.preserve_loss(learner, behavior, anchor)
    native_grad, native_route = grads(native_loss)
    anchor_grad, keep_route = grads(anchor_loss)
    critical_grad = 0.5 * (critical_grad + anchor_grad)

    zero_main = torch.zeros_like(native_grad)
    zero_route = torch.zeros_like(native_route)
    exec_grad, exec_route, road_grad = zero_main, zero_route, zero_main
    exec_val = 0.0
    dir_rows, dir_owners = [], []

    if samples:
        control = assets.control
        corr = samples[:ROUND_BATCH]
        post = samples[ROUND_BATCH:]
        dir_rows = [s for s in corr if not s["road"]]
        road_rows = [s for s in corr if s["road"]]
        n_corr = float(len(corr))
        if dir_rows:
            dir_owners = [int(s["owner"]) for s in dir_rows]
            pred = learner.for_execution_fit(
                dir_rows, [s["context"] for s in dir_rows], torch.tensor(dir_owners, device=device)
            )
            proxy = SimpleNamespace(device=device, native_sample=lambda *_a, **_k: pred)
            dir_loss = joint.causal_execution_loss(proxy, dir_rows, control) * (
                len(dir_rows) / n_corr
            )
            g_m, g_r = grads(dir_loss)
            exec_grad = exec_grad + g_m
            exec_route = exec_route + g_r
            exec_val += float(dir_loss.detach())
        if post:
            with learner.through_native_route():
                post_loss = joint.causal_execution_loss(learner, post, control) * (
                    0.25 * len(post) / n_corr
                )
            g_m, g_r = grads(post_loss)
            exec_grad = exec_grad + g_m
            exec_route = exec_route + g_r
            exec_val += float(post_loss.detach())
        exec_grad[:shared_size].zero_()
        if road_rows:
            neutral = torch.zeros(len(road_rows), dtype=torch.long, device=device)
            road_proxy = SimpleNamespace(
                device=device,
                native_sample=lambda rows, contexts, **_k: learner.native_sample(
                    rows, contexts, route_labels=neutral, track_grad=True
                ),
            )
            road_loss = joint.causal_execution_loss(road_proxy, road_rows, control) * (
                len(road_rows) / n_corr
            )
            road_grad, _ = grads(road_loss)

    native_memory = joint.running_direction(native_grad, native_memory)
    route_memory = joint.running_direction(native_route, route_memory)

    before_main = torch.cat([p.detach().flatten() for p in values])
    joint.set_gradient(
        values,
        0.5 * free_grad
        + 0.75 * critical_grad
        + 0.75 * native_grad
        + 0.8 * exec_grad
        + 0.2 * road_grad,
    )
    main_norm = float(torch.nn.utils.clip_grad_norm_(values, 2.0, error_if_nonfinite=True))
    main_opt.step()
    constrain_step(values, before_main, (native_grad, critical_grad, native_memory))

    keep_ctx = learner.context(free + critical + native_batch)
    keep_logits = learner.network.conditional_repair.router(keep_ctx)
    neutral_ce = F.cross_entropy(
        keep_logits, torch.zeros(len(keep_logits), device=device, dtype=torch.long)
    )
    exec_scale = 0.0
    if dir_rows:
        dir_logits = learner.network.conditional_repair.router(learner.context(dir_rows))
        dir_ce = F.cross_entropy(
            dir_logits, torch.tensor(dir_owners, device=device, dtype=torch.long)
        )
        route_loss = 0.5 * (neutral_ce + dir_ce)
        supervised = joint.gradient(route_loss, route_opt, route)
        n_scale = (supervised.norm() / native_route.norm().clamp_min(1e-12)).clamp_max(1.0)
        protected = joint.protected_execution_gradient(exec_route, native_route)
        combined, exec_scale = joint.bounded_execution_gradient(supervised, protected)
        joint.set_gradient(route, combined + n_scale * native_route)
    else:
        route_loss = neutral_ce
        supervised = joint.gradient(route_loss, route_opt, route)
        n_scale = (supervised.norm() / native_route.norm().clamp_min(1e-12)).clamp_max(1.0)
        joint.set_gradient(route, supervised + n_scale * native_route)
    before_route = torch.cat([p.detach().flatten() for p in route])
    route_opt.step()
    constrain_step(route, before_route, (native_route, keep_route, route_memory))

    by_name = dict(learner.network.named_parameters())
    for name in names:
        ema[name].lerp_(by_name[name].detach(), 1.0 - ROUND_EMA_DECAY)

    record = {
        "update": step_idx + 1,
        "ordinary": float(free_loss.detach()),
        "critical": float(critical_loss.detach()),
        "native": float(native_loss.detach()),
        "anchor": float(anchor_loss.detach()),
        "correction": exec_val,
        "router": float(route_loss.detach()),
        "execution_router_scale": float(exec_scale),
        "norm": main_norm,
    }
    return record, (native_memory, route_memory)


def _train_round(dest, pool, assets, *, updates=ROUND_UPDATES, dry_run=False):
    ctx = _round_setup("cuda")
    learner, ema = ctx[1], ctx[7]
    stream = list(fit.draws(pool, ROUND_BATCH, updates)) if pool is not None else []
    keep_iter = itertools.islice(ring.retention(), ROUND_KEEP_START, ROUND_KEEP_START + updates)
    memory = (None, None)
    log = []
    start = perf_counter()
    for i, keep in enumerate(keep_iter):
        samples = fit.sample(pool, stream[i * ROUND_BATCH : (i + 1) * ROUND_BATCH]) if stream else []
        rec, memory = _round_step(i, ctx, keep, samples, assets, memory, "cuda")
        rec["seconds"] = perf_counter() - start
        log.append(rec)
        if not dry_run and (i + 1) % 50 == 0:
            print(dest.name, rec, flush=True)
    if dry_run:
        assert all(np.isfinite(v) for v in log[-1].values())
        return log[-1]
    dest.mkdir(parents=True, exist_ok=True)
    state = {k: ema.get(k, v) for k, v in learner.network.state_dict().items()}
    fit.save(dest, state, stream, log)
    return log[-1]


def _exid_draws(pool, batch, updates):
    rng = np.random.default_rng(SEED)
    ids = exid.train.cyclic(len(pool), batch * updates, rng)
    rng_keep = np.random.default_rng(supply.seed("handback", "return"))
    queues = {}
    for i in ids:
        data, n = pool[i]
        if not queues.get(i):
            queues[i] = list(rng.permutation(n))
        j = queues[i].pop()
        total = len(data["target"])
        post = rng_keep.integers(n, total) if n < total else -1
        yield int(i), int(j), int(post)


def _train_exid(dest, pool, assets, retention, *, updates=exid.UPDATES, dry_run=False):
    recipe, keep, replay = retention
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    base = exid.search.frozen_weights()
    teacher = (
        exid.search.CaRLLanelet("cuda", checkpoint=base)
        .policy.network.eval()
        .requires_grad_(False)
    )
    model = exid.search.CaRLLanelet("cuda", checkpoint=base)
    net = model.policy.network
    assert repair_objective.configure(net) == recipe["trainable"]
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
    stream = list(_exid_draws(pool, exid.BATCH, updates))
    log = []
    start = perf_counter()
    for i in range(updates):
        draw = keep[i]
        denom = max(1, updates - 1)
        optimizer.param_groups[0]["lr"] = 1e-5 + (1e-6 - 1e-5) * i / denom
        optimizer.zero_grad(set_to_none=True)
        a, _ = repair_objective.loss(
            net, teacher, repair_samples.collate([replay[j] for j in draw["native"]], "cuda")
        )
        a.backward()
        g = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        retained = [exid.REPAIR / "recorded_keep" / f for f in draw["recorded"]]
        h_loss = 0.5 * sum(
            exid.train.execution_loss(net, files, "cuda", assets, teacher).mean()
            for files in (retained, draw["generated"])
        )
        h_loss.backward()
        h = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        tail = multistep.exid_multistep_loss(
            net, pool, stream[i * exid.BATCH : (i + 1) * exid.BATCH], assets
        )
        tail.backward()
        grad = g + h + 0.25 * flatten_gradients(params)
        for p, v in zip(params, grad.split([p.numel() for p in params]), strict=True):
            p.grad = v.view_as(p)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        before = torch.cat([p.detach().flatten() for p in params])
        optimizer.step()
        summary = constrain_step(params, before, [g, h])
        log.append(
            {
                "update": i + 1,
                "native": float(a.item()),
                "keep": float(h_loss.item()),
                "correction": float(tail.item()),
                "norm": float(norm.item()),
                "step": float(summary["actual_step_norm"]),
                "seconds": perf_counter() - start,
            }
        )
        if not dry_run and (i + 1) % 50 == 0:
            print(dest.name, log[-1], flush=True)
    if dry_run:
        assert all(np.isfinite(v) for v in log[-1].values())
        return log[-1]
    dest.mkdir(parents=True, exist_ok=True)
    fit.save(dest, net.state_dict(), stream, log)
    return log[-1]


def _train_ind(dest, pool, assets, retained, *, updates=urban.UPDATES, dry_run=False):
    bank, order, frozen = retained
    torch.manual_seed(SEED)
    net = ind_train.conditional.ConditionalVectorTransformer.from_base(frozen).train()
    names = [name for name, p in net.named_parameters() if p.requires_grad]
    assert names == ind_train.data.read(urban.PROTOCOL)["trainable_parameters"]
    groups = ind_train.parameter_groups(net)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["shared"], "lr": ind_train.SHARED_LR},
            {
                "params": groups["experts"],
                "lr": ind_train.Settings().expert_lr,
                "weight_decay": ind_train.EXPERT_DECAY,
            },
            {
                "params": groups["router"],
                "lr": ind_train.ROUTER_LR,
                "weight_decay": ind_train.ROUTER_DECAY,
            },
        ],
        weight_decay=0.0,
        fused=True,
    )

    def schedule(step):
        return min(1.0, (step + 1) / 20.0) * (
            0.15 + 0.425 * (1.0 + np.cos(np.pi * step / ind_train.STEPS[-1]))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda _: 1.0, schedule, lambda _: 1.0]
    )
    rng = torch.Generator(device="cuda")
    params = net.state_dict()
    ema = {k: params[k].clone() for k in names}
    stream = list(fit.draws(pool, urban.BATCH, updates))
    log = []
    start = perf_counter()
    fields = (*ind_train.model.FIELDS, "commands", "physical", "target", "valid")
    for i in range(updates):
        keep = [
            {k: v[order[name][i]] for k, v in bank[name].items()}
            for name in ind_train.RETENTION_NAMES
        ]
        rng.manual_seed(ind_train.named_stream(SEED, "inD_VectorPlanner_perturb", i))
        active = ind_train.recovery.perturb(keep[0], rng)
        with torch.no_grad():
            keep[0]["base_plan"] = ind_train.predictions(frozen, keep[0])[
                :, : ind_train.BASE_ANCHOR_FRAMES
            ]
        samples = fit.sample(pool, stream[i * urban.BATCH : (i + 1) * urban.BATCH])
        owner = torch.tensor([int(s["owner"]) for s in samples], device="cuda")
        vectors = {
            k: torch.as_tensor(np.stack([s[k] for s in samples]), device="cuda")
            for k in fields
        }
        weights = torch.where(owner == 0, 0.25, 1.0) * len(samples) / urban.BATCH
        # 直接走原生 inD/repair.py executed_loss（5 步指令 + 5 步后继 + 15 步走廊）。
        losses = ind_train.repair_update(
            net,
            groups,
            optimizer,
            *keep,
            (vectors, weights, owner),
            active,
            assets,
            ind_train.Settings(),
        )
        scheduler.step()
        for name, average in ema.items():
            average.lerp_(params[name], 1.0 - ind_train.EMA_DECAY)
        log.append({"update": i + 1, "seconds": perf_counter() - start, **losses})
        if not dry_run and (i + 1) % 50 == 0:
            print(dest.name, log[-1], flush=True)
    if dry_run:
        assert all(np.isfinite(v) for v in log[-1].values())
        return log[-1]
    dest.mkdir(parents=True, exist_ok=True)
    state = {k: ema.get(k, v) for k, v in params.items()}
    fit.save(dest, state, stream, log)
    return log[-1]


def _train_high_step(planner, pool):
    torch.manual_seed(SEED)
    model, _ = high.keep.network(planner)
    teacher = high.keep.joint.high.policy(planner, "official")
    teacher.network.eval().requires_grad_(False)
    params = [p for p in model.network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=high.keep.RATE, weight_decay=high.keep.WEIGHT_DECAY)
    stream = list(fit.draws(pool, high.BATCH, 1))
    mini = next(high.retention(planner))
    optimizer.zero_grad(set_to_none=True)
    if planner == "carl":
        natural, _ = high.keep.carl.loss(
            model.network, teacher.network, high.keep.collate(mini, "cuda")
        )
    else:
        natural = high.keep.dp.retention_loss(model, teacher, mini)
    natural.backward()
    tail = high.loss(model, fit.sample(pool, stream), high.BATCH)
    (0.25 * tail).backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    rec = {
        "update": 1,
        "keep": float(natural.item()),
        "correction": float(tail.item()),
        "norm": float(norm.item()),
    }
    assert all(np.isfinite(v) for v in rec.values())
    return rec


def _protocol(group, *, supply_root=ADS, out_root=ADS):
    domain, planner = supply.GROUPS[group]
    if domain == "highD":
        base_sha = sha256(high.keep.joint.high.paths(planner)["official"])
    elif domain == "exiD":
        base_sha = sha256(exid.search.frozen_weights())
    elif domain == "inD":
        base_sha = sha256(ind_train.search.frozen_base())
    else:
        base_sha = acceptance.NATURAL_SHA256["rounD"]
    sel_dir = selection.selection_dir(group, out_root)
    return {
        "master": SEED,
        "group": group,
        "domain": domain,
        "planner": planner,
        "world": "integrated_conformal_counterfactual",
        "shield": False,
        "base_sha256": base_sha,
        "updates": UPDATES[domain],
        "batch": BATCHES[domain],
        "selection_protocol_sha256": sha256(sel_dir / "protocol.json"),
        "roster_sha256": sha256(sel_dir / "roster.csv"),
        "supply_protocol_sha256": sha256(supply.folder(group, supply_root) / "protocol.json"),
        "targets": [list(t) for t in selection.TARGETS[group]],
        "recipe": {
            "rounD": f"natural_keep_reset_conditional_repair_{ROUND_UPDATES}_split_lr_ema_router_guard",
            "exiD": "aligned_5step_pose_rollout_two_tick_10hz",
            "inD": "native_executed_loss_5cmd_5state_15corridor",
            "highD": "native_execution_command_alignment",
        }[domain],
    }


def _seal_result(group, name, table, dest, *, is_keep_verify=False):
    domain, planner = supply.GROUPS[group]
    receipt = json.loads((dest / "receipt.json").read_text())
    log = pd.read_csv(dest / "updates.csv")
    state = torch.load(dest / "weights.pth", map_location="cpu", weights_only=True)
    assert np.isfinite(log.to_numpy(dtype=float)).all()
    assert all(torch.isfinite(v).all().item() for v in state.values())
    loss_col = "tail_loss" if domain == "inD" else "correction"
    fields = {
        "group": group,
        "domain": domain,
        "planner": planner,
        "candidate": name,
        "weight_sha256": receipt["weight"],
        "updates": int(receipt["updates"]),
        "selected": 0 if is_keep_verify else int(len(table)),
        "unique_roots": 0 if is_keep_verify else int(table.root_id.nunique()),
        "train_seconds": float(log["seconds"].iloc[-1]),
        "final_loss": float(log[loss_col].iloc[-1]),
        "all_finite": True,
        "curve_sha256": sha256(dest / "updates.csv"),
    }
    supply._extend_protocol(dest / "receipt.json", fields)
    return fields


def run_group(
    group,
    candidate=None,
    *,
    dry_run=False,
    include_keep_verify=False,
    supply_root=ADS,
    out_root=ADS,
):
    torch.set_num_threads(1)
    domain, planner = supply.GROUPS[group]
    root = train_dir(group, out_root)
    names = [name for name, _ in selection.TARGETS[group]]
    if group == "rounD" and include_keep_verify:
        names = [KEEP_VERIFY, *names]
    if candidate is not None:
        if candidate not in (*names, KEEP_VERIFY if group == "rounD" else None):
            raise ValueError(f"{group} 未登记训练候选 {candidate}")
        names = [candidate]

    if not dry_run:
        spec = _protocol(group, supply_root=supply_root, out_root=out_root)
        freeze(root / "protocol.json", spec)

    inputs = None
    retained = None
    results = []
    for name in names:
        dest = root / name
        if not dry_run and fit.complete(dest):
            table = (
                pd.DataFrame(columns=["root_id"])
                if name == KEEP_VERIFY
                else selection.load_roster(group, name, out_root=out_root)
            )
            results.append(_seal_result(group, name, table, dest, is_keep_verify=(name == KEEP_VERIFY)))
            continue
        with supply.typed_inputs(), counterfactual_world.integrated_world(domain):
            if inputs is None:
                inputs = legacy_training.runtime(group)
                if domain == "exiD":
                    retained = exid.inputs()
                elif domain == "inD":
                    retained = urban.retention()
            if name == KEEP_VERIFY:
                table = pd.DataFrame(columns=["root_id"])
                pool = None
            else:
                table = selection.load_roster(group, name, out_root=out_root)
                subset = table.head(BATCHES[domain]) if dry_run else table
                pool = load_multistep_pool(
                    group, subset, *inputs, supply_root=supply_root
                )
            assets = inputs[1]
            if domain == "highD":
                if dry_run:
                    rec = _train_high_step(planner, pool)
                else:
                    high.train(planner, dest, pool)
            elif domain == "exiD":
                rec = _train_exid(
                    dest, pool, assets, retained, updates=1 if dry_run else exid.UPDATES, dry_run=dry_run
                )
            elif domain == "rounD":
                rec = _train_round(
                    dest, pool, assets, updates=1 if dry_run else ROUND_UPDATES, dry_run=dry_run
                )
            else:
                rec = _train_ind(
                    dest, pool, assets, retained, updates=1 if dry_run else urban.UPDATES, dry_run=dry_run
                )
        if dry_run:
            print(json.dumps({"group": group, "candidate": name, "dry_run": True, **rec}), flush=True)
            results.append({"group": group, "candidate": name, **rec})
        else:
            results.append(
                _seal_result(group, name, table, dest, is_keep_verify=(name == KEEP_VERIFY))
            )
    return results


def load_policy(group, name, *, out_root=ADS):
    domain, planner = supply.GROUPS[group]
    path = train_dir(group, out_root) / name / "weights.pth"
    if domain == "highD":
        return high.policy(planner, path)
    if domain == "exiD":
        return exid.search.CaRLLanelet("cuda", checkpoint=path)
    if domain == "rounD":
        return ring.policy(path)
    return urban.policy(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=ALL_GROUPS)
    parser.add_argument("--candidate")
    parser.add_argument("--include-keep-verify", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--supply-root", type=Path, default=ADS)
    parser.add_argument("--out-root", type=Path, default=ADS)
    args = parser.parse_args()
    groups = [args.group] if args.group else ALL_GROUPS
    for group in groups:
        res = run_group(
            group,
            args.candidate,
            dry_run=args.dry_run,
            include_keep_verify=args.include_keep_verify or (group == "rounD" and args.candidate is None),
            supply_root=args.supply_root,
            out_root=args.out_root,
        )
        print(group, res, flush=True)


if __name__ == "__main__":
    main()
