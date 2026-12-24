"""Fit matched inD VectorPlanner repair arms with observation-conditioned experts."""

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.common.constraints import constrain_step
from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.curved_execution_loss import advance, flow_commands, masked_mean
from ads.common.new_ads_admission import world_assets
from ads.common.randomness import named_stream
from ads.vector_planner.inD import (
    conditional,
    data,
    materials,
    model,
    panels,
    recovery,
    search,
    train,
)
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import recorded_protocol

ARMS = ("Base", "Natural-Keep-Only", "Pure-Weight Tail-Repaired")
STEPS = (250, 400, 600, 800)
SEEDS = (SEED, SEED + 1, SEED + 2)
BATCH = (24, 16, 16, 32)
RETENTION_NAMES = ("recorded", "natural", "tail_safe")
COLLISION_WEIGHT = 1.5
BASE_ANCHOR_FRAMES = 15
BASE_ANCHOR_SCALE = (.05, .05, .10, .10)
LOW_SPEED = 1.5
ROAD_SPEED_FLOOR = .5
MILD_ACCELERATION = -.5
TAIL_SLOTS = (11, 5, 2, 9, 5)
TRAIN_FRONT_OCCUPIED_WEIGHT = 2.
SHARED_LR = 4.e-6
ROUTER_LR = 8.e-4
ROUTER_DECAY = 1.e-4
EXPERT_DECAY = 1.e-4
EXECUTION_ROUTER_CAP = .20
EMA_DECAY = .99


@dataclass(frozen=True)
class Settings:
    expert_lr: float = 3.e-4
    neutral_weight: float = .65
    anchor_weight: float = .16
    tail_weight: float = 1.
    quiet_weight: float = .05

    def __post_init__(self):
        if not (.16 <= self.anchor_weight <= .20 and 2.5e-4 <= self.expert_lr <= 4.e-4
                and .58 <= self.neutral_weight <= .75 and 1. <= self.tail_weight <= 1.4
                and .03 <= self.quiet_weight <= .10):
            raise ValueError("Repair settings fall outside the registered calibration bounds")


def load_train():
    receipt = data.read(train.OUT / "input_receipt.json")
    tables, blocks = [], []
    for name, hashes in sorted(receipt["blocks"].items()):
        feature = train.OUT / "train_inputs" / name
        recovered = train.OUT / "recovery_inputs" / name
        if sha256(feature) != hashes["features"] or sha256(recovered) != hashes["recovery"]:
            raise ValueError("Registered Train inputs changed")
        table = pd.read_csv(feature.with_suffix(".csv"))
        tables.append(table)
        with np.load(feature, allow_pickle=False) as raw, np.load(recovered, allow_pickle=False) as bank:
            if (not np.array_equal(table.instance_id, bank["instance"]) or
                    not np.array_equal(table.anchor, bank["anchor"])):
                raise ValueError("Recorded and recovery anchors differ")
            block = {key: raw[key] for key in raw.files}
            block.update({key: bank[key] for key in ("proposals", "proposal_valid", "physical")})
            block["max_preview_curvature_per_m"] = bank["curvature"]
        blocks.append(block)
    table = pd.concat(tables, ignore_index=True)
    roster = pd.read_csv(train.OUT / "training_examples.csv")
    if (sha256(train.OUT / "training_examples.csv") != receipt["index_sha256"] or len(table) != receipt["anchors"]
            or not table[["instance_id", "anchor"]].equals(roster[["instance_id", "anchor"]])):
        raise ValueError("Train bank is out of order or has incomplete coverage")
    inputs = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    return table.assign(max_preview_curvature_per_m=inputs.pop("max_preview_curvature_per_m")), inputs


def load_executed(folder, name, receipt):
    table, path = folder / f"{name}_anchors.csv", folder / f"{name}_inputs.npz"
    if sha256(table) != receipt["index_sha256"] or sha256(path) != receipt["inputs_sha256"]:
        raise ValueError("Closed-loop supervision changed after qualification")
    index = pd.read_csv(table)
    with np.load(path, allow_pickle=False) as raw:
        arrays = dict(raw)
    if len(index) != receipt["anchors"] or any(len(value) != len(index) for value in arrays.values()):
        raise ValueError("Executed labels differ from the causal observation index")
    return index, arrays


def retention_schedule(table, ego, count, seed, updates, neighbors=None):
    """Balance maneuvers and low speeds, rotating slots that cannot divide evenly."""
    rng = np.random.default_rng(seed)
    low = np.linalg.norm(ego[:, :2], axis=1) < LOW_SPEED
    front_occ = None
    if neighbors is not None:
        last = neighbors[:, :, -1, :]
        front_occ = ((last[:, :, 8] != 0) & (last[:, :, 0] > .5) & (last[:, :, 0] < 15.)
                     & (np.abs(last[:, :, 1]) < 2.5)).any(axis=1)
    tasks = len(train.TASKS)
    steps = np.arange(updates)
    widths = count // tasks + ((np.arange(tasks)[None, :] - steps[:, None]) % tasks < count % tasks)
    stops = widths.cumsum(axis=1)
    starts = stops - widths
    phase = (2 - steps % 3)[:, None]
    low_counts = (stops + phase) // 3 - (starts + phase) // 3
    order = np.empty((updates, count), dtype=np.int64)
    for k, task in enumerate(train.TASKS):
        group = table.loc[table.task.eq(task)]
        weights = np.ones(len(group))
        if "max_preview_curvature_per_m" in group:
            size = group.groupby("site_id").site_id.transform("size").to_numpy()
            weights = (size / size.max()) ** -.5
            weights *= 1 + .8 * np.clip(group.max_preview_curvature_per_m.to_numpy() / .22, 0, 1)
            weights *= np.where(group.site_id.to_numpy() == 3, 1.4, 1.)
            if front_occ is not None:
                weights *= np.where(front_occ[group.index], TRAIN_FRONT_OCCUPIED_WEIGHT, 1.)
        mask = low[group.index]
        low_count = low_counts[:, k]
        for is_low, buckets in ((True, low_count), (False, widths[:, k] - low_count)):
            indices = group.index[mask == is_low]
            probabilities = weights[mask == is_low]
            if not len(indices):
                raise ValueError(f"Retention has an empty speed stratum for {task}")
            samples = rng.choice(indices, size=buckets.sum(), p=probabilities / probabilities.sum())
            first = 0
            for step, n in enumerate(buckets):
                start = starts[step, k] + (0 if is_low else low_count[step])
                order[step, start:start + n] = samples[first:first + n]
                first += n
    return order


def causal_tail(table, arrays, sectors=None):
    last = arrays["neighbors"][:, :, -1, :]
    visible = (last[:, :, 8] != 0).any(axis=1)
    contact = table.collision.to_numpy()
    criterion = "any(neighbors[:, :, -1, 8] != 0)"
    rear_stats = None
    if sectors is None:
        eligible = ~contact | visible
    else:
        sector = table.instance_id.map(sectors)
        vis = last[:, :, 8] != 0
        x, y, vx = last[:, :, 0], last[:, :, 1], last[:, :, 4]
        ego_vx = arrays["ego"][:, 0:1]
        rear_threat = (vis & (x < -.5) & (x > -35.) & (np.abs(y) < 5.) & ((vx - ego_vx) > 0.)).any(axis=1)
        front_clear = ~(vis & (x > .5) & (x < 12.) & (np.abs(y) < 2.2)).any(axis=1)
        is_rear = contact & sector.eq("rear").to_numpy()
        eligible = ~contact | np.where(is_rear, rear_threat & front_clear, visible)
        criterion = "any(neighbors[:, :, -1, 8] != 0); rear additionally requires closing rear-corridor actor and front>=12m"
        rear_stats = dict(before_cases=int(table.loc[is_rear, "instance_id"].nunique()),
                          before_anchors=int(is_rear.sum()),
                          after_cases=int(table.loc[is_rear & eligible, "instance_id"].nunique()),
                          after_anchors=int((is_rear & eligible).sum()))
    kept = table.loc[eligible].copy().reset_index(drop=True)
    onset = table.groupby("instance_id").frame.min()
    kept["onset"] = kept.instance_id.map(onset)
    counts = lambda rows: dict(cases=rows.instance_id.nunique(), anchors=len(rows),
                               directions=rows.family.value_counts().to_dict())
    before, after = counts(table[contact]), counts(kept[kept.collision])
    ledger = dict(criterion=criterion, before=before, after=after,
                  excluded_cases=before["cases"] - after["cases"], excluded_anchors=int((~eligible).sum()),
                  road_anchors=int((~contact).sum()))
    if rear_stats is not None:
        ledger["rear_causal_filter"] = rear_stats
    return kept, {key: value[eligible] for key, value in arrays.items()}, ledger


def sector_consistent_tail(table, arrays, sectors):
    """Keep one verified response family per visible collision case."""
    contact = table.loc[table.collision]
    sector = contact.instance_id.map(sectors)
    preferred = sector.map({"front": "yield", "side": "yield", "rear": "clear"})
    if preferred.isna().any() or not contact.family.isin(("yield", "clear")).all():
        raise ValueError("A visible collision anchor lacks a verified sector or response family")
    matches = contact.family.eq(preferred)
    has_preferred = matches.groupby(contact.instance_id).transform("any")
    keep = np.ones(len(table), dtype=bool)
    keep[table.collision.to_numpy()] = (~has_preferred | matches).to_numpy()
    retained = table.loc[keep].copy().reset_index(drop=True)
    ledger = {}
    for name in ("front", "rear", "side"):
        before = contact.loc[sector.eq(name)]
        after = retained.loc[retained.collision & retained.instance_id.isin(before.instance_id)]
        if set(before.instance_id) != set(after.instance_id) or not after.groupby("instance_id").family.nunique().eq(1).all():
            raise ValueError(f"Sector alignment lost a case or retained competing responses in {name}")
        ledger[name] = dict(cases=after.instance_id.nunique(), before=before.family.value_counts().to_dict(),
                            after=after.family.value_counts().to_dict(),
                            removed_anchors=len(before) - len(after))
    return retained, {key: value[keep] for key, value in arrays.items()}, ledger


def verified_sectors():
    ledgers = [pd.read_csv(path, usecols=["instance_id", "qualified", "collision_sector"])
               for path in sorted(search.ROOT.glob("adaptive_*/outcomes.csv"))]
    qualified = pd.concat(ledgers, ignore_index=True).query("qualified == True")
    return qualified.drop_duplicates("instance_id").set_index("instance_id").collision_sector


def tail_schedule(table, arrays, sectors, seed, updates):
    rng = np.random.default_rng(seed)
    if not table.instance_id.isin(sectors.index).all():
        raise ValueError("Tail supervision lacks its verified contact or road-geometry evidence")
    contact = table.collision
    road = ~contact & (arrays["physical"][:, -1, 3] >= ROAD_SPEED_FLOOR)
    mild = table.preferred_acceleration_mps2.ge(MILD_ACCELERATION)
    sector = table.instance_id.map(sectors)
    strata = dict(mild=road & mild, corner=road & ~mild,
                  rear=contact & sector.eq("rear"), front=contact & sector.eq("front"),
                  side=contact & sector.eq("side"))
    if not (strata["rear"] | strata["front"] | strata["side"]).equals(contact):
        raise ValueError("A visible collision anchor lacks a verified contact sector")
    cases = {name: [group.index.to_numpy() for _, group in table.loc[mask].groupby("instance_id")]
             for name, mask in strata.items()}
    at_onset = table.frame.eq(table.onset).to_numpy()
    if not all(cases.values()):
        raise ValueError("Tail correction has an empty contact or road stratum")
    draws = np.empty((updates, BATCH[-1]), dtype=np.int64)
    for row in draws:
        slot = 0
        for group, count in zip(cases.values(), TAIL_SLOTS, strict=True):
            for j in rng.integers(len(group), size=count):
                candidates = group[j]
                onset = candidates[at_onset[candidates]]
                row[slot] = rng.choice(onset if slot % 4 != 3 and len(onset) else candidates)
                slot += 1
    ledger = {name: dict(anchors=int(mask.sum()), cases=len(cases[name]),
                         draws=int(mask.to_numpy()[draws].sum())) for name, mask in strata.items()}
    ledger["excluded_stopped_road_anchors"] = int((~contact & ~road).sum())
    return draws, ledger


def executed_loss(plan, batch, assets, *, per_anchor=False):
    """Align all five applied commands and successor states at the 25 Hz clock."""
    ego = batch["ego"]
    speed = ego[:, :2].norm(dim=-1)
    commands = flow_commands(plan, speed, ego[:, 4], ego[:, 6:8], ego[:, 10], assets.control, assets.speed_limit)
    scales = plan.new_tensor([2., .25])
    command = F.smooth_l1_loss(commands / scales, batch["commands"] / scales, beta=.35, reduction="none").mean((1, 2))
    position = plan.new_zeros((len(plan), 2))
    yaw = torch.zeros_like(speed)
    states = []
    for action in commands.unbind(1):
        position, yaw, speed = advance(position, yaw, speed, *action.unbind(-1), ego[:, 6], assets.speed_limit)
        states.append(torch.column_stack((position, yaw, speed)))
    scales = plan.new_tensor([.1, .05, .05, .4])
    successors = F.smooth_l1_loss(torch.stack(states, 1) / scales, batch["physical"] / scales,
                                  beta=.35, reduction="none").mean((1, 2))
    target = batch["target"]
    heading, displacement = target[..., 2], plan[:, :15, :2] - target[..., :2]
    c, s = heading.cos(), heading.sin()
    along = displacement[..., 0] * c + displacement[..., 1] * s
    lateral = -displacement[..., 0] * s + displacement[..., 1] * c
    angle = 1. - plan[:, :15, 2] * c - plan[:, :15, 3] * s
    anchor = (.6 * F.smooth_l1_loss(along, torch.zeros_like(along), beta=.5, reduction="none")
              + 1.5 * F.smooth_l1_loss(lateral, torch.zeros_like(lateral), beta=.2, reduction="none") + angle)
    valid = batch["valid"]
    if per_anchor:
        return command + .5 * successors + .5 * (anchor * valid).sum(1) / valid.sum(1).clamp_min(1)
    return command.mean() + .5 * successors.mean() + .5 * masked_mean(anchor, valid)


def gradient(value, parameters, *, retain_graph=False):
    grads = torch.autograd.grad(value, parameters, retain_graph=retain_graph)
    return torch.cat([grad.detach().reshape(-1) for grad in grads])


def predictions(network, batch, **options):
    return network(*(batch[key] for key in model.FIELDS), **options)


def frozen_plans(base, arrays):
    with torch.no_grad():
        chunks = (predictions(base, {key: arrays[key][start:start + 128] for key in model.FIELDS})
                  [:, :BASE_ANCHOR_FRAMES].clone() for start in range(0, len(arrays["ego"]), 128))
        return torch.cat(list(chunks))


def base_anchor(plan, reference):
    scale = plan.new_tensor(BASE_ANCHOR_SCALE)
    residual = (plan[:, :BASE_ANCHOR_FRAMES] - reference) / scale
    return F.smooth_l1_loss(residual, torch.zeros_like(residual))


def parameter_groups(network):
    repair = network.conditional_repair
    return dict(shared=tuple(p for p in network.base.parameters() if p.requires_grad),
                experts=tuple(p for name in conditional.EXPERT_NAMES for p in getattr(repair, name).parameters()),
                router=tuple(repair.router.parameters()))


def assign_gradient(parameters, value):
    for parameter, part in zip(parameters, value.split([p.numel() for p in parameters]), strict=True):
        parameter.grad = part.reshape_as(parameter)


def neutral_loss(factual_logits, natural_logits, tail_safe_logits, active):
    natural_mean = -natural_logits.log_softmax(-1)[:, 0].mean()
    tail_safe_mean = -tail_safe_logits.log_softmax(-1)[:, 0].mean()
    unperturbed = ~active
    if unperturbed.any():
        factual = -factual_logits.log_softmax(-1)[:, 0]
        factual_mean = factual.masked_fill(active, 0.).sum() / unperturbed.sum()
        return (factual_mean + natural_mean + tail_safe_mean) / 3.
    return .5 * (natural_mean + tail_safe_mean)


def quiet_loss(factual, natural, tail_safe, active):
    return torch.cat((factual[~active], natural, tail_safe), dim=0).square().mean()


def repair_update(network, groups, optimizer, factual, natural, tail_safe, tail, active, assets, settings):
    shared, experts, router = (groups[name] for name in ("shared", "experts", "router"))
    main = shared + experts
    parameters = main + router
    shared_size = sum(p.numel() for p in shared)
    main_size = sum(p.numel() for p in main)
    factual_plan, factual_logits, factual_delta = predictions(network, factual, return_logits=True, return_residuals=True)
    natural_plan, natural_logits, natural_delta = predictions(network, natural, return_logits=True, return_residuals=True)
    safe_plan, safe_logits, safe_delta = predictions(network, tail_safe, return_logits=True, return_residuals=True)
    raw = train.costs(factual_plan, factual, active, assets)
    supervised = sum(weight * term.mean() for weight, term in zip(train.WEIGHTS.values(), raw, strict=True))
    retained = executed_loss(natural_plan, natural, assets)
    retained_tail = executed_loss(safe_plan, tail_safe, assets)
    train_anchor = base_anchor(factual_plan, factual["base_plan"])
    keep_anchor = base_anchor(natural_plan, natural["base_plan"])
    safe_anchor = base_anchor(safe_plan, tail_safe["base_plan"])
    soft = settings.anchor_weight * (train_anchor + .5 * (keep_anchor + safe_anchor))
    soft_gradient = gradient(soft, main, retain_graph=True)
    quiet = quiet_loss(factual_delta, natural_delta, safe_delta, active)
    quiet_gradient = settings.quiet_weight * gradient(quiet, experts, retain_graph=True)
    grad_train = gradient(supervised, parameters, retain_graph=True)
    grad_natural = gradient(retained, parameters, retain_graph=True)
    grad_tail_safe = gradient(retained_tail, parameters, retain_graph=True)
    retention_gradients = (grad_train, grad_natural, grad_tail_safe)
    update = grad_train[:main_size] + .5 * (grad_natural[:main_size] + grad_tail_safe[:main_size]) + soft_gradient
    update[shared_size:] += quiet_gradient
    route_loss = neutral_loss(factual_logits, natural_logits, safe_logits, active)
    correction, route_scale = 0., 0.
    if tail is not None:
        batch, weights, owner = tail
        plan, logits = predictions(network, batch, owner=owner, return_logits=True)
        loss = (weights * executed_loss(plan, batch, assets, per_anchor=True)).mean()
        execution = settings.tail_weight * gradient(loss, experts + router, retain_graph=True)
        update[shared_size:] += execution[:main_size - shared_size]
        route_loss = settings.neutral_weight * route_loss + (1. - settings.neutral_weight) * F.cross_entropy(logits, owner)
        route = gradient(route_loss, router)
        execution_route = execution[main_size - shared_size:]
        scale = (EXECUTION_ROUTER_CAP * route.norm() / execution_route.norm().clamp_min(1.e-12)).clamp_max(1.)
        route = route + scale * execution_route
        route_scale = float(scale)
        correction = float(loss.detach())
    else:
        route = gradient(route_loss, router)
    before = torch.cat([p.detach().reshape(-1) for p in parameters])
    assign_gradient(parameters, torch.cat((update, route)))
    norm = torch.nn.utils.clip_grad_norm_(shared, 2., error_if_nonfinite=True)
    optimizer.step()
    splits = (0, shared_size, main_size, len(before))
    projections = [constrain_step(group, before[start:stop], [grad[start:stop] for grad in retention_gradients])
                   for group, start, stop in zip((shared, experts, router), splits[:-1], splits[1:], strict=True)]
    return dict(train_loss=float(supervised.detach()), keep_loss=float(retained.detach()), tail_loss=correction,
                tail_safe_loss=float(retained_tail.detach()), quiet_loss=float(quiet.detach()),
                train_base_anchor=float(train_anchor.detach()), keep_base_anchor=float(keep_anchor.detach()),
                tail_safe_base_anchor=float(safe_anchor.detach()),
                router_loss=float(route_loss.detach()), execution_router_scale=route_scale,
                shared_gradient_norm=float(norm),
                max_retention_dot=max(dot for projection in projections for dot in projection["actual_normalized_dots"]))


def train_arm(arm, directory, seed, protocol, bank, order, tail_labels, assets, device, frozen, settings):
    folder = directory / arm
    folder.mkdir(exist_ok=True, parents=True)
    results = folder / "weights.json"
    digest = sha256(protocol)
    torch.manual_seed(seed)
    network = conditional.ConditionalVectorTransformer.from_base(frozen).train()
    names = [name for name, p in network.named_parameters() if p.requires_grad]
    if data.read(protocol)["trainable_parameters"] != names:
        raise ValueError("Repair arms must use the same trainable layers")
    if results.is_file():
        receipt = data.read(results)
        if (receipt["protocol_sha256"] != digest or receipt["trainable_parameters"] != names
                or receipt["loss_sha256"] != sha256(folder / "training.csv")
                or any(sha256(folder / name) != value for name, value in receipt["checkpoints"].items())):
            raise ValueError("Repair checkpoint ancestry changed")
        return
    groups = parameter_groups(network)
    optimizer = torch.optim.AdamW([
        dict(params=groups["shared"], lr=SHARED_LR),
        dict(params=groups["experts"], lr=settings.expert_lr, weight_decay=EXPERT_DECAY),
        dict(params=groups["router"], lr=ROUTER_LR, weight_decay=ROUTER_DECAY),
    ], weight_decay=0., fused=device.startswith("cuda"))
    total = STEPS[-1]

    def expert_schedule(step):
        return min(1., (step + 1) / 20.) * (.15 + .425 * (1. + np.cos(np.pi * step / total)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda _: 1., expert_schedule, lambda _: 1.])
    rng = torch.Generator(device=device)
    resume = folder / ".resume.pth"
    history, marks = [], {}
    parameters = network.state_dict()
    ema = {name: parameters[name].clone() for name in names}
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol_sha256"] != digest:
            raise ValueError("Repair training resume changed")
        network.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        for name in names:
            ema[name].copy_(state["ema_state_dict"][name])
        history, marks = state["history"], state["checkpoints"]
        if any(sha256(folder / name) != value for name, value in marks.items()):
            raise ValueError("A repair candidate differs from its continuation receipt")
    for step in range(len(history), total):
        factual, natural, tail_safe = (
            {key: value[order[name][step]] for key, value in bank[name].items()} for name in RETENTION_NAMES
        )
        tail = None
        if arm == ARMS[2]:
            indices = order["tail"][step]
            tail = ({key: value[indices] for key, value in bank["tail"].items()},
                    *(label[indices] for label in tail_labels))
        rng.manual_seed(named_stream(seed, "inD_VectorPlanner_perturb", step))
        active = recovery.perturb(factual, rng)
        with torch.no_grad():
            factual["base_plan"] = predictions(frozen, factual)[:, :BASE_ANCHOR_FRAMES]
        losses = repair_update(network, groups, optimizer, factual, natural, tail_safe, tail, active, assets, settings)
        scheduler.step()
        for name, average in ema.items():
            average.lerp_(parameters[name], 1. - EMA_DECAY)
        history.append(dict(update=step + 1, **losses, perturbations=int(active.sum())))
        if step + 1 in STEPS:
            target = folder / f"weights_{step + 1}.pth"
            state_dict = {name: ema.get(name, value).cpu() for name, value in parameters.items()}
            train.atomic_save(dict(architecture=conditional.ARCHITECTURE, state_dict=state_dict), target)
            restored = conditional.load_policy("cpu", target).network.state_dict()
            if any(not torch.equal(v, restored[k]) for k, v in state_dict.items()):
                raise ValueError("Repaired model did not strictly reload")
            marks[target.name] = sha256(target)
        if (step + 1) % 25 == 0 or step + 1 in STEPS:
            train.atomic_save(dict(protocol_sha256=digest, state_dict=parameters, ema_state_dict=ema, optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(), history=history, checkpoints=marks), resume)
            print(seed, arm, history[-1], flush=True)
    losses = folder / "training.csv"
    pd.DataFrame(history).to_csv(losses, index=False)
    atomic_json(results, dict(protocol_sha256=digest, arm=arm, architecture=conditional.ARCHITECTURE,
                              trainable_parameters=names, checkpoints=marks, loss_sha256=sha256(losses)))
    resume.unlink()


def run(seed, device, settings=None):
    if settings is None:
        settings = Settings()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    base = search.frozen_base()
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    tail_receipt = materials.MATERIALS / "tail.json"
    keep_receipt = materials.KEEP / "materials.json"
    safe_receipt = materials.TAIL_KEEP / "materials.json"
    tail_record = data.read(tail_receipt)
    if tail_record.get("geometry_accelerations") != list(search.GEOMETRY_ACCEL) or tail_record["geometry_replay_fallbacks"]:
        raise ValueError("Repair requires the refreshed, verified road-only demonstration bank")
    sectors = verified_sectors()
    tail_index, tail = load_executed(materials.MATERIALS, "tail", tail_record)
    tail_index, tail, filter_ledger = causal_tail(tail_index, tail, sectors)
    if tail_record["cases"] != 500 or filter_ledger["after"]["cases"] == 0:
        raise ValueError("Expected 500 verified cases and visible collision supervision")
    natural_index, natural = load_executed(materials.KEEP, "natural", data.read(keep_receipt))
    safe_record = data.read(safe_receipt)
    safe_inputs = safe_record["inputs"]
    if (safe_record["admitted_panels"] != panels.KEEP_SIZE or safe_record["excluded_identity_overlap"]
            or safe_record["fallbacks"] or safe_inputs["base_sha256"] != sha256(base)
            or safe_inputs["panel_sha256"] != sha256(materials.TAIL_KEEP / "panel.json")
            or safe_inputs["world_sha256"] != sha256(panels.WORLD_FREEZE)
            or safe_record["outcomes_sha256"] != sha256(materials.TAIL_KEEP / "base_outcomes.csv")):
        raise ValueError("Repair requires the isolated Tail-Safe bank executed by frozen Base")
    safe_index, tail_safe = load_executed(materials.TAIL_KEEP, "tail_safe", safe_record)
    train_index, factual = load_train()
    tail_index, tail, sector_ledger = sector_consistent_tail(tail_index, tail, sectors)
    draws, strata = tail_schedule(tail_index, tail, sectors, named_stream(seed, "tail"), STEPS[-1])
    weights = np.where(tail_index.collision, COLLISION_WEIGHT, 1.).astype(np.float32)
    owners = np.where(tail_index.collision, np.where(tail_index.instance_id.map(sectors).eq("rear"), 2, 1), 3)
    retention = zip(RETENTION_NAMES, (train_index, natural_index, safe_index), (factual, natural, tail_safe),
                    BATCH[:-1], strict=True)
    banks, orders = {}, {}
    retention_counts = {}
    for name, index, arrays, size in retention:
        nbr = arrays["neighbors"] if name == "recorded" else None
        order = retention_schedule(index, arrays["ego"], size, named_stream(seed, name), STEPS[-1], neighbors=nbr)
        banks[name], orders[name] = arrays, order
        low = np.linalg.norm(arrays["ego"][:, :2], axis=1) < LOW_SPEED
        retention_counts[name] = dict(available_low_speed=int(low.sum()), sampled_low_speed=int(low[order].sum()),
                                      sampled_total=int(order.size))
    banks["tail"], orders["tail"] = tail, draws
    directory = panels.REPAIR / str(seed)
    protocol = directory / "protocol.json"
    frozen = model.VectorPolicy(device, base).network.requires_grad_(False)
    prototype = conditional.ConditionalVectorTransformer.from_base(frozen)
    names = [name for name, p in prototype.named_parameters() if p.requires_grad]
    counts = {name: sum(p.numel() for p in group) for name, group in parameter_groups(prototype).items()}
    del prototype
    settings_protocol = dict(dataset="inD", model="vector_planner", seed=seed, device=device,
                               base_sha256=sha256(base), world_sha256=sha256(panels.WORLD_FREEZE),
                               tail_bank_sha256=sha256(tail_receipt), keep_bank_sha256=sha256(keep_receipt),
                               tail_keep_bank_sha256=sha256(safe_receipt),
                               train_bank_sha256=sha256(train.OUT / "input_receipt.json"),
                               dev_panel_sha256=sha256(panels.REPAIR / "development/panel.json"),
                               batches=list(BATCH), checkpoints=list(STEPS), architecture=conditional.ARCHITECTURE,
                               learning_rate=SHARED_LR, expert_lr=settings.expert_lr, router_lr=ROUTER_LR,
                               neutral_weight=settings.neutral_weight, ema_decay=EMA_DECAY,
                               quiet_weight=settings.quiet_weight, execution_router_cap=EXECUTION_ROUTER_CAP,
                               expert_channels=conditional.EXPERT_CHANNELS,
                               expert_limits=dict(brake=conditional.BRAKE_LIMIT, pace=conditional.PACE_LIMIT,
                                                  road=list(conditional.ROAD_LIMIT)),
                               router_sector_features=conditional.SECTOR_FEATURES,
                               neutral_balance="equal_three_way_train_natural_tail_safe",
                               train_front_occupied_weight=TRAIN_FRONT_OCCUPIED_WEIGHT,
                               expert_schedule="20-step warmup, cosine to 0.15x", optimizer="AdamW; shared clip 2.0",
                               optimizer_weight_decay=dict(shared=0., experts=EXPERT_DECAY, router=ROUTER_DECAY),
                               keep_projection="constrain_step per group on Train, Natural-Keep and Tail-Safe-Keep gradients",
                               router_supervision="neutral: equal weight Tail-Safe and unperturbed Train plus Natural-Keep; Tail-Fail by owner",
                               tail_gradients="owner-only experts and learned router; zero shared gradient",
                               base_output_anchor=dict(arms=list(ARMS[1:]), datasets=["train", "keep", "tail_safe"], frames=BASE_ANCHOR_FRAMES,
                                                       weight_per_batch=settings.anchor_weight, scale=list(BASE_ANCHOR_SCALE),
                                                       dataset_weights=dict(train=1., keep=.5, tail_safe=.5),
                                                       loss="smooth_l1", gradient_through_base=False, included_in_projection_constraints=False,
                                                       train_input="same perturbed observation as the student"),
                               trainable_parameters=names, trainable_parameter_counts=counts, shared_inference_shield=False,
                               tail_loss_weight=settings.tail_weight, collision_case_weight=COLLISION_WEIGHT,
                               retention_sampling=dict(low_speed_mps=LOW_SPEED, ratio=1/3, **retention_counts),
                               tail_balance=dict(collision_ratio=.5, rear_slots=TAIL_SLOTS[2],
                                                 slots=dict(zip(("mild", "corner", "rear", "front", "side"), TAIL_SLOTS, strict=True)),
                                                 mild_acceleration_floor_mps2=MILD_ACCELERATION,
                                                 road_terminal_speed_floor_mps=ROAD_SPEED_FLOOR, draws=strata,
                                                 original_onset_preference=.75),
                               causal_collision_filter=filter_ledger,
                               execution_alignment="all five executed 25 Hz commands and successor states; full longitudinal and lateral loss",
                               tail_directions=dict(rule="yield for front and side, clear for rear; retain sole verified family",
                                                    sectors=sector_ledger),
                               batch_schedule_sha256=[hashlib.sha256(o.tobytes()).hexdigest() for o in orders.values()],
                               runtime_sha256={"training": sha256(__file__),
                                               "conditional": sha256(conditional.__file__),
                                               "projection": sha256(constrain_step.__code__.co_filename)})
    atomic_json(protocol, recorded_protocol(protocol, settings_protocol, dataset="inD", source_files={"training": __file__}))
    bank = {name: {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
            for name, arrays in banks.items()}
    for name in ("natural", "tail_safe"):
        bank[name]["base_plan"] = frozen_plans(frozen, bank[name])
    order = {name: torch.as_tensor(value, device=device) for name, value in orders.items()}
    tail_labels = tuple(torch.as_tensor(label, device=device) for label in (weights, owners))
    for arm in ARMS[1:]:
        train_arm(arm, directory, seed, protocol, bank, order, tail_labels, assets, device, frozen, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEED)
    parser.add_argument("--device", default="cuda")
    defaults = Settings()
    parser.add_argument("--expert-lr", type=float, default=defaults.expert_lr)
    parser.add_argument("--neutral-weight", type=float, default=defaults.neutral_weight)
    parser.add_argument("--anchor-weight", type=float, default=defaults.anchor_weight)
    parser.add_argument("--tail-weight", type=float, default=defaults.tail_weight)
    parser.add_argument("--quiet-weight", type=float, default=defaults.quiet_weight)
    args = parser.parse_args()
    with locked(panels.REPAIR / f".{args.seed}.lock"):
        run(args.seed, args.device, Settings(args.expert_lr, args.neutral_weight, args.anchor_weight,
                                            args.tail_weight, args.quiet_weight))
