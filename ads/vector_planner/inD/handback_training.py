"""Use the released inD retention draws with one verified plan per correction."""

import hashlib
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common import handback_fit as fit
from ads.common import handback_plan as plan
from ads.comparison.protocol import SEED, sha256
from ads.vector_planner.inD import repair as train

BATCH = train.BATCH[-1]
UPDATES = 250
PROTOCOL = train.panels.REPAIR / str(SEED) / "protocol.json"


def retention(audit=None):
    config = train.data.read(PROTOCOL)
    base = train.search.frozen_base()
    assert config["base_sha256"] == sha256(base)
    assert config["world_sha256"] == sha256(train.panels.WORLD_FREEZE)
    assert config["train_bank_sha256"] == sha256(train.train.OUT / "input_receipt.json")
    frozen = train.model.VectorPolicy("cuda", base).network.requires_grad_(False)
    bank, order = {}, {}
    sources = [
        ("natural", train.materials.KEEP, "keep_bank_sha256"),
        ("tail_safe", train.materials.TAIL_KEEP, "tail_keep_bank_sha256"),
    ]
    streams = [train.load_train()]
    for name, folder, key in sources:
        source = folder / "materials.json"
        # Relocated receipts have different hashes. Verify the bank, index,
        # outcomes, original identities and all three schedules separately.
        record = train.data.read(source)
        panel = train.data.read(folder / "panel.json")
        assert panel["references_sha256"] == sha256(folder / "references.npz")
        assert record["outcomes_sha256"] == sha256(folder / "base_outcomes.csv")
        assert record["inputs"]["base_sha256"] == config["base_sha256"]
        assert record["inputs"]["world_sha256"] == config["world_sha256"]
        index, arrays = train.load_executed(folder, name, record)
        outcomes = pd.read_csv(folder / "base_outcomes.csv", dtype={"instance_id": str})
        prior = "natural" if name == "natural" else "tail"
        keys = ["instance_id", "root_sha256", "exogenous_sha256"]
        assert (
            len(
                outcomes.merge(
                    pd.DataFrame(panel["panels"][prior]), on=keys, validate="1:1"
                )
            )
            == len(outcomes)
            == 640
        )
        assert set(index.instance_id) <= set(outcomes[~outcomes.violation].instance_id)
        if audit is not None:
            audit.append(
                {
                    "bank": name,
                    "original_receipt": config[key],
                    "receipt": sha256(source),
                    "original_panel": record["inputs"]["panel_sha256"],
                    "panel": sha256(folder / "panel.json"),
                    "features": record["inputs_sha256"],
                    "index": record["index_sha256"],
                    "anchors": len(index),
                }
            )
        streams.append((index, arrays))
    for i, (name, (index, arrays)) in enumerate(
        zip(train.RETENTION_NAMES, streams, strict=True)
    ):
        ids = train.retention_schedule(
            index,
            arrays["ego"],
            train.BATCH[i],
            train.named_stream(SEED, name),
            train.STEPS[-1],
            neighbors=arrays["neighbors"] if i == 0 else None,
        )
        assert (
            config["batch_schedule_sha256"][i]
            == hashlib.sha256(ids.tobytes()).hexdigest()
        )
        bank[name] = {k: torch.as_tensor(v, device="cuda") for k, v in arrays.items()}
        order[name] = torch.as_tensor(ids, device="cuda")
        if i:
            bank[name]["base_plan"] = train.frozen_plans(frozen, bank[name])
    return bank, order, frozen


def update(net, groups, optimizer, keep, active, samples, assets):
    assigned = [3 if s["road"] else s["owner"] for s in samples[:BATCH]]
    assigned.extend([0] * (len(samples) - BATCH))
    owner = torch.tensor(assigned, device="cuda")
    inputs = [train.model.inputs(s) for s in samples]
    vectors = {
        k: torch.as_tensor(np.stack([s[k] for s in inputs]), device="cuda")
        for k in train.model.FIELDS
    }
    weights = torch.where(owner == 0, 0.25, 1.0) * len(samples) / BATCH
    original = train.executed_loss

    def objective(poses, batch, world, *, per_anchor=False):
        if batch is vectors:
            assert per_anchor
            return plan.cost(poses, samples, world)
        return original(poses, batch, world, per_anchor=per_anchor)

    with patch.object(train, "executed_loss", objective):
        return train.repair_update(
            net,
            groups,
            optimizer,
            *keep,
            (vectors, weights, owner),
            active,
            assets,
            train.Settings(),
        )


def train_arm(dest, pool, assets, retained):
    if dest is not None:
        if fit.complete(dest):
            return
        dest.mkdir(parents=True, exist_ok=True)
    bank, order, frozen = retained
    torch.manual_seed(SEED)
    net = train.conditional.ConditionalVectorTransformer.from_base(frozen).train()
    names = [name for name, p in net.named_parameters() if p.requires_grad]
    assert names == train.data.read(PROTOCOL)["trainable_parameters"]
    groups = train.parameter_groups(net)
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["shared"], "lr": train.SHARED_LR},
            {
                "params": groups["experts"],
                "lr": train.Settings().expert_lr,
                "weight_decay": train.EXPERT_DECAY,
            },
            {
                "params": groups["router"],
                "lr": train.ROUTER_LR,
                "weight_decay": train.ROUTER_DECAY,
            },
        ],
        weight_decay=0.0,
        fused=True,
    )

    def schedule(step):
        return min(1.0, (step + 1) / 20.0) * (
            0.15 + 0.425 * (1 + np.cos(np.pi * step / train.STEPS[-1]))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda _: 1.0, schedule, lambda _: 1.0]
    )
    rng = torch.Generator(device="cuda")
    params = net.state_dict()
    ema = {k: params[k].clone() for k in names}
    stream = list(fit.draws(pool, BATCH, UPDATES)) if pool is not None else []
    log = []
    start = perf_counter()
    for i in range(UPDATES):
        keep = [
            {k: v[order[name][i]] for k, v in bank[name].items()}
            for name in train.RETENTION_NAMES
        ]
        rng.manual_seed(train.named_stream(SEED, "inD_VectorPlanner_perturb", i))
        active = train.recovery.perturb(keep[0], rng)
        with torch.no_grad():
            keep[0]["base_plan"] = train.predictions(frozen, keep[0])[
                :, : train.BASE_ANCHOR_FRAMES
            ]
        if pool is None:
            losses = train.repair_update(
                net, groups, optimizer, *keep, None, active, assets, train.Settings()
            )
        else:
            samples = fit.sample(pool, stream[i * BATCH : (i + 1) * BATCH])
            losses = update(net, groups, optimizer, keep, active, samples, assets)
        scheduler.step()
        for name, average in ema.items():
            average.lerp_(params[name], 1.0 - train.EMA_DECAY)
        log.append({"update": i + 1, "seconds": perf_counter() - start, **losses})
    state = {k: ema.get(k, v) for k, v in params.items()}
    if dest is None:
        original = PROTOCOL.parent / train.ARMS[1] / f"weights_{UPDATES}.pth"
        reference = torch.load(original, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        return max(
            float((v.cpu() - reference[k]).abs().max()) for k, v in state.items()
        )
    fit.save(dest, state, stream, log)


def policy(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return train.conditional.ConditionalVectorPolicy("cuda", {"state_dict": state})


def audit_keep():
    """Compare all recorded keep losses and weights against the released run."""
    torch.set_num_threads(1)
    obs = train.data.Observations("inD", train.data.WORLD)
    assets = train.world_assets(obs)
    rows = []
    retained = retention(rows)
    history = []
    original = train.repair_update

    def measured(*args, **kwargs):
        result = original(*args, **kwargs)
        history.append({**result, "perturbations": int(args[7].sum())})
        return result

    with patch.object(train, "repair_update", measured):
        delta = train_arm(None, None, assets, retained)
    old = pd.read_csv(
        PROTOCOL.parent / train.ARMS[1] / "training.csv", float_precision="round_trip"
    ).head(UPDATES)
    current = pd.DataFrame(history)
    difference = (current - old[current.columns]).abs()
    assert difference.perturbations.eq(0).all()
    difference.insert(0, "update", old["update"])
    difference.to_csv(PROTOCOL.parents[2] / "handback_reproduction.csv", index=False)
    pd.DataFrame(rows).assign(max_weight_difference=delta, updates=UPDATES).to_csv(
        PROTOCOL.parents[2] / "handback_retention.csv", index=False
    )
    print(delta, difference[difference.drop(columns="update").max(axis=1) > 0].head(2))


if __name__ == "__main__":
    audit_keep()
