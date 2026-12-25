"""Pure-weight corrections on reached observations with frozen keep draws."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ads.carl import repair_objective, repair_samples
from ads.carl.exiD import handback as native
from ads.carl.exiD import handback_pool as pilot
from ads.carl.exiD import highway_training as train
from ads.carl.exiD.handback_inputs import OUT, search
from ads.carl.exiD.highway_materials import reached
from ads.carl.repair_protocol import native_manifest
from ads.common import handback
from ads.common.constraints import constrain_step, flatten_gradients
from ads.common.control import CARL_MAX_STEERING
from ads.common.curved_execution_loss import constrain
from ads.common.new_ads_admission import ACCEL_TAU, STEER_TAU
from ads.comparison.protocol import SEED, freeze, seed, sha256

REPAIR = search.ROOT / "repair"
UPDATES = 250
BATCH = 12
FIT = OUT / "training"


def select(table):
    valid = table[table.found].copy()
    valid["support"] = valid.groupby("instance_id").arm.transform("nunique")
    valid["priority"] = valid.instance_id.map(lambda k: seed("handback", k))
    valid = valid.sort_values(
        ["support", "priority", "instance_id"], ascending=[False, True, True]
    )
    pool = valid.drop_duplicates(["arm", "root_id"])
    assert set(pool.arm) == set(handback.ARMS)
    n = min(100, int(pool.groupby("arm").size().min()))
    chosen = pool.groupby("arm").head(n)
    assert n > 0 and len(chosen) == len(handback.ARMS) * n
    return chosen


def commands(action, states, assets):
    speed, a, steer = states.unbind(-1)
    raw = action[:, 0] * torch.where(action[:, 0] >= 0, 2.4, 3.2)
    raw = torch.where(speed + 0.1 * raw < 0, -speed - 0.75 * a, raw).clamp(-3.2, 2.4)
    rate = (action[:, 1] * CARL_MAX_STEERING - steer) / 0.1
    dt = native.DT
    acc = a + dt / (dt + ACCEL_TAU) * (raw - a)
    angle = steer + dt / (dt + STEER_TAU) * dt * rate
    return torch.stack(
        constrain(acc, angle, speed, assets.control, assets.speed_limit), -1
    )


def material(item, path, row, adapter, assets):
    _, scene, _, past = item
    assert row["trace_sha256"] == sha256(path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    assert row["digest"] == native.digest(data)
    world = reached(scene, data["trace"], data["present"])
    inputs = native.WorldInput(world, past)
    adapter.reset(
        inputs, native.PolicyRandomContext("carl", SEED, "training", row["instance_id"])
    )
    start = int(row["start"])
    end = start + int(row["count"]) if row["arm"] != "full" else len(data["actions"])
    examples = []
    for i, action in enumerate(data["actions"]):
        frame = native.FRAMES[i]
        if i >= start:
            world.frame = frame
            features, _ = adapter.encode(inputs.build(history=adapter.history))
            examples.append(
                {
                    **features,
                    "target": data["commands"][frame, 0],
                    "initial": world.trace[frame, 0, 3:],
                    "actor": action,
                }
            )
        adapter.action = action.astype(np.float32)
    batch = {k: np.stack([v[k] for v in examples]) for k in examples[0]}
    corrected = end - start
    assert 0 < corrected <= len(examples)
    if row["arm"] != "full":
        assert corrected < len(examples) and native.FRAMES[end] == row["returned"]
    recovered = commands(
        torch.tensor(batch["actor"], dtype=torch.double),
        torch.tensor(batch["initial"], dtype=torch.double),
        assets,
    )
    np.testing.assert_allclose(recovered.numpy(), batch["target"], atol=3e-6, rtol=0)
    return batch, corrected


def draws(pool):
    rng = np.random.default_rng(SEED)
    ids = train.cyclic(len(pool), BATCH * UPDATES, rng)
    rng_keep = np.random.default_rng(seed("handback", "return"))
    queues = {}
    for i in ids:
        data, n = pool[i]
        if not queues.get(i):
            queues[i] = list(rng.permutation(n))
        j = queues[i].pop()
        total = len(data["actor"])
        post = rng_keep.integers(n, total) if n < total else -1
        yield int(i), int(j), int(post)


def loss(net, pool, samples, assets):
    selected = [(i, j) for i, j, _ in samples]
    selected.extend((i, k) for i, _, k in samples if k >= 0)
    batch = {
        key: torch.as_tensor(
            np.stack([pool[i][0][key][j] for i, j in selected]), device="cuda"
        )
        for key in (*train.FEATURE_KEYS, "target", "initial")
    }
    pred, _ = repair_objective.actor(net, {k: batch[k] for k in train.FEATURE_KEYS})
    executed = commands(pred, batch["initial"].float(), assets)
    # Convert first-tick errors back to actuator-scale discrepancies. The
    # target remains the post-saturation command recorded by HighwayEnv.
    scale = pred.new_tensor(
        [
            (native.DT + ACCEL_TAU) / (native.DT * 3.2),
            9 * (native.DT + STEER_TAU) * 0.1 / (native.DT**2 * CARL_MAX_STEERING),
        ]
    )
    delta = (executed - batch["target"].float()) * scale
    costs = F.smooth_l1_loss(
        delta, torch.zeros_like(delta), beta=0.1, reduction="none"
    ).mean(-1)
    return costs[: len(samples)].mean() + 0.25 * costs[len(samples) :].sum() / len(
        samples
    )


def inputs():
    recipe = train.read(REPAIR / "paired_training.json")
    assert recipe["updates"] == UPDATES and not recipe["inference_shield"]
    assert recipe["base_sha256"] == sha256(search.frozen_weights())
    assert recipe["keep_stream"] == sha256(REPAIR / "keep_stream.json")
    assert recipe["native_manifest_sha256"] == sha256(native_manifest())
    keep = train.read(REPAIR / "keep_stream.json")["draws"]
    assert len(keep) == UPDATES
    roster = REPAIR / "recorded_keep/roster.json"
    for item in train.read(roster)["selected"]:
        assert item["sha256"] == sha256(roster.parent / item["file"])
    materials = REPAIR / "materials.json"
    assert sha256(materials) == recipe["material_sha256"]
    hashes = {r["file"]: r["sha256"] for r in train.read(materials)["anchors"]}
    for file in {f for d in keep for f in d["generated"]}:
        assert sha256(Path(file)) == hashes[file]
    return recipe, keep, repair_samples.native()


def fit(folder, arm, pool, assets, retention):
    recipe, keep, replay = retention
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    base = search.frozen_weights()
    teacher = (
        search.CaRLLanelet("cuda", checkpoint=base)
        .policy.network.eval()
        .requires_grad_(False)
    )
    model = search.CaRLLanelet("cuda", checkpoint=base)
    net = model.policy.network
    assert repair_objective.configure(net) == recipe["trainable"]
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
    log = []
    stream = list(draws(pool))
    assert len(stream) == UPDATES * BATCH
    dest = folder / arm
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "weights.pth"
    receipt = dest / "receipt.json"
    protocol = sha256(folder / "protocol.json")
    if receipt.exists():
        info = json.loads(receipt.read_text())
        assert info["protocol"] == protocol and sha256(path) == info["weight"]
        return
    pd.DataFrame(stream, columns=["case", "correction", "post"]).to_csv(
        dest / "draws.csv", index=False
    )
    start = perf_counter()
    for i, draw in enumerate(keep):
        optimizer.param_groups[0]["lr"] = 1e-5 + (1e-6 - 1e-5) * i / (UPDATES - 1)
        optimizer.zero_grad(set_to_none=True)
        a, _ = repair_objective.loss(
            net, teacher, repair_samples.collate([replay[j] for j in draw["native"]], "cuda")
        )
        a.backward()
        g = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        retained = [REPAIR / "recorded_keep" / f for f in draw["recorded"]]
        h_loss = 0.5 * sum(
            train.execution_loss(net, files, "cuda", assets, teacher).mean()
            for files in (retained, draw["generated"])
        )
        h_loss.backward()
        h = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        tail = loss(net, pool, stream[i * BATCH : (i + 1) * BATCH], assets)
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
                "native": a.item(),
                "keep": h_loss.item(),
                "correction": tail.item(),
                "norm": norm.item(),
                "step": summary["actual_step_norm"],
                "seconds": perf_counter() - start,
            }
        )
        if (i + 1) % 50 == 0:
            print(arm, log[-1], flush=True)
    model.policy.export_native(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert all(torch.equal(v.cpu(), state[k]) for k, v in net.state_dict().items())
    changed = {
        k for k, v in teacher.state_dict().items() if not torch.equal(v.cpu(), state[k])
    }
    assert changed and changed.issubset(recipe["trainable"])
    pd.DataFrame(log).to_csv(dest / "updates.csv", index=False)
    freeze(
        receipt,
        {
            "protocol": protocol,
            "weight": sha256(path),
            "updates": len(log),
            "shield": False,
        },
    )


def main():
    torch.set_num_threads(1)
    cases = pilot.register()
    pilot.report(cases)
    choices = OUT / "handback_choices.csv"
    selected = select(
        pd.read_csv(
            choices,
            dtype={
                "instance_id": str,
                "root_id": str,
                "root_sha256": str,
                "digest": str,
                "trace_sha256": str,
                "outcome_sha256": str,
                "exogenous_sha256": str,
                "sha256": str,
            },
        )
    )
    FIT.mkdir(parents=True, exist_ok=True)
    selected.to_csv(FIT / "roster.csv", index=False)
    files = [
        Path(__file__),
        Path(train.__file__),
        REPAIR / "paired_training.json",
        pilot.PROTOCOL,
        choices,
        FIT / "roster.csv",
    ]
    freeze(
        FIT / "protocol.json",
        {
            "master": SEED,
            "files": {str(f): sha256(f) for f in files},
            "updates": UPDATES,
            "batch": BATCH,
            "correction_weight": 0.25,
            "post_weight": 0.25,
            "shield": False,
            "sampling": "fixed cyclic unique ancestor draws, cyclic supervised ticks, uniform post-return tick",
        },
    )
    retention = inputs()
    obs = search.Observations("exiD", search.WORLD)
    assets = search.world_assets(obs)
    adapter = search.CaRLLanelet("cpu", checkpoint=search.frozen_weights())
    for arm in handback.ARMS:
        pool = []
        for row in selected[selected.arm == arm].to_dict("records"):
            file = pilot.CASES / row["instance_id"] / (arm + ".npz")
            pool.append(material(native.entry(row, obs), file, row, adapter, assets))
        fit(FIT, arm, pool, assets, retention)


if __name__ == "__main__":
    main()
