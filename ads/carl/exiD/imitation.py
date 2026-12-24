"""Matched 250-step exiD training. Preserve both retention projections and draw order."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.nn import functional as F

from ads.carl.exiD import highway_training as train
from ads.carl.exiD.raw_tail import (
    OUT,
    RAW,
    REPAIR,
    ROOT,
    SEED,
    WORLD,
    CaRLLanelet,
    Observations,
    aligned,
    arm_weight,
    freeze,
    load_batch,
    read,
    sha256,
    world_assets,
)
from ads.common.constraints import constrain_step, flatten_gradients

ARMS = ("Raw-Tail-BC", "Action-Only", "Full")


def inputs():
    base = arm_weight(ROOT, "repair", "Base")
    original = REPAIR / "paired_training.json"
    recipe = read(original)
    manifest = REPAIR / "materials.json"
    raw = OUT / "raw_roster.csv"
    roster = REPAIR / "recorded_keep/roster.json"
    for path, key in [
        (base, "base_sha256"),
        (manifest, "material_sha256"),
        (REPAIR / "keep_stream.json", "keep_stream"),
        (REPAIR / "correction_stream.json", "correction_stream"),
        (train.native_manifest(), "native_manifest_sha256"),
    ]:
        if sha256(path) != recipe[key]:
            raise ValueError(path)
    if read(OUT / "raw_protocol.json")["roster"] != sha256(raw):
        raise ValueError(raw)
    keep = read(REPAIR / "keep_stream.json")["draws"]
    draws = read(REPAIR / "correction_stream.json")["draws"]
    material = read(manifest)
    rows = material["anchors"]
    lookup = {a["file"]: a for a in rows}
    for item in rows + read(roster)["selected"]:
        if sha256(roster.parent / item["file"]) != item["sha256"]:
            raise ValueError(item["file"])
    cases = sorted(c["instance_id"] for c in material["cases"])
    recorded = pd.read_csv(raw).dropna(subset=["draw_order"]).sort_values("draw_order")
    assert (
        len(cases) == len(recorded) == 500
        and len(draws) == len(keep) == 250
        and len(rows) == 2941
    )
    matched = {}
    for key, row in zip(cases, recorded.itertuples(), strict=True):
        path = RAW / row.file
        if sha256(path) != row.sha256:
            raise ValueError(path)
        matched[key] = str(path)
        lookup[str(path)] = dict(bucket="recorded", instance_id=row.instance_id)
    raw_draws = [[matched[lookup[f]["instance_id"]] for f in group] for group in draws]
    assert pd.Series(sum(raw_draws, [])).value_counts().eq(6).all()
    assets = world_assets(Observations("exiD", WORLD))
    alignment = read(REPAIR / "execution_alignment.json")
    assert alignment["materials_sha256"] == sha256(manifest)
    for i in range(0, len(rows), 32):
        b = load_batch(Path(), [a["file"] for a in rows[i : i + 32]], "cpu")
        torch.testing.assert_close(
            aligned(
                b["target"],
                b["initial"],
                b["hold"],
                b["length"],
                assets.control,
                assets.speed_limit,
            ),
            b["future"],
            rtol=0.0,
            atol=3e-5,
        )
    paths = [
        Path(__file__),
        Path(train.__file__),
        original,
        OUT / "raw_protocol.json",
        roster,
        REPAIR / "execution_alignment.json",
    ]
    freeze(
        OUT / "training.json",
        dict(
            seed=SEED,
            arms=list(ARMS),
            sources={str(p): sha256(p) for p in paths},
            raw_mapping="sorted correction instance to recorded draw_order; identical cyclic frequency",
            shield=False,
        ),
    )
    return base, assets, recipe, lookup, keep, draws, raw_draws


def costs(net, files, assets, state):
    b = load_batch(Path(), files, "cuda")
    pred, _ = train.actor(net, {k: b[k].flatten(0, 1) for k in train.FEATURE_KEYS})
    pred = pred.reshape(-1, 2, 2)
    pred.retain_grad()
    error = (pred - b["target"]) * pred.new_tensor([1.0, 9.0])
    loss = F.smooth_l1_loss(
        error, torch.zeros_like(error), beta=0.1, reduction="none"
    ).mean((1, 2))
    if state:
        traj = aligned(
            pred,
            b["initial"],
            b["hold"],
            b["length"],
            assets.control,
            assets.speed_limit,
        )
        err = (traj - b["future"]) * pred.new_tensor([1.0, 8.0, 15.0, 3.0])
        loss = loss + F.smooth_l1_loss(
            err, torch.zeros_like(err), beta=0.1, reduction="none"
        ).mean((1, 2))
    return loss, pred


def correction(net, files, assets, state, lookup, history, step):
    first, pred = costs(net, files, assets, state)
    paired = [i for i, f in enumerate(files) if lookup[f].get("alternative")]
    terms = list(first.unbind())
    chosen = list(files)
    if paired:
        others = [lookup[files[i]]["alternative"] for i in paired]
        second, other_pred = costs(net, others, assets, state)
        for j, i in enumerate(paired):
            r = lookup[files[i]]
            if second[j] < first[i]:
                chosen[i] = others[j]
            terms[i] = torch.minimum(first[i], second[j])
            if r.get("preference"):
                preferred = (r["preference"] < 0) == (r["bucket"] == "yield")
                terms[i] = terms[i] + 0.15 * (first[i] if preferred else second[j])
    loss = torch.stack(terms).mean()
    loss.backward()
    norms = pred.grad.flatten(1).norm(dim=1)
    if paired:
        norms[paired] += other_pred.grad.flatten(1).norm(dim=1)
    for f, c, n in zip(files, chosen, norms.tolist(), strict=True):
        history.append(
            dict(
                step=step,
                instance=lookup[f]["instance_id"],
                draw=lookup[f]["bucket"],
                chosen=lookup[c]["bucket"],
                alternative=bool(lookup[f].get("alternative")),
                action_gradient_norm=n,
            )
        )
    return loss.item()


def main():
    base, assets, recipe, lookup, keep, draws, raw = inputs()
    replay = train.native()
    teacher = (
        CaRLLanelet("cuda", checkpoint=base).policy.network.eval().requires_grad_(False)
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for arm in ARMS:
        path = OUT / arm
        path.mkdir(exist_ok=True)
        weight = path / "weights.pth"
        receipt = path / "receipt.json"
        if receipt.exists():
            if read(receipt)["weight"] != sha256(weight) or read(receipt)[
                "protocol"
            ] != sha256(OUT / "training.json"):
                raise ValueError(arm)
            continue
        start = perf_counter()
        torch.manual_seed(SEED)
        model = CaRLLanelet("cuda", checkpoint=base)
        net = model.policy.network
        assert train.configure(net) == recipe["trainable"]
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
        history, choices = [], []
        for i, d in enumerate(keep):
            opt.param_groups[0]["lr"] = 1e-5 + (1e-6 - 1e-5) * i / 249
            opt.zero_grad(set_to_none=True)
            native, _ = train.native_loss(
                net, teacher, train.collate([replay[j] for j in d["native"]], "cuda")
            )
            native.backward()
            g = flatten_gradients(params)
            opt.zero_grad(set_to_none=True)
            retained = [REPAIR / "recorded_keep" / f for f in d["recorded"]]
            retention = (
                sum(
                    train.execution_loss(net, files, "cuda", assets, teacher).mean()
                    for files in [retained, d["generated"]]
                )
                * 0.5
            )
            retention.backward()
            h = flatten_gradients(params)
            opt.zero_grad(set_to_none=True)
            files = (raw if arm == ARMS[0] else draws)[i]
            value = correction(
                net, files, assets, arm == "Full", lookup, choices, i + 1
            )
            tail = flatten_gradients(params)
            gradient = g + h + 0.25 * tail
            for p, v in zip(
                params, gradient.split([p.numel() for p in params]), strict=True
            ):
                p.grad = v.view_as(p)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            before = torch.cat([p.detach().flatten() for p in params])
            opt.step()
            projection = constrain_step(params, before, [g, h])
            history.append(
                dict(
                    update=i + 1,
                    native=native.item(),
                    retention=retention.item(),
                    tail=value,
                    tail_gradient=tail.norm().item(),
                    norm=norm.item(),
                    step=projection["actual_step_norm"],
                    seconds=perf_counter() - start,
                )
            )
            if (i + 1) % 25 == 0:
                print(arm, history[-1], flush=True)
        model.policy.export_native(weight)
        loaded = CaRLLanelet("cpu", checkpoint=weight).policy.network.state_dict()
        assert all(torch.equal(v.cpu(), loaded[k]) for k, v in net.state_dict().items())
        changed = [
            k
            for k, v in teacher.state_dict().items()
            if not torch.equal(v.cpu(), loaded[k])
        ]
        assert changed and set(changed) <= set(recipe["trainable"])
        pd.DataFrame(history).to_csv(path / "updates.csv", index=False)
        pd.DataFrame(choices).to_csv(path / "draws.csv", index=False)
        freeze(
            receipt,
            dict(
                protocol=sha256(OUT / "training.json"),
                weight=sha256(weight),
                changed=changed,
                updates=sha256(path / "updates.csv"),
                draws=sha256(path / "draws.csv"),
            ),
        )


if __name__ == "__main__":
    main()
