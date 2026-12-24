"""Pure-weight controls trained only on successful unranked natural rollouts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl import repair_objective as carl
from ads.carl.repair_interaction import CaRLStudentPolicy
from ads.carl.repair_samples import collate
from ads.comparison import joint_mechanism as joint
from ads.comparison.highD import nominal_base_audit as audit
from ads.comparison.highD import retention
from ads.comparison.highD.retention_pool import COUNT, ROOT
from ads.comparison.protocol import SEED, freeze, seed, sha256
from ads.diffusion_planner import repair as dp

STEPS = 250
BATCH = 16
RATE = 1e-5
WEIGHT_DECAY = 0.01


def network(planner):
    path = joint.high.paths(planner)["official"]
    if planner == "carl":
        policy = CaRLStudentPolicy.load(path, device="cuda", interaction=True)
        names = carl.configure(policy.network)
    else:
        policy = dp.DiffusionPlannerPolicy.load(path, device="cuda")
        names = dp.configure_local_updates(policy)
    policy.network.eval()
    return policy, names


def policy(planner):
    model, _ = network(planner)
    weights = ROOT / planner / "weights.pth"
    model.network.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    return model


def fit(planner):
    folder = ROOT / planner
    weights = folder / "weights.pth"
    index = folder / "qualification.csv"
    table = pd.read_csv(index)
    assert len(table) == COUNT and table.instance.is_unique
    samples = {}
    files = {}
    for b, x in table.groupby("batch"):
        path = folder / "anchors" / f"{b:03d}.pkl.gz"
        files[path.name] = sha256(path)
        _, batch = pd.read_pickle(path)
        assert set(batch) == set(x[x.keep].instance)
        samples.update(batch)
    assert len(samples) >= BATCH and all(
        len(v) == retention.ANCHORS for v in samples.values()
    )
    rng = np.random.default_rng(seed(planner, "natural_keep"))
    keys = sorted(samples)
    order = []
    for _ in range(STEPS):
        indices = rng.choice(len(keys), BATCH, replace=False)
        frames = rng.integers(retention.ANCHORS, size=BATCH)
        order.append([(keys[i], j) for i, j in zip(indices, frames, strict=True)])
    torch.manual_seed(SEED)
    model, names = network(planner)
    teacher = joint.high.policy(planner, "official")
    teacher.network.eval().requires_grad_(False)
    freeze(
        folder / "training.json",
        {
            "master": SEED,
            "seed": seed(planner, "natural_keep"),
            "steps": STEPS,
            "lr": RATE,
            "decay": WEIGHT_DECAY,
            "batch": BATCH,
            "source": sha256(Path(__file__)),
            "shield": False,
            "weights": sha256(joint.high.paths(planner)["official"]),
            "eligible_roots": len(keys),
            "inputs": files,
            "qualification": sha256(index),
            "trainable": names,
            "unique_anchors": len({pair for batch in order for pair in batch}),
        },
    )
    if weights.exists():
        policy(planner)
        return
    params = [v for v in model.network.parameters() if v.requires_grad]
    optim = torch.optim.AdamW(params, lr=RATE, weight_decay=WEIGHT_DECAY)
    start = perf_counter()
    logs = []
    for step, selection in enumerate(order, 1):
        optim.zero_grad(set_to_none=True)
        mini = [samples[k][j] for k, j in selection]
        if planner == "carl":
            value, _ = carl.loss(model.network, teacher.network, collate(mini, "cuda"))
        else:
            value = dp.retention_loss(model, teacher, mini)
        if not torch.isfinite(value):
            raise FloatingPointError(f"{planner} nonfinite retention loss {step}")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        logs.append(
            {
                "step": step,
                "teacher_loss": float(value.detach()),
                "gradient_norm": float(norm),
                "elapsed_s": perf_counter() - start,
            }
        )
        if step % 25 == 0:
            print(planner, logs[-1], flush=True)
    pd.DataFrame(logs).to_csv(folder / "training.csv", index=False)
    tmp = folder / "weights.pending"
    torch.save(model.network.state_dict(), tmp)
    tmp.replace(weights)
    reloaded = policy(planner)
    for k, v in model.network.state_dict().items():
        assert torch.equal(v, reloaded.network.state_dict()[k])


def evaluate(planner):
    folder = joint.PANELS["highD", planner]
    source = joint.lane.read(folder / "execution.json")
    cases, _ = joint.inputs("highD", planner, folder, source)
    old = (
        pd.read_csv(folder / "outcomes.csv.gz")
        .query("arm=='Base' and mode=='Emp'")
        .set_index("instance", verify_integrity=True)
    )
    keys = list(cases)
    assert len(keys) == 1024 and set(keys) == set(old.index)
    path = folder / "keep_emp.csv.gz"
    digest = sha256(ROOT / planner / "weights.pth")
    if path.exists():
        assert pd.read_csv(path).weight.eq(digest).all()
        return
    agent = policy(planner)
    factory = joint.high.Factory("Emp", source["det_m"])
    start = perf_counter()
    rows = []
    for b in range(0, len(keys), 16):
        batch = [audit.load_case(cases[k]) for k in keys[b : b + 16]]
        for ep in joint.high.evaluate(batch, planner, agent, factory):
            row, _, _ = audit.describe(ep, "Emp")
            row.update(
                physical_steps=row.pop("steps"),
                root=ep.instance.root_sample_id,
                weight=digest,
            )
            previous = old.loc[row["instance"]]
            assert (
                previous.root == row["root"] and previous.stream == row["policy_stream"]
            )
            rows.append(row)
        if len(rows) % 64 == 0:
            print(planner, len(rows), perf_counter() - start, flush=True)
    table = pd.DataFrame(rows)
    assert table.instance.is_unique and len(table) == 1024
    table.to_csv(path, index=False, mode="x")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("planner", choices=retention.PLANNERS)
    args = p.parse_args()
    fit(args.planner)
    evaluate(args.planner)
