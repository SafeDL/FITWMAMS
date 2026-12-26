"""Compare joint and staged rounD flows at the same parameter and sampling budgets."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from ads.common.instances import file_hash
from normalizing_flow.rounD.compare_flows import (
    DRAWS,
    FEATURES,
    RISK_FEATURES,
    distances,
    generated_risk,
    joint_comparison,
)
from normalizing_flow.rounD.staged_flow import (
    C0_DIM,
    EPOCHS,
    EVT,
    K_DIM,
    M_DIM,
    OUTPUT,
    ROOT,
    SEED,
    SLOTS,
    RoundaboutRoadGraph,
    ScenarioSampler,
    Scene,
    constrain_knots,
    episodes,
    populations,
    project_initial,
    tensor_inputs,
)
from normalizing_flow.shared.conditional_stage import ConditionalStage
from normalizing_flow.shared.utils import set_seed

WIDTHS = (158, 191, 161, 191, 165, 188)
OUT = OUTPUT / "parameter_matched_flow"
DIM = C0_DIM + K_DIM


def fit(data, projected, contexts, device):
    set_seed(SEED)
    stage = ConditionalStage(SLOTS, DIM, M_DIM, ROOT, widths=WIDTHS).to(device)
    values = np.concatenate([data[..., :C0_DIM], projected[..., C0_DIM:]], axis=-1)
    active, cond, x = tensor_inputs(contexts, values, device)
    stage.fit_normalizer(x, active)
    normalized = stage.normalize(x, active)
    optimizer = torch.optim.AdamW(stage.parameters(), lr=0.0005, weight_decay=0.000005)
    log = []
    for epoch in range(EPOCHS):
        losses = []
        for ids in torch.randperm(len(x), device=device).split(256):
            loss = stage.training_nll(normalized[ids], active[ids], cond[ids])
            optimizer.zero_grad(set_to_none=True)
            (loss * 2 / DIM).backward()
            torch.nn.utils.clip_grad_norm_(stage.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.detach())
        log.append({"epoch": epoch + 1, "nll": torch.stack(losses).mean().item()})
    pd.DataFrame(log).to_csv(OUT / "training.csv", index=False)
    torch.save(stage.state_dict(), OUT / "joint.pt")
    return stage.eval()


def paired_draws(
    rows, graph, staged, joint, ctx, data, routes, anchors, activity, device
):
    rng = np.random.default_rng(SEED + 21)
    uniform, sizes = rng.random((2, DRAWS))
    z = rng.standard_normal((DRAWS, SLOTS * DIM), dtype=np.float32)
    for start in range(0, DRAWS, 128):
        ix = slice(start, start + 128)
        ids = (uniform[ix] * len(rows)).astype(int)
        active, context, _ = tensor_inputs(ctx[ids], data[ids], device)
        c, k = np.split(z[ix], [SLOTS * C0_DIM], axis=1)
        pairs = staged.decode(uniform[ix], sizes[ix], c, k)
        noise = np.concatenate([a.reshape(len(ids), SLOTS, -1) for a in (c, k)], axis=2)
        values = joint.decode(noise.reshape(len(ids), -1), active, context)
        batch = []
        for i, (idx, (raw, fixed)) in enumerate(zip(ids, pairs, strict=True)):
            v = values[i, : len(raw.routes)]
            scene = Scene(
                routes[idx],
                anchors[idx],
                np.column_stack((v[:, :4], raw.size, v[:, 4:])),
                graph,
                activity[idx],
            )
            initial, valid = project_initial(scene)
            single = constrain_knots(initial, v[:, 4:]) if valid else None
            for arm, before, after in (
                ("single_stage", scene, single),
                ("three_stage", raw, fixed),
            ):
                batch.append((arm, start + i, before, after))
        yield batch, rows.event_id.to_numpy()[ids]


def run(pool, device="cuda"):
    OUT.mkdir(exist_ok=True)
    rows = populations()[1]["tail"]
    graph = RoundaboutRoadGraph()
    frozen = OUTPUT / "tail_staged_flow.pt"
    if (
        file_hash(frozen)
        != json.loads((OUTPUT / "tail_staged_assets.json").read_text())["sha256"]
    ):
        raise ValueError("Changed staged weights")
    staged = ScenarioSampler("tail", graph, device)
    truth = pd.read_csv(OUTPUT / "tail_observed_joint_risk.csv")
    data, projected, ctx, routes, anchors, activity, invalid = episodes(rows, graph)
    if (
        invalid
        or list(rows.event_id) != staged.data["event_ids"]
        or list(rows.event_id) != list(truth.event_id)
    ):
        raise ValueError("Training or evaluation window mismatch")
    np.testing.assert_array_equal(ctx, staged.data["contexts"])
    joint = fit(data, projected, ctx, device)
    params = sum(p.numel() for p in joint.parameters())
    assert params == sum(p.numel() for p in staged.model.parameters())
    physical = {"single_stage": [], "three_stage": []}
    records = []
    for batch, origins in paired_draws(
        rows, graph, staged, joint, ctx, data, routes, anchors, activity, device
    ):
        jobs = []
        for arm, index, before, after in batch:
            if after is not None:
                physical[arm].append(after.physical)
            jobs.append(
                (
                    arm,
                    before.routes,
                    before.anchors,
                    before.activity,
                    before.physical,
                    None if after is None else after.physical,
                    index,
                )
            )
        for record, origin in zip(
            pool.map(generated_risk, jobs, chunksize=8), origins.repeat(2), strict=True
        ):
            records.append({**record, "event_id": origin})
    draws = pd.DataFrame(records)
    draws.to_csv(OUT / "draws.csv", index=False)
    summary, marginal = [], []
    u = json.loads((EVT / "evt_population.json").read_text())["u"]
    for arm, group in draws.groupby("arm"):
        accepted = group[group.projected_legal]
        scores = distances(
            np.concatenate(physical[arm]), data[ctx[..., 0] > 0], FEATURES, arm
        )
        marginal.extend(scores)
        marginal.extend(
            distances(
                accepted[RISK_FEATURES].values,
                truth[RISK_FEATURES].values,
                RISK_FEATURES,
                arm,
            )
        )
        summary.append(
            dict(
                arm=arm,
                parameters=params,
                windows=len(rows),
                epochs=EPOCHS,
                seed=SEED,
                draw_seed=SEED + 21,
                draws=len(group),
                accepted=len(accepted),
                raw_legal=group.raw_legal.sum(),
                failure_rate=1 - len(accepted) / len(group),
                draws_per_admission=len(group) / len(accepted),
                above_pot=(accepted.risk > u).sum(),
                displacement_m=accepted.mean_displacement_m.mean(),
                mean_ks=np.mean([r["ks"] for r in scores]),
                sha256=file_hash(frozen if arm == "three_stage" else OUT / "joint.pt"),
                **joint_comparison(
                    accepted[RISK_FEATURES].values,
                    truth[RISK_FEATURES].values,
                    truth.loc[truth.represented_source_risk > u, RISK_FEATURES].values,
                    seed=SEED,
                ),
            )
        )
    pd.DataFrame(marginal).to_csv(OUT / "distances.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)


def paired_bootstrap():
    """Recompute the paired distance interval from saved draws, including rejects."""
    draws = pd.read_csv(OUT / "draws.csv")
    summary = pd.read_csv(OUT / "summary.csv").set_index("arm")
    target = pd.read_csv(OUTPUT / "tail_observed_joint_risk.csv")[
        RISK_FEATURES
    ].to_numpy()
    if not draws.groupby("sample").event_id.nunique().eq(1).all():
        raise ValueError("Paired draws have different source contexts")
    scale = np.maximum(target.std(0), [0.05, 0.1, 0.05, 0.1, 0.5])
    axes = np.random.default_rng(SEED).normal(size=(target.shape[1], 64))
    axes /= np.linalg.norm(axes, axis=0)
    rng = np.random.default_rng(SEED)
    counts = np.stack(
        [
            np.bincount(rng.integers(DRAWS, size=DRAWS), minlength=DRAWS)
            for _ in range(2000)
        ]
    )
    counts = np.vstack((np.ones(DRAWS), counts))
    estimates = {}
    for arm, rows in draws.groupby("arm"):
        rows = rows.set_index("sample", verify_integrity=True).loc[np.arange(DRAWS)]
        accepted = rows.projected_legal.to_numpy()
        sample = rows.loc[accepted, RISK_FEATURES].to_numpy()
        z = (np.vstack([sample, target]) - target.mean(0)) / scale @ axes
        order = np.argsort(z, axis=0)
        widths = np.diff(np.take_along_axis(z, order, axis=0), axis=0)
        weights = counts[:, accepted]
        mass = np.hstack(
            (
                weights / weights.sum(1, keepdims=True),
                np.full((len(weights), len(target)), -1 / len(target)),
            )
        )
        sw = np.zeros(len(weights))
        # Integral of absolute CDF differences, reusing the sorted projection in every replicate.
        for j in range(axes.shape[1]):
            for start in range(0, len(mass), 64):
                block = slice(start, start + 64)
                cdf = np.cumsum(mass[block, order[:-1, j]], axis=1)
                sw[block] += np.abs(cdf) @ widths[:, j] / axes.shape[1]
        np.testing.assert_allclose(
            sw[0], summary.at[arm, "joint_sliced_wasserstein"], atol=1e-10, rtol=0
        )
        estimates[arm] = sw
    delta = estimates["three_stage"] - estimates["single_stage"]
    low, high = np.quantile(delta[1:], [0.025, 0.975])
    return pd.DataFrame(
        [
            {
                "seed": SEED,
                "pairs": DRAWS,
                "projections": axes.shape[1],
                "replicates": len(delta) - 1,
                "three_minus_single": delta[0],
                "low95": low,
                "high95": high,
            }
        ]
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=10) as workers:
        list(workers.map(int, range(10)))
        run(workers)
    paired_bootstrap().to_csv(OUT / "paired.csv", index=False)
