"""Paired knots at common initial conditions, soft-reference noise and policy stream."""

import json
import sys
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common.randomness import PolicyRandomContext
from ads.comparison import knot_scales as scale
from ads.comparison.highD import traffic_modes as high
from ads.failure_search.trajectory_diversity import (
    cover_order,
    distance,
    representation,
)
from ads.flow_planner.rounD import traffic_modes as ring
from ads.flow_planner.rounD.search_roots import check_preview, conditioned_residual
from hierarchical_world_model.comparison.nominal import clearance
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def labels(x, mask, latent, delta):
    tracks = np.concatenate([latent, x[:, None] + factor * delta], axis=1)
    shifts = scale.rms(tracks - x[:, None], mask[:, None])[0]
    return tracks[0], [
        dict(arm="latent" if i < 8 else "physical", draw=i % 8, rms_m=value)
        for i, value in enumerate(shifts)
    ]


@lru_cache(None)
def sampler(d):
    if d == "highD":
        return scale.load_world(scale.cohort_settings("highD_safety"))[0]
    return scale.ring.ScenarioSampler(
        "tail", ring.search.legacy.graph(), "cuda"
    ), ring.search.legacy.References("cuda")


def noise(i, width):
    return np.random.default_rng(scale.seed(domain, "knots", i)).standard_normal(
        (1, 8, width), dtype=np.float32
    )


def high_proposals(i):
    source = origins[i]
    path = high.CACHE / (source["instance"] + ".npz")
    assert high.sha256(path) == source["file_sha256"]
    item = high.s.GeneratedInstance.load(path)
    event = item.event
    omega = event.exogenous_state
    model = sampler(domain)
    # Keep the exact batched Flow decode, including the dimensions used by projection.
    assert contexts["instance"][i] == source["instance"]
    c0, mask, dims = (contexts[k][i : i + 1] for k in ("c0", "mask", "size"))
    z = omega.k_base_latent
    x, latent, delta = scale.variations(
        domain, model.flow, c0, mask, z, noise(i, 36), cov
    )
    raw, roster = labels(x, mask, latent, delta)
    active = np.repeat(mask, 16, axis=0)
    context = np.repeat(c0, 16, axis=0)
    values = scale.straight.project_constraint(raw, active, context)
    scenario = scale.straight.ScenarioBatch(
        context,
        active,
        values,
        np.broadcast_to(active[..., None], values.shape).copy(),
        np.repeat(dims, 16, axis=0),
    )
    result = model._compose(
        scenario,
        scenario_seed=0,
        motion_seed=0,
        exogenous_state=omega.concatenate([omega] * 16),
    )
    for batch, original in [
        (result.initial_states, event.initial_states),
        (result.vehicle_dimensions, event.vehicle_dimensions),
        (result.initial_valid, event.valid),
    ]:
        np.testing.assert_array_equal(batch, np.repeat(original[None], 16, axis=0))
    accepted = [item]
    for j, (row, q) in enumerate(zip(roster, result.qualification, strict=True)):
        row.update(
            admitted=q["qualified"],
            reason="|".join(q["reasons"]),
            admission_steps=149
            if q["nominal_tracking_min_clearance_m"] is not None
            else 0,
        )
        if row["admitted"]:
            new = replace(
                item,
                event=replace(
                    event, soft_reference=result.soft_plan[j].astype(np.float32)
                ),
                parent_id=item.instance_hash,
            )
            new = replace(new, event=replace(new.event, event_id=new.instance_hash))
            row["instance"] = new.instance_hash
            accepted.append(new)
    return item, accepted, roster


def ring_proposals(i, tmp):
    source = origins[i]
    entry = ring.entry(source)
    model, reference = sampler(domain)
    control, _, _, decoder = ring.search.legacy.configuration()
    original = entry[1]
    mask = (np.arange(scale.ring.SLOTS) < len(original.routes))[None]
    z = np.array(source["latent"]["knots"], np.float32)[None]
    x, latent, delta = scale.variations(
        domain, model, [original], mask, z, noise(i, z.shape[1]), cov
    )
    raw, roster = labels(x, mask, latent, delta)
    scenes = [
        scale.ring.constrain_knots(original, k[: len(original.routes)])
        for k in scale.undo(raw)
    ]
    residual = conditioned_residual(
        reference, scenes, [source["reference_identity"]] * 16
    )
    accepted = [entry]
    for j, (row, s, r) in enumerate(zip(roster, scenes, residual, strict=True)):
        ref, check = check_preview(
            (s.routes, s.anchors, s.physical, s.activity, r, control, decoder, 149)
        )
        row.update(
            admitted=check["qualified"],
            reason="|".join(check["reasons"]),
            admission_steps=check["physical_steps"],
        )
        if row["admitted"]:
            key = ring.base.physical_key(s)
            uid = ring.base.json_hash([source["instance_id"], j, key])
            meta = dict(
                instance_id=uid,
                root_id=source["root_id"],
                physical_key=key,
                reference_identity=source["reference_identity"],
                source="tail",
            )
            record = ring.base.scene_file(meta, s, ref, tmp)
            row["instance"] = uid
            accepted.append(ring.entry(record))
    return entry, accepted, roster


def prefix(w):
    trace = w.trace[: w.frame + 1, :, :4]
    active = w.present[: len(trace)]
    a, b = np.triu_indices(len(w.size), 1)
    gap = oriented_box_gap(trace[:, a, :3], w.size[a], trace[:, b, :3], w.size[b])
    contact = ((gap <= 0) & active[:, a] & active[:, b]).any(1)
    if hasattr(w, "scene"):
        if w.offroad.any():
            legal = w.scene.graph.on_road(trace[:, :, :3], w.size)
            contact |= ((~legal) & active).any(1)
    else:
        contact[1:] |= np.array(
            [diag["crashed"].any() or diag["offroad"].any() for diag in w.diagnostics]
        )
    stop = int(np.flatnonzero(np.r_[contact, True])[0])
    stop = min(
        stop, w.frame if w.frame < 149 or getattr(w, "terminal", False) else w.frame + 1
    )
    return SimpleNamespace(states=trace[:stop], active=active[:stop], size=w.size)


def paired(baseline, w):
    a = prefix(baseline)
    b = prefix(w)
    n = min(len(a.states), len(b.states)) - 1
    change = 0.0
    if n > 0:
        for i in range(1, len(w.size)):
            valid = (a.active[:n, [0, i]] & b.active[:n, [0, i]]).all(1)
            diff = abs(clearance(a, i, a.size)[:n] - clearance(b, i, b.size)[:n])
            change = max(change, diff[valid].max(initial=0))
    return dict(
        max_gap_change=change, interaction=change > 0.5, common_steps=max(n, 0)
    ), representation(b.states, b.active.any(0)) if change > 0.5 else None


def record_high(i):
    item, items, rows = high_proposals(i)
    key = item.instance_hash
    factory = high.Factory("Emp", 0.0)
    context = PolicyRandomContext("diffusion_planner", high.SEED, "development", key)
    with patch.object(high.s, "PolicyRandomContext", return_value=context):
        eps = list(
            high.evaluate(
                items,
                "diffusion_planner",
                high.policy("diffusion_planner", "official"),
                factory,
            )
        )
    by = {ep.instance.instance_hash: ep for ep in eps}
    baseline = high.world_data(by[key].environment, item.event)
    baseline.diagnostics = by[key].environment.physics_diagnostics
    baseline.terminal = by[key].info["safety_failure"]
    representations = {}
    for j, row in enumerate(rows):
        if not row["admitted"]:
            continue
        ep = by[row["instance"]]
        w = high.world_data(ep.environment, ep.instance.event)
        w.diagnostics = ep.environment.physics_diagnostics
        w.terminal = ep.info["safety_failure"]
        bad = any(
            a["offroad"][1:].any() or a["collision_pairs"][1:, 1:].any()
            for a in ep.environment.physics_diagnostics
        )
        comparison, shape = paired(baseline, w)
        row.update(
            **comparison,
            violation=w.terminal,
            collision=ep.info["collision"],
            offroad=ep.info["offroad"],
            clean=not bad,
            steps=w.frame,
            witness_steps=0,
            verified=False,
        )
        if w.terminal and not bad:
            row.update(high.witness(ep.instance, factory))
        if shape is not None:
            representations[j] = shape
    return key, baseline.frame, rows, representations


def record_ring(i):
    with TemporaryDirectory() as tmp:
        entry, items, rows = ring_proposals(i, Path(tmp))
        results = ring.initial.run_ads(items, ring.policy("Base"))
        baseline = results[0]
        baseline.terminal = (
            baseline.first_violation is not None or baseline.offroad.any()
        )
        representations = {}
        k = 1
        for j, row in enumerate(rows):
            if not row["admitted"]:
                continue
            w = results[k]
            w.terminal = w.first_violation is not None or w.offroad.any()
            out = ring.evaluate(items[k], w, True)
            k += 1
            comparison, shape = paired(baseline, w)
            row.update(
                **comparison,
                violation=out["violation"],
                collision=out["collision"],
                offroad=out["offroad"],
                clean=out["world_valid_prefix"],
                steps=w.frame,
                witness_steps=out["witness_steps"],
                verified=out["verified"],
            )
            if shape is not None:
                representations[j] = shape
        return entry[0]["instance_id"], baseline.frame, rows, representations


@torch.inference_mode()
def run_one(i):
    path = dest / "batches" / f"{i:04}.csv"
    if path.exists():
        return
    t = perf_counter()
    key, steps, rows, shapes = (record_high if domain == "highD" else record_ring)(i)
    for offset in (0, 8):
        indices = [j for j in range(offset, offset + 8) if j in shapes]
        dist = np.array(
            [[distance(shapes[a], shapes[b]) for b in indices] for a in indices]
        )
        order, radii = cover_order(dist, indices)
        for idx, radius in zip(order, radii, strict=True):
            rows[indices[idx]]["radius"] = radius
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).assign(
        origin=key, baseline_steps=steps, origin_seconds=perf_counter() - t
    ).to_csv(tmp, index=False)
    tmp.replace(path)


def run(d, workers):
    global dest, domain, origins, factor, cov, contexts
    domain = d
    dest = scale.output(domain)
    spec = json.loads((dest / "scale.json").read_text())
    assert spec["covariance"] == scale.sha256(dest / "train_covariance.csv")
    cov = np.loadtxt(dest / "train_covariance.csv", delimiter=",")
    factor = spec["physical"]
    if d == "highD":
        with np.load(dest / "contexts.npz", allow_pickle=False) as data:
            contexts = dict(data)
        roster = high.DEST / "streams.csv"
        origins = pd.read_csv(roster).query("panel=='knots'").to_dict("records")
    else:
        roster = ring.OUT / "knots/roots.json"
        origins = ring.read(roster)["cases"]
    assert len(origins) == 256
    (dest / "batches").mkdir(exist_ok=True)
    scale.freeze(
        dest / "execution.json",
        dict(
            roster=scale.sha256(roster),
            scale=scale.sha256(dest / "scale.json"),
            runner=scale.sha256(Path(__file__)),
            contexts=scale.sha256(dest / "contexts.npz") if d == "highD" else None,
            recovery=scale.sha256(Path(__file__).parent / "highD/knot_context.py")
            if d == "highD"
            else None,
            policy="diffusion_planner" if d == "highD" else "flow_planner",
            mode="Emp",
        ),
    )
    with get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, range(256)), 1):
            if i % 8 == 0:
                print(d, i, flush=True)
    df = pd.concat([pd.read_csv(dest / "batches" / f"{i:04}.csv") for i in range(256)])
    df["covered"] = df.radius.gt(1)
    assert len(df) == 4096 and not df.duplicated(["origin", "arm", "draw"]).any()
    df.to_csv(dest / "proposals.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
