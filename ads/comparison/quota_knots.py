"""Resample future knots at projected starts, before any policy or risk selection."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.instances import array_hash
from ads.comparison import curved_intake as curves
from ads.comparison.highD import discovery as high
from ads.comparison.protocol import DOMAINS, SEED, freeze, seed, sha256
from ads.comparison.quota_scale import OUTPUT, manifest, scales
from diffusion.highD.data import states_from_smooth_positions
from hierarchical_world_model.exid_ind.curved_qualification import reference_envelope
from hierarchical_world_model.src.execution import trajectory_event_risk
from hierarchical_world_model.src.scene_geometry import InvalidScene
from process_dataset.shared.risk_bands import classify

STARTS = 64
DRAWS = 32


def highway(source, i, rng):
    omega = high.WorldExogenousState.sample(1, seed=source.prior_identity(i)[0])
    bundle = omega.concatenate([omega] * DRAWS)
    bundle = bundle.replace_arrays(
        {
            **bundle.as_dict(),
            "k_base_latent": rng.standard_normal((DRAWS, 36), dtype=np.float32),
        }
    )
    try:
        batch = source.sampler.compose_exogenous(bundle)
    except InvalidScene:
        return
    start = {
        "initial_states": batch.initial_states,
        "valid": batch.initial_valid,
        "vehicle_dimensions": batch.vehicle_dimensions,
    }
    for value in start.values():
        np.testing.assert_array_equal(value, np.repeat(value[:1], DRAWS, axis=0))
    root = array_hash({k: v[0] for k, v in start.items()}, {})
    noise = array_hash({"diffusion_noise": omega.diffusion_noise}, {})
    initial = batch.initial_states
    states = np.repeat(initial[:, None], batch.soft_plan.shape[1] + 1, axis=1)
    states[:, 1:, 1:] = states_from_smooth_positions(initial[:, 1:], batch.soft_plan)
    states[:, :, 0, 0] += initial[:, None, 0, 2] * (np.arange(states.shape[1]) * 0.04)
    states[:, :, 0, 3:] = 0
    results = trajectory_event_risk(
        states, batch.initial_valid, vehicle_dimensions=batch.vehicle_dimensions
    )
    for outcome, risk in zip(batch.qualification, results, strict=True):
        yield {
            "root_sha256": root,
            "decoder": noise,
            "topology": 0,
            "admitted": outcome["qualified"],
            "reason": "|".join(outcome["reasons"]),
            "steps": 149
            if outcome["nominal_tracking_min_clearance_m"] is not None
            else 0,
            "risk": risk,
        }


def road(source, rng):
    ring = source.domain == "rounD"
    if ring:
        (z, reference), _ = source.sample()
        ((_, scene),) = curves.ring.base.decode(source.flow, [z])
        if scene is None:
            return
        root = curves.ring.base.physical_key(scene)
    else:
        z, _ = source.sample()
        reference = z.reference
        ((_, scene),) = source.flow.decode(
            z.topology,
            z.structure[None],
            z.dimensions[None],
            z.initial[None],
            z.knots[None],
        )
        if not curves.search.supports_generated_ego(scene) or len(scene.route_keys) < 2:
            return
        root = curves.search.root_digest(curves.search.encode_scene(scene))
    pose = scene.start()
    samples = source.flow.sample_knots(
        [scene] * DRAWS, rng.standard_normal((DRAWS, z.knots.size), dtype=np.float32)
    )
    if ring:
        previews = curves.ring.search_roots.conditioned_residual(
            source.refs, samples, [reference] * DRAWS
        )
    else:
        previews = source.refs.draw(samples, [reference] * DRAWS)
    for s, p in zip(samples, previews, strict=True):
        np.testing.assert_array_equal(s.start(), pose)
        np.testing.assert_array_equal(s.activity, scene.activity)
        np.testing.assert_array_equal(s.size, scene.size)
        if ring:
            np.testing.assert_array_equal(s.physical[:, :6], scene.physical[:, :6])
            assert s.routes == scene.routes
            p, check = curves.ring.search_roots.check_preview(
                (
                    s.routes,
                    s.anchors,
                    s.physical,
                    s.activity,
                    p,
                    source.control,
                    source.decoder,
                    149,
                )
            )
            reason = "|".join(check["reasons"])
        else:
            assert curves.search.root_digest(curves.search.encode_scene(s)) == root
            check = curves.lane.search.qualify_background(
                s, p, source.assets.speed_limit, control=source.assets.control
            )
            reason = "|".join(
                k
                for k in ("background_offroad", "background_collision")
                if check.get(k)
            )
        yield {
            "root_sha256": root,
            "decoder": reference,
            "topology": 0 if ring else z.topology,
            "admitted": check["qualified"],
            "reason": reason,
            "steps": check["physical_steps"],
            "risk": reference_envelope(s, p),
        }


def read_draws(d):
    """Check a complete frozen run without mixing draws from different generators."""
    folder = OUTPUT / f"{d}_conditional_knots"
    frame = pd.concat(
        [
            pd.read_csv(
                folder / f"{i:03d}.csv",
                dtype={"decoder": str},
                float_precision="round_trip",
            )
            for i in range(STARTS)
        ],
        ignore_index=True,
    )
    groups = frame.groupby("origin")
    assert (
        len(frame) == STARTS * DRAWS
        and frame.root_sha256.nunique() == frame.decoder.nunique() == STARTS
    )
    assert set(groups.groups) == set(range(STARTS))
    assert groups["draw"].apply(lambda v: sorted(v) == list(range(DRAWS))).all()
    assert groups[["root_sha256", "decoder", "topology"]].nunique().eq(1).all().all()
    spec = json.loads((folder / "design.json").read_text())
    assert spec["master"] == SEED and spec["stream"] == seed("projected_starts", d)
    assert spec["starts"] == STARTS and spec["draws"] == DRAWS
    assert spec["edges"] == manifest(d)
    assert spec["bands"] == sha256(Path("process_dataset/shared/risk_bands.py"))
    for method, limits in scales(d).items():
        np.testing.assert_array_equal(
            frame[method],
            np.where(frame.admitted, classify(frame.risk, limits), "rejected"),
        )
    return frame


def run(domain):
    dest = OUTPUT / f"{domain}_conditional_knots"
    if all((dest / f"{i:03d}.csv").exists() for i in range(STARTS)):
        read_draws(domain)
        return
    stream = seed("projected_starts", domain)
    straight = domain == "highD"
    source = (
        high.source(stream, "tail")[0]
        if straight
        else curves.source(domain, "tail", stream)
    )
    edges = scales(domain)
    freeze(
        dest / "design.json",
        {
            "master": SEED,
            "stream": stream,
            "starts": STARTS,
            "draws": DRAWS,
            "edges": manifest(domain),
            "source": sha256(Path(__file__)),
            "bands": sha256(Path("process_dataset/shared/risk_bands.py")),
        },
    )
    start = perf_counter()
    i = 0
    for origin in range(STARTS):
        path = dest / f"{origin:03d}.csv"
        if path.exists():
            i = int(pd.read_csv(path).proposal.iloc[0]) + 1
            if not straight:
                while source.draws < i:
                    source.sample()
            continue
        rows = []
        first = perf_counter()
        while not rows:
            rng = np.random.default_rng(seed("conditional_knots", domain, i))
            rows = list(highway(source, i, rng) if straight else road(source, rng))
            i += 1
        block = pd.DataFrame(rows)
        assert len(block) == DRAWS and all(
            block[k].nunique() == 1 for k in ("root_sha256", "decoder")
        )
        block["origin"] = origin
        block["proposal"] = i - 1
        block["draw"] = np.arange(DRAWS)
        block["wall_s"] = (perf_counter() - first) / DRAWS
        for name, levels in edges.items():
            block[name] = np.where(
                block.admitted, classify(block.risk, levels), "rejected"
            )
        pending = path.with_suffix(".pending")
        block.to_csv(pending, index=False)
        pending.replace(path)
        print(domain, origin, i, perf_counter() - start, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    run(parser.parse_args().domain)
