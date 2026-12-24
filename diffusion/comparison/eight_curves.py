"""Reproduce original eight-draw factual scores and check every decoded background."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import sha256
from diffusion.comparison import case_evidence as ce
from diffusion.comparison import multidraw as md
from diffusion.exid_ind import evaluation as lane
from diffusion.rounD import anchored_ablation as ring
from hierarchical_world_model.exid_ind.curved_world import Control, qualify_background
from hierarchical_world_model.rounD.qualification import (
    background_metrics,
    background_world,
)


def reconstruct(domain, case, draws, zero, settings, events, obs):
    if domain == "rounD":
        event = events[case.event_id]
        scene, state, _ = ring.observation(event, ring.graph())
        target = state[1 : len(scene.routes), ring.HISTORY : ring.HISTORY + ring.N, :2]
        visible = ring.observed_frames(event)[
            1 : len(scene.routes), ring.HISTORY : ring.HISTORY + ring.N
        ].astype(bool)
        valid = visible & lane.active_frames(scene)
        _, samples = md.roundabout_case_draws(scene, draws, 0.5)
        base = ring.curved_reference(scene, ring.ZERO)
        center = ring.curved_reference(scene, 0.5 * ring.anchored_residual(scene, zero))

    else:
        scene, state, _ = obs.scene(case.recording_id, case.slot_index)
        valid = lane.active_frames(scene)
        target = state[1 : len(scene.activity), :, :2]
        (base, _, center, _), samples, _ = lane.test_references(
            scene, draws, zero, settings
        )

    return scene, base, center, samples, target, valid


def physical(job):
    case, draws, zero, settings = job
    index = case.Index
    file = cache / f"{index}.pkl"
    if file.exists():
        return pd.read_pickle(file)
    scene, base, center, samples, target, valid = reconstruct(
        domain, case, draws, zero, settings, events, obs
    )
    if domain == "rounD":

        def check(reference):
            w = background_world(scene, reference, control)
            for _ in range(149):
                w.step()
            return bool(
                background_metrics(w)["world_valid_prefix"]
                and scene.graph.on_road(scene.start()[1:], scene.size[1:]).all()
            )
    else:

        def check(reference):
            return qualify_background(scene, reference, speed_limit, control=control)[
                "qualified"
            ]

    def error(ref):
        return np.linalg.norm(ref[1:, :, :2] - target, axis=-1)[valid].mean()

    assert valid.sum() == case.weight
    actual = [
        error(base),
        error(center),
        error(samples[0]),
        np.mean([error(x) for x in samples]),
    ]
    expected = [
        case.pchip,
        case.residual_zero_latent,
        case.residual_single_draw,
        case.residual_sample_mean,
    ]
    np.testing.assert_allclose(
        actual, expected, atol=2e-5, rtol=1e-4, err_msg=str(index)
    )
    refs = [base, center, *samples]
    row = {"max_replay_difference": max(abs(np.asarray(actual) - expected))}
    for name, reference in zip(["pchip", "zero", *range(8)], refs, strict=True):
        row[f"pass_{name}"] = check(reference)
    if domain == "rounD":
        for j, reference in enumerate(samples):
            supported = ring.supported_residual(scene, base, reference, control)
            row[f"support_{j}"] = not np.array_equal(reference, supported)
            row[f"deployed_pass_{j}"] = (
                check(supported) if row[f"support_{j}"] else row[f"pass_{j}"]
            )
            row[f"deployed_ade_{j}"] = error(supported)
    tmp = file.with_suffix(".part")
    pd.to_pickle(row, tmp)
    tmp.replace(file)
    return row


def draw_batch(d, cases, model, events, obs):
    settings = None
    if d == "rounD":
        scenes = [ring.observation(events[c.event_id], ring.graph())[0] for c in cases]
        draws = md.roundabout_residual_draws(model, scenes, [c.event_id for c in cases])
        zero = md.roundabout_zero_latent(model, scenes)
    else:
        scenes = [obs.scene(c.recording_id, c.slot_index)[0] for c in cases]
        draws = model.draw_set(
            scenes,
            [lane.window_seed(c.recording_id, c.ego_id, c.frame) for c in cases],
        )
        zero = model.residuals(scenes)
        settings = model.decoder
    return draws, zero, settings


@torch.inference_mode()
def run(d, workers):
    global domain, events, control, obs, speed_limit, cache
    domain = d
    directory = ce.ROOT / d
    src = directory / "position_scores.csv"
    cache = Path("/tmp") / (
        "eight_" + domain + "_" + sha256(Path(__file__))[:8] + sha256(src)[:8]
    )
    cache.mkdir(exist_ok=True)
    df = pd.read_csv(src)
    assert (df.draws == 8).all() and len(df) == {
        "rounD": 3154,
        "exiD": 960,
        "inD": 384,
    }[d]
    events = obs = None
    if d == "rounD":
        events = {
            r["event_id"]: SimpleNamespace(**r)
            for r in ring.read_events().query("split=='test'").to_dict("records")
        }
        control = ring.Control(
            **json.loads((ring.BASELINES / "reference_tracking.json").read_text())[
                "control"
            ]
        )
        assert set(events) == set(df.event_id)
    else:
        obs = lane.Observations(d, ce.evidence_world(d))
        opts = lane.tracking_options(obs)
        speed_limit = opts["speed_limit"]
        control = Control(**opts["control"])
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int, range(workers)))
        model = (
            ring.References("cuda")
            if d == "rounD"
            else lane.ReferenceSampler(obs, torch.device("cuda"))
        )
        for i in range(0, len(df), 64):
            cases = [
                SimpleNamespace(**r._asdict()) for r in df.iloc[i : i + 64].itertuples()
            ]
            if all((cache / f"{c.Index}.pkl").exists() for c in cases):
                rows.extend(pd.read_pickle(cache / f"{c.Index}.pkl") for c in cases)
                continue
            draws, zero, settings = draw_batch(d, cases, model, events, obs)
            rows.extend(
                pool.map(
                    physical,
                    [(c, draws[:, j], zero[j], settings) for j, c in enumerate(cases)],
                )
            )
            print(d, len(rows), flush=True)
    df.join(pd.DataFrame(rows)).assign(
        original_frame_weight=df.weight, weight=1
    ).to_csv(directory / "eight_draws.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
