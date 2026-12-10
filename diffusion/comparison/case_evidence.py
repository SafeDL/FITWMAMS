"""Replay median-gain and median-loss examples from the frozen curved-domain tests."""

import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from diffusion.comparison.multidraw import (
    roundabout_case_draws,
    roundabout_residual_draws,
)
from diffusion.exid_ind.evaluation import (
    MEAN,
    SINGLE,
    test_references,
    validate_pairs,
    window_seed,
)
from normalizing_flow.exid_ind.curved_conditions import KNOTS, Observations
from normalizing_flow.shared.utils import select_device
from process_dataset.rounD.config import HISTORY
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT
from tools.dataset_paths import world_component, world_directory

ROOT = PROJECT_ROOT / "results/diffusion"
CASE_NAMES = ("lower_ade", "higher_ade")
CURVED_DATASETS = ("exiD", "rounD", "inD")


def evidence_world(dataset):
    return world_directory(dataset, None if dataset == "inD" else "")


def evidence_directory(dataset):
    if dataset == "inD":
        return world_component(evidence_world(dataset), "diffusion")
    return ROOT / dataset


def curved_pairs(dataset):
    directory = evidence_directory(dataset)
    protocol = json.loads((directory / "reference_test_protocol.json").read_text())
    source = directory / "reference_test_pairs.csv"
    if sha256(source) != protocol["pairs_sha256"]:
        raise ValueError(f"{dataset} reference pairs differ from the recorded receipt")
    pairs = pd.read_csv(source)
    validate_pairs(pairs)
    return pairs


def reference_pairs(dataset):
    if dataset == "rounD":
        return pd.read_csv(ROOT / dataset / "reference_multidraw_pairs.csv")
    identity = ["recording_id", "ego_id", "frame", "slot_index"]
    table = curved_pairs(dataset)
    errors = table.pivot(index=identity, columns="arm", values="ade_m")
    support = table.loc[table.arm.eq(SINGLE)].set_index(identity)
    return errors.join(support[["min_ade_k_m", "pairwise_distance_m", "observed_npc_frames"]]).rename(
        columns={"observed_npc_frames": "weight"}).reset_index().assign(draws=8)


def median_cases(pairs):
    pairs = pairs.assign(delta=pairs[MEAN] - pairs.pchip)
    groups = (pairs.loc[pairs.delta.lt(0)], pairs.loc[pairs.delta.gt(0)])
    indices = [(group.delta - group.delta.median()).abs().idxmin() for group in groups]
    return list(pairs.loc[indices].itertuples(index=False))


def curved_case_inputs(dataset, cases, device):
    from diffusion.exid_ind.reference import (
        ReferenceSampler,
        verify,
    )

    directory = evidence_directory(dataset)
    protocol = json.loads((directory / "reference_test_protocol.json").read_text())
    observations = Observations(dataset, evidence_world(dataset))
    checkpoint = verify(observations)
    if (checkpoint["sha256"], checkpoint["window_manifest_sha256"]) != (
        protocol["checkpoint_sha256"],
        protocol["window_manifest_sha256"],
    ):
        raise ValueError(
            f"{dataset} example checkpoint or window manifest differs from Test"
        )
    sampler = ReferenceSampler(observations, device)
    if (sampler.decoder or {"scale": 1.}) != protocol["decoder"]:
        raise ValueError(f"{dataset} example decoder differs from the factual comparison")
    for case in cases:
        scene, state, coords = observations.scene(case.recording_id, case.slot_index)
        seed = window_seed(case.recording_id, case.ego_id, case.frame)
        draws = sampler.draw_set([scene], [seed])[:, 0]
        references, samples, _ = test_references(scene, draws, sampler.residuals([scene])[0], sampler.decoder)
        first, last = scene.activity.T
        visible = (np.arange(FRAMES) >= first[:, None]) & (
            np.arange(FRAMES) <= last[:, None]
        )
        yield (
            scene,
            state[: len(scene.activity)],
            coords[: len(scene.activity)],
            visible,
            *references[:2],
            samples,
        )


def roundabout_case_inputs(cases, device):
    from diffusion.rounD.ablation import ZERO as ZERO_RESIDUAL
    from diffusion.rounD.ablation import graph
    from diffusion.rounD.reference import References, curved_reference
    from normalizing_flow.rounD.conditions import (
        observation,
        observed_frames,
        read_events,
    )

    directory = ROOT / "rounD"
    protocol = json.loads((directory / "anchored_test_protocol.json").read_text())
    if sha256(directory / "reference_diffusion.pt") != protocol["weight_sha256"]:
        raise ValueError(
            "rounD example checkpoint differs from the anchored Test receipt"
        )
    strength, map_fallback = protocol["candidates"]["anchored050"]
    if map_fallback:
        raise ValueError("rounD examples require the anchored residual arm")
    events = (
        read_events()
        .query("split == 'test'")
        .set_index("event_id", verify_integrity=True)
    )
    model = References(device)
    for case in cases:
        event = SimpleNamespace(
            event_id=case.event_id, **events.loc[case.event_id].to_dict()
        )
        scene, state, coords = observation(event, graph())
        draws = roundabout_residual_draws(model, [scene], [event.event_id])[:, 0]
        proposal, samples = roundabout_case_draws(scene, draws, strength)
        region = (slice(len(scene.activity)), slice(HISTORY, HISTORY + FRAMES))
        yield (
            scene,
            state[region],
            coords[region],
            observed_frames(event)[region],
            curved_reference(scene, ZERO_RESIDUAL),
            proposal,
            samples,
        )


def example_rows(case_name, case, data):
    scene, state, coords, observed, baseline, proposal, samples = data
    first, last = scene.activity.T
    frames = np.arange(FRAMES)
    visible = (
        np.asarray(observed, bool)
        & (frames >= first[:, None])
        & (frames <= last[:, None])
    )
    errors = [
        np.linalg.norm(track[..., :2] - state[..., :2], axis=-1)
        for track in (baseline, proposal)
    ]
    baseline_error, residual_error = errors
    if not np.allclose(
        [error[1:][visible[1:]].mean() for error in errors],
        [case.pchip, case.residual_mean],
        rtol=1e-4,
        atol=2e-5,
    ):
        raise ValueError(f"Replayed examples differ from the paired Test ADE: {case}")
    observed_count = visible[1:].sum(axis=1)
    gain = np.sum(
        np.where(visible[1:], baseline_error[1:] - residual_error[1:], 0.0), axis=1
    )
    sign = 1 if case_name == "lower_ade" else -1
    slot = int(np.argmax(np.where(observed_count >= 25, sign * gain, -np.inf))) + 1
    keep = visible[slot]
    if keep.sum() < 25 or sign * gain[slot - 1] <= 0.0:
        raise ValueError(
            f"No visible example actor supports the window direction: {case}"
        )
    knots = np.rint(
        first[slot] + KNOTS * (last[slot] - first[slot]) / (FRAMES - 1)
    ).astype(int)
    offset = coords[slot, np.flatnonzero(keep)[0], 0]
    draws = np.asarray(samples)[:, slot, keep]
    sample_error = np.linalg.norm(draws[..., :2] - state[slot, keep, :2], axis=-1)
    window_id = (
        case.event_id
        if hasattr(case, "event_id")
        else f"{case.recording_id:02d}:{case.ego_id}:{case.frame}"
    )
    return pd.DataFrame(
        {
            "case": case_name,
            "window_id": window_id,
            "recording_id": case.recording_id,
            "npc_slot": slot,
            "time_s": frames[keep] / 25.0,
            "observed_knot_frame": np.isin(frames[keep], knots),
            "window_pchip_ade_m": case.pchip,
            "window_residual_ade_m": case.residual_mean,
            "observed_progress_m": coords[slot, keep, 0] - offset,
            "observed_offset_m": coords[slot, keep, 1],
            "pchip_progress_m": baseline[slot, keep, 4] - offset,
            "pchip_offset_m": baseline[slot, keep, 5],
            "residual_progress_m": proposal[slot, keep, 4] - offset,
            "residual_offset_m": proposal[slot, keep, 5],
            "pchip_error_m": baseline_error[slot, keep],
            "residual_error_m": residual_error[slot, keep],
            "sample_offset_min_m": draws[..., 5].min(axis=0),
            "sample_offset_max_m": draws[..., 5].max(axis=0),
            "sample_error_min_m": sample_error.min(axis=0),
            "sample_error_max_m": sample_error.max(axis=0),
        }
    )


@torch.inference_mode()
def replay(dataset, device):
    cases = median_cases(reference_pairs(dataset))
    inputs = (
        roundabout_case_inputs(cases, device)
        if dataset == "rounD"
        else curved_case_inputs(dataset, cases, device)
    )
    tables = [
        example_rows(name, case, data)
        for name, case, data in zip(CASE_NAMES, cases, inputs, strict=True)
    ]
    path = evidence_directory(dataset) / "reference_case_frames.csv"
    pd.concat(tables, ignore_index=True).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=CURVED_DATASETS, action="append", dest="datasets"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for dataset in args.datasets or CURVED_DATASETS:
        print(replay(dataset, select_device(args.device)))
