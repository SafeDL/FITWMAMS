"""Evaluate frozen curved references and select the inD decoder on Val."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from diffusion.exid_ind.reference import (
    REFERENCE_DRAWS,
    ReferenceSampler,
    decode_reference,
    tracking_offroad,
    verify,
)
from normalizing_flow.exid_ind.curved_conditions import Observations
from normalizing_flow.shared.utils import select_device
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.shared.geometry import wrap
from process_dataset.shared.recording_split import SEED, sha256
from process_dataset.shared.risk_construction import cluster_rate_interval
from tools.dataset_paths import world_component, world_directory

DATASETS = ("exiD", "inD")
PER_RECORDING = 64
IDENTITY = ["recording_id", "ego_id", "frame", "slot_index"]
MEAN, ZERO, SINGLE = "residual_mean", "residual_zero_latent", "residual_single_draw"
ARMS = ("pchip", MEAN, ZERO, SINGLE)
SCALES = (.25, .50, .75, 1.)
METRIC_WEIGHTS = {"ade_m": "observed_npc_frames", "fde_m": "npcs", "heading_mae_rad": "observed_npc_frames"}


def panel(observations, split):
    rows = observations.windows.query("split == @split and slot_index >= 0 and slot_count > 1")
    expected = {int(i) for i, row in observations.split["recordings"].items() if row["split"] == split}
    order = IDENTITY[:-1]
    rows = rows.sort_values(order)
    if set(rows.recording_id) != expected or rows.duplicated(order).any():
        raise ValueError(f"Invalid {observations.dataset} {split} NPC window roster")
    return pd.concat([group.sample(n=PER_RECORDING, random_state=SEED + int(recording))
                      for recording, group in rows.groupby("recording_id")]).sort_values(order)


def window_seed(recording, ego, frame):
    return np.random.SeedSequence([SEED, int(recording), int(ego), int(frame)])


def active_frames(scene):
    start, end = scene.activity[1:].T
    frames = np.arange(FRAMES)
    return (frames >= start[:, None]) & (frames <= end[:, None])


def measure(scene, measured, reference):
    """Use only NPC activity frames and the last observed frame of each NPC."""
    npc_count = len(scene.activity) - 1
    truth = measured[1:npc_count + 1]
    output = reference[1:]
    valid = active_frames(scene)
    end = scene.activity[1:, 1]
    distance = np.linalg.norm(output[..., :2] - truth[..., :2], axis=-1)
    heading = abs(wrap(output[..., 2] - truth[..., 2]))
    return {
        "ade_m": float(distance[valid].mean()),
        "fde_m": float(distance[np.arange(npc_count), end].mean()),
        "heading_mae_rad": float(heading[valid].mean()),
        "observed_npc_frames": int(valid.sum()),
        "npcs": npc_count,
    }


def sample_metrics(samples, truth, valid):
    """Compute the best whole-window draw and the mean over unordered draw pairs."""
    samples = np.asarray(samples)[:, 1:, :, :2][:, valid]
    target = truth[1:len(valid) + 1, :, :2][valid]
    first, second = np.triu_indices(len(samples), 1)
    ade = np.linalg.norm(samples - target, axis=-1).mean(axis=1)
    distances = np.linalg.norm(samples[first] - samples[second], axis=-1)
    return {"min_ade_k_m": float(ade.min()), "pairwise_distance_m": float(distances.mean())}


def freeze_json(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def tracking_options(observations):
    run = world_directory(observations.dataset, "")
    path = run / "world_assets/causal_response_frozen.json"
    settings = json.loads(path.read_text())
    if settings["dataset"] != observations.dataset:
        raise ValueError("Reference tracking controls come from a different domain")
    flow = world_component(run, "normalizing_flow") / "natural_staged_flow.pt"
    speed_limit = torch.load(flow, map_location="cpu", weights_only=False)["speed_limit"]
    return {"control": settings["control"], "speed_limit": float(speed_limit)}


def apply_map_fallback(scene, baseline, proposal, base_invalid, invalid, options):
    fallback = invalid & ~base_invalid
    if not fallback.any():
        return proposal, invalid
    mixed = proposal.copy()
    mixed[fallback] = baseline[fallback]
    return mixed, tracking_offroad(scene, mixed, **options)


def test_references(scene, draws, zero, options, *, tracking=False):
    """Decode a residual mean once and decode the individual samples for diversity."""
    intersection = options is not None
    base = decode_reference(scene, intersection=intersection)
    scale = options["scale"] if intersection else 1.
    physical = ({key: options[key] for key in ("control", "speed_limit")}
                if intersection else None)
    support = intersection and options["map_fallback"]
    base_invalid = tracking_offroad(scene, base, **physical) if support or tracking else None

    def decode(residual, check=False):
        proposal = decode_reference(scene, scale * residual, intersection=intersection)
        invalid = tracking_offroad(scene, proposal, **physical) if support or check else None
        if support:
            proposal, invalid = apply_map_fallback(scene, base, proposal, base_invalid, invalid, physical)
        return proposal, invalid

    mean, mean_invalid = decode(draws.mean(axis=0, dtype=np.float32), tracking)
    center, zero_invalid = decode(zero, tracking)
    single, single_invalid = decode(draws[0], tracking)
    samples = [single, *(decode(residual)[0] for residual in draws[1:])]
    return (base, mean, center, single), samples, (base_invalid, mean_invalid, zero_invalid, single_invalid)


@lru_cache(maxsize=4)
def source(dataset, run):
    return Observations(dataset, run)


def evaluate_window(job):
    dataset, run, item, draws, zero, split, options = job
    scene, truth, _ = source(dataset, run).scene(item["recording_id"], item["slot_index"])
    identity = {key: item[key] for key in IDENTITY}
    identity.update(topology=scene.topology, source_event_risk=item["event_risk"], source_tail=item["tail"])
    if split == "test":
        references, samples, flags = test_references(scene, draws, zero, options, tracking=dataset == "inD")
        metrics = sample_metrics(samples, truth, active_frames(scene))
        rows = []
        for mode, reference, invalid in zip(ARMS, references, flags, strict=True):
            row = {**identity, "arm": mode, **measure(scene, truth, reference)}
            if invalid is not None:
                row["tracking_window_on_road"] = bool(not invalid.any())
            if mode == SINGLE:
                row.update(metrics)
            rows.append(row)
        return rows

    baseline = decode_reference(scene, intersection=True)
    base_invalid = tracking_offroad(scene, baseline, **options)
    rows = [{**identity, "arm": "pchip", "scale": 0., "map_fallback": False,
             "tracking_window_on_road": bool(not base_invalid.any()), **measure(scene, truth, baseline)}]
    residuals = (draws.mean(axis=0, dtype=np.float32), zero, draws[0])
    for scale in SCALES:
        for mode, residual in zip(ARMS[1:], residuals, strict=True):
            proposal = decode_reference(scene, scale * residual, intersection=True)
            invalid = tracking_offroad(scene, proposal, **options)
            supported, supported_invalid = apply_map_fallback(scene, baseline, proposal, base_invalid, invalid, options)
            trial = {**identity, "arm": mode, "scale": scale}
            for use_fallback, ref, flags in ((False, proposal, invalid), (True, supported, supported_invalid)):
                rows.append({**trial, "map_fallback": use_fallback,
                             "tracking_window_on_road": bool(not flags.any()), **measure(scene, truth, ref)})
    return rows


def validate_pairs(pairs, arms=ARMS):
    groups = pairs.groupby(IDENTITY)
    if (set(pairs.arm) != set(arms) or not groups.arm.nunique().eq(len(arms)).all()
            or pairs.duplicated([*IDENTITY, "arm"]).any()):
        raise ValueError("Reference modes must cover the same unique windows")
    for support in ("observed_npc_frames", "npcs"):
        if not groups[support].nunique().eq(1).all() or pairs[support].le(0).any():
            raise ValueError("Reference modes must share observed activity")


def summarize(pairs, grouping):
    rows = []
    for keys, group in pairs.groupby(grouping):
        result = dict(zip(grouping, keys if isinstance(keys, tuple) else (keys,), strict=True))
        result.update(windows=len(group), recordings=group.recording_id.nunique())
        result.update({name: float(np.average(group[name], weights=group[weight]))
                       for name, weight in METRIC_WEIGHTS.items()})
        if "tracking_window_on_road" in group:
            result["tracking_window_on_road"] = float(group.tracking_window_on_road.mean())
        rows.append(result)
    return pd.DataFrame(rows)


def recording_effect(delta, weight):
    weighted = (delta * weight).groupby(level="recording_id").sum()
    total = weight.groupby(level="recording_id").sum()
    return {
        "difference_m": float(weighted.sum() / total.sum()),
        "interval_95_m": cluster_rate_interval(weighted, total),
        "recordings_improved": int(weighted.lt(0).sum()),
    }


def select_decoder(summary):
    base = summary.loc[summary.arm.eq("pchip")].iloc[0]
    candidates = summary.loc[summary.arm.ne("pchip")].copy()
    selected = []
    for (_, _), group in candidates.groupby(["scale", "map_fallback"]):
        modes = group.set_index("arm").loc[[MEAN, ZERO]]
        if (modes.ade_m.lt(base.ade_m).all() and modes.fde_m.le(base.fde_m + 1.e-12).all()):
            selected.append(group.loc[group.tracking_window_on_road.ge(base.tracking_window_on_road)])
    if not selected or (eligible := pd.concat(selected)).empty:
        return None
    return eligible.sort_values(["ade_m", "fde_m", "map_fallback", "scale", "arm"]).iloc[0]


def gate_test(pairs, decoder, output):
    previous = world_component(world_directory("inD", ""), "diffusion") / "reference_test_historical_pairs.csv"
    historical = pd.read_csv(previous).query("arm == 'residual'").set_index(IDENTITY)
    summary = summarize(pairs, ["arm"]).set_index("arm")
    current = pairs.set_index(IDENTITY).sort_index()
    base = current.loc[current.arm.eq("pchip")]
    effects = {}
    checks = {}
    for mode in (MEAN, ZERO):
        proposal = current.loc[current.arm.eq(mode)]
        effect = recording_effect(proposal.ade_m - base.ade_m, base.observed_npc_frames)
        effects[mode] = effect
        checks[f"{mode}_ade"] = bool(effect["difference_m"] < 0 and
                                     (effect["interval_95_m"][1] < 0 or effect["recordings_improved"] >= 5))
        checks[f"{mode}_fde"] = bool(summary.at[mode, "fde_m"] <= summary.at["pchip", "fde_m"] + 1.e-12)

    single = current.loc[current.arm.eq(SINGLE)]
    if not single.index.equals(historical.sort_index().index):
        raise ValueError("The historical single-draw regression uses different windows")
    for metric in ("ade_m", "fde_m"):
        effect = recording_effect(single[metric] - historical[metric], single[METRIC_WEIGHTS[metric]])
        effects[f"single_draw_vs_historical_{metric}"] = effect
        checks[f"single_draw_{metric}"] = bool(effect["interval_95_m"][1] < 0)
    min_ade = float(np.average(single.min_ade_k_m, weights=single.observed_npc_frames))
    checks["min_ade_8"] = bool(min_ade < summary.at["pchip", "ade_m"])
    checks["test_tracking"] = bool(summary.at[decoder["mode"], "tracking_window_on_road"] >=
                                   summary.at["pchip", "tracking_window_on_road"])
    selection = json.loads((output / "reference_val_selection.json").read_text())
    checks["val_tracking"] = selection["selected"]["tracking_window_on_road"] >= selection["pchip_tracking_window_on_road"]
    return {"passed": all(checks.values()), "checks": checks, "effects": effects, "min_ade_k_m": min_ade,
            "historical_pairs_sha256": sha256(previous)}


def evaluate(dataset, device, *, run=None, split="test", workers=12):
    observations = source(dataset, world_directory(dataset, run))
    checkpoint = verify(observations)
    output = world_component(observations.run, "diffusion")
    rows = panel(observations, split)
    roster = set(rows.recording_id)
    if split == "test" and roster.intersection(checkpoint["train_recordings"] + checkpoint["val_recordings"]):
        raise ValueError("Test recordings overlap training or selection")
    if split == "val" and dataset != "inD":
        raise ValueError("Decoder selection is restricted to inD Val")
    sampler = ReferenceSampler(observations, device)
    options = tracking_options(observations) if split == "val" else sampler.decoder
    if split == "test" and dataset == "inD":
        selection = output / "reference_val_selection.json"
        if options is None or not selection.is_file() or sha256(selection) != checkpoint["decoder_selection_sha256"]:
            raise ValueError("Freeze the inD decoder on Val before reading Test")

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = []
        for recording, group in rows.groupby("recording_id"):
            for offset in range(0, len(group), 32):
                batch = group.iloc[offset:offset + 32].to_dict("records")
                scenes = [observations.scene(recording, item["slot_index"])[0] for item in batch]
                seeds = [window_seed(recording, item["ego_id"], item["frame"]) for item in batch]
                draws = sampler.draw_set(scenes, seeds)
                zero = sampler.residuals(scenes)
                jobs.extend(pool.submit(evaluate_window, (dataset, observations.run, item, draws[:, i], zero[i], split, options))
                            for i, item in enumerate(batch))
            print(f"{dataset} {split} recording {recording:02d}: {len(group)} scheduled windows", flush=True)
        for i, job in enumerate(jobs, 1):
            results.extend(job.result())
            if i % PER_RECORDING == 0:
                print(f"{dataset} {split}: {i}/{len(rows)} paired windows", flush=True)

    pairs = pd.DataFrame(results)
    evidence = output / f"reference_{split}_pairs.csv"
    pairs.to_csv(evidence, index=False)
    protocol = {"dataset": dataset, "role": "decoder selection" if split == "val" else "recording-held-out factual regression",
                "checkpoint_sha256": checkpoint["sha256"], "window_manifest_sha256": checkpoint["window_manifest_sha256"],
                f"{split}_recordings": sorted(map(int, roster)), "windows": len(rows),
                "max_windows_per_recording": PER_RECORDING, "seed": SEED, "residual_draws_per_window": REFERENCE_DRAWS,
                "device": str(device), "pairs_sha256": sha256(evidence)}
    if split == "val":
        summary = summarize(pairs, ["scale", "map_fallback", "arm"])
        selected = select_decoder(summary)
        summary.to_csv(output / "reference_val_summary.csv", index=False)
        print(summary.to_string(index=False), flush=True)
        receipt = output / "reference_val_selection.json"
        protocol.update(selected=None, decoder=None, scales=list(SCALES), tracking=options,
                        pchip_tracking_window_on_road=float(summary.loc[summary.arm.eq("pchip"), "tracking_window_on_road"].iloc[0]))
        if selected is not None:
            decoder = {**options, "scale": float(selected.scale), "mode": selected.arm,
                       "map_fallback": bool(selected.map_fallback)}
            protocol.update(selected=selected.to_dict(), decoder=decoder)
        freeze_json(receipt, protocol)
        if selected is not None:
            checkpoint.update(decoder=decoder, decoder_selection_sha256=sha256(receipt))
            freeze_json(output / "assets.json", checkpoint)
    else:
        validate_pairs(pairs)
        protocol.update(decoder=options or {"scale": 1.}, arms=list(ARMS))
        if dataset == "inD":
            protocol["gate_1"] = gate_test(pairs, options, output)
            print(json.dumps(protocol["gate_1"], indent=2), flush=True)
        freeze_json(output / "reference_test_protocol.json", protocol)
        print(summarize(pairs, ["arm"]).to_string(index=False), flush=True)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    print(evaluate(args.dataset, select_device(args.device), run=args.run, split=args.split, workers=args.workers))
