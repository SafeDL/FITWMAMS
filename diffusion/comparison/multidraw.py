"""Supplement frozen highD and rounD factual comparisons with per-window draw statistics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from diffusion.exid_ind.evaluation import sample_metrics
from hierarchical_world_model.src.core.utils import load_yaml
from normalizing_flow.shared.utils import select_device
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "results/diffusion"


def highd_batches(device, *, draw_limit=None, workers=None):
    """Sample full RNG blocks before slicing to keep the same draws across comparisons."""
    from diffusion.highD.data import (
        BackgroundTrajectoryDataset,
        decode_residual_trajectory,
        load_data_bundle,
        make_loader,
        split_rows,
    )
    from diffusion.highD.train import load_checkpoint

    directory = ROOT / "highD"
    config_path = PROJECT_ROOT / "diffusion/highD/config.yaml"
    config = load_yaml(config_path)
    settings = config["evaluation"]
    torch.set_float32_matmul_precision("high")
    model, checkpoint = load_checkpoint(
        directory / "checkpoints/best_background_diffusion.pt", device=device
    )
    model.eval()
    contract = checkpoint["dataset_contract"]
    data = load_data_bundle(config, config_path.parent)
    rows = split_rows(data.arrays, "test")
    loader = make_loader(
        BackgroundTrajectoryDataset(data, rows, contract),
        batch_size=settings["batch_size"],
        shuffle=False,
        workers=settings["num_workers"] if workers is None else workers,
        seed=0,
    )
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    draws, steps = settings["samples_per_condition"], settings["ddim_steps"]
    if draw_limit is not None and not 1 <= draw_limit <= draws:
        raise ValueError(f"Expected between 1 and {draws} draws per condition")
    for i, batch in enumerate(loader):
        condition = batch["condition"].to(device)
        mask = batch["target_mask"].to(device)
        sample = model.sample_ddim(
            condition.repeat_interleave(draws, dim=0),
            mask.repeat_interleave(draws, dim=0),
            inference_steps=steps,
            generator=generator,
        )
        zero = model.sample_ddim(
            condition,
            mask,
            inference_steps=steps,
            initial_noise=torch.zeros_like(mask, dtype=condition.dtype),
        )
        active = (
            batch["target_mask"][:, 0]
            .numpy()
            .reshape(len(condition), 6, 2)[:, :, 0]
            .astype(bool)
        )
        reference = batch["trajectory_reference"].numpy()
        residuals = sample.cpu().numpy().reshape(len(condition), draws, 149, 12)
        samples = decode_residual_trajectory(
            residuals[:, :draw_limit], reference[:, None], active[:, None], contract
        )
        zero = decode_residual_trajectory(
            zero.cpu().numpy(), reference, active, contract
        )
        yield i, len(loader), data.arrays, batch, reference, zero, samples, active


def highd_statistics(device):
    from diffusion.highD.evaluate import _errors

    results = []
    replay_draw_ade = []
    for i, batches, _, batch, reference, zero, samples, active in highd_batches(device):
        draws = samples.shape[1]
        truth = batch["future_states"].numpy()[:, :, 1:, :2]
        ade_mean = _errors(samples.mean(axis=1)[:, None], truth, active)[0][:, 0]
        ade_zero = _errors(zero[:, None], truth, active)[0][:, 0]
        ade_sample = _errors(samples, truth, active)[0]
        pchip = _errors(reference[:, None], truth, active)[0][:, 0]
        pair_sum = np.zeros(len(active))
        for first, second in zip(*np.triu_indices(draws, 1), strict=True):
            distance = np.linalg.norm(samples[:, first] - samples[:, second], axis=-1)
            pair_sum += (distance * active[:, None]).sum(axis=(1, 2), dtype=np.float64)
        distance = pair_sum / (draws * (draws - 1) / 2 * 149 * active.sum(axis=1)).clip(
            min=1
        )
        keep = active.any(axis=1)
        results.append(
            pd.DataFrame(
                {
                    "row_index": batch["row_index"].numpy()[keep],
                    "pchip": pchip[keep],
                    "residual_mean": ade_mean[keep],
                    "residual_zero_latent": ade_zero[keep],
                    "pairwise_distance_m": distance[keep],
                }
            )
        )
        replay_draw_ade.append(ade_sample[keep])
        if (i + 1) % 25 == 0:
            print(f"highD inference batch {i + 1}/{batches}", flush=True)
    table = pd.concat(results, ignore_index=True)
    with np.load(ROOT / "highD/evaluation_per_sequence.npz") as frozen:
        if not np.array_equal(table.row_index, frozen["row_index"]):
            raise ValueError("The highD replay uses a different window roster")
        table["recording_id"] = frozen["recording_id"]
        ade = frozen["sample_ade_m"]
        if not np.allclose(ade, np.concatenate(replay_draw_ade), atol=2.0e-4):
            raise ValueError("The highD replay differs from the frozen draw ADE")
        table["residual_sample_mean"] = ade.mean(axis=1)
        table["residual_single_draw"] = ade[:, 0]
        table["min_ade_k_m"] = ade.min(axis=1)
    table["weight"] = 1
    table["draws"] = ade.shape[1]
    return table


def roundabout_residual_draws(model, scenes, event_ids):
    from diffusion.rounD.ablation import CONDITIONAL_DRAWS
    from hierarchical_world_model.rounD.world_evaluation import scene_seed

    return np.stack([
        model.residuals(scenes, [
            int(np.random.SeedSequence([scene_seed(event_id), j]).generate_state(1, dtype=np.uint64)[0])
            for event_id in event_ids])
        for j in range(CONDITIONAL_DRAWS)])


def roundabout_case_draws(scene, residuals, strength):
    from diffusion.rounD.anchored_ablation import anchored_residual
    from diffusion.rounD.reference import curved_reference

    center = curved_reference(scene, strength * anchored_residual(scene, residuals.mean(axis=0, dtype=np.float32)))
    samples = np.stack([curved_reference(scene, strength * anchored_residual(scene, draw)) for draw in residuals])
    return center, samples


def roundabout_zero_latent(model, scenes):
    from diffusion.rounD.reference import INFERENCE_STEPS, condition

    context, mask = (torch.as_tensor(np.stack(items), device=model.device)
                     for items in zip(*(condition(scene) for scene in scenes)))
    noise = torch.zeros((*mask.shape[:-1], 2), device=model.device, dtype=context.dtype)
    return model.model.sample(context, mask, noise, INFERENCE_STEPS).cpu().numpy() * model.scale


def roundabout_window(job):
    from diffusion.rounD.ablation import graph
    from diffusion.rounD.anchored_ablation import anchored_residual
    from diffusion.rounD.reference import curved_reference
    from normalizing_flow.rounD.conditions import observation, observed_frames
    from process_dataset.rounD.config import HISTORY, N

    event, residuals, zero, strength, check_ade = job
    scene, state, _ = observation(event, graph())
    truth = state[:len(scene.activity), HISTORY:HISTORY + N]
    first, last = scene.activity[1:].T
    frames = np.arange(N)
    visible = observed_frames(event)[1:len(scene.activity), HISTORY:HISTORY + N]
    valid = visible & (frames >= first[:, None]) & (frames <= last[:, None])
    center, samples = roundabout_case_draws(scene, residuals, strength)

    def ade(track):
        return np.linalg.norm(track[1:, :, :2] - truth[1:, :, :2], axis=-1)[valid].mean()

    if not np.isclose(ade(center), check_ade, rtol=1.e-4, atol=2.e-5):
        raise ValueError(f"rounD mean does not reproduce the frozen evidence for {event.event_id}")
    zero_reference = curved_reference(scene, strength * anchored_residual(scene, zero))
    return {"event_id": event.event_id, "residual_single_draw": ade(samples[0]),
            "residual_sample_mean": float(np.mean([ade(sample) for sample in samples])),
            "residual_zero_latent": ade(zero_reference), **sample_metrics(samples, truth, valid)}


def roundabout_statistics(device, workers):
    from diffusion.rounD.ablation import graph
    from diffusion.rounD.reference import References
    from normalizing_flow.rounD.conditions import observation, read_events

    directory = ROOT / "rounD"
    protocol = json.loads((directory / "anchored_test_protocol.json").read_text())
    if protocol["weight_sha256"] != sha256(directory / "reference_diffusion.pt"):
        raise ValueError("The rounD checkpoint differs from the anchored Test receipt")
    strength, supported = protocol["candidates"]["anchored050"]
    if supported:
        raise ValueError("Use the pure anchored mean for the sample comparison")
    pairs = pd.read_csv(directory / "anchored_test_pairs.csv")
    rows = pairs.pivot(index=["event_id", "recording_id"], columns="arm", values="ade_m")
    rows = rows.join(pairs.query("arm == 'pchip'").set_index(["event_id", "recording_id"]).observed_frames.rename("weight"))
    rows = rows.rename(columns={"anchored050": "residual_mean", "anchored_supported050": "deployed_mean_ade_m"})
    events = read_events().query("split == 'test'")
    if len(rows) != protocol["windows"] or set(rows.index.get_level_values("event_id")) != set(events.event_id):
        raise ValueError("The rounD draw and anchored mean must use the same windows")
    center = rows.reset_index().set_index("event_id").residual_mean
    records = [SimpleNamespace(**row) for row in events.to_dict("records")]
    model = References(device)
    jobs = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for pos in range(0, len(records), 64):
            batch = records[pos:pos + 64]
            scenes = [observation(event, graph())[0] for event in batch]
            draws = roundabout_residual_draws(model, scenes, [event.event_id for event in batch])
            zero = roundabout_zero_latent(model, scenes)
            jobs.extend(pool.submit(roundabout_window, (event, draws[:, i], zero[i], strength, center[event.event_id]))
                        for i, event in enumerate(batch))
            if pos % 512 == 0:
                print(f"rounD inference {pos}/{len(records)}", flush=True)
        data = [job.result() for job in jobs]
    return rows.reset_index().merge(pd.DataFrame(data), on="event_id", validate="one_to_one").assign(draws=draws.shape[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("highD", "rounD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    device = select_device(args.device)
    if args.dataset == "highD":
        table = highd_statistics(device)
    else:
        table = roundabout_statistics(device, args.workers).drop(columns="residual_sample_mean")
    path = ROOT / args.dataset / "reference_multidraw_pairs.csv"
    table.to_csv(path, index=False)
    print(path)
