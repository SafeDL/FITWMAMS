"""Read the frozen eight-candidate comparison and replay its median signed cases."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from diffusion.comparison.case_evidence import (
    CASE_NAMES,
    CURVED_DATASETS,
    ROOT,
    curved_case_inputs,
    evidence_directory,
    reference_pairs,
    roundabout_case_inputs,
)
from diffusion.exid_ind.evaluation import SINGLE
from tools.artifact_paths import PROJECT_ROOT

DATASETS = ("highD", *CURVED_DATASETS)
DRAW_COUNT = 8
CASE_FILE = "diagnostic_case_frames.csv"


def highd_pairs(directory):
    pairs = pd.read_csv(directory / "pchip_reference_pairs.csv")
    with np.load(directory / "evaluation_per_sequence.npz") as data:
        if not all(np.array_equal(pairs[key], data[key]) for key in ("row_index", "recording_id")):
            raise ValueError("highD PCHIP and diffusion windows are not aligned")
        draws = data["sample_ade_m"]
        if draws.shape[1] < DRAW_COUNT or not np.allclose(pairs.residual, draws.mean(axis=1), atol=2.e-7):
            raise ValueError("highD PCHIP comparison differs from the frozen draw archive")
    return pairs.assign(**{SINGLE: draws[:, 0]}, min_ade_k_m=draws[:, :DRAW_COUNT].min(axis=1), draws=DRAW_COUNT)


def diagnostic_pairs(dataset):
    pairs = highd_pairs(ROOT / dataset) if dataset == "highD" else reference_pairs(dataset)
    metrics = pairs[["pchip", SINGLE, "min_ade_k_m"]].to_numpy()
    if not np.isfinite(metrics).all() or (metrics < 0).any() or (pairs.weight <= 0).any():
        raise ValueError(f"Invalid ADE or NPC support for {dataset}")
    if (metrics[:, 2] > metrics[:, 1] + 2.e-6).any():
        raise ValueError(f"The best of eight for {dataset} must include the first draw")
    return pairs


def diagnostic_cases(pairs):
    delta = pairs[SINGLE] - pairs.pchip
    groups = (delta[delta < 0], delta[delta > 0])
    return {name: next(pairs.loc[[(group - group.median()).abs().idxmin()]].itertuples(index=False))
            for name, group in zip(CASE_NAMES, groups, strict=True) if len(group)}


def error_frames(dataset, case_name, case, target, baseline, samples, visible, initial_frame):
    """Reduce over all observed NPCs at each frame, retaining their support."""
    errors = np.linalg.norm(np.concatenate((baseline[None], samples), axis=0) - target[None], axis=-1)
    if len(samples) != case.draws:
        raise ValueError(f"Expected {case.draws} draws, received {len(samples)}")
    means = errors[:, visible].mean(axis=1)
    expected = [case.pchip, getattr(case, SINGLE), case.min_ade_k_m]
    if not np.allclose([means[0], means[1], means[1:].min()], expected, atol=2.e-4, rtol=1.e-4):
        raise ValueError(f"{dataset} diagnostic replay differs from the frozen paired ADE: {case}")
    count = visible.sum(axis=0)
    sums = np.where(visible[None], errors, 0.0).sum(axis=1)
    per_frame = np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)
    if dataset == "highD":
        identity = f"row {case.row_index}"
    elif dataset == "rounD":
        identity = case.event_id
    else:
        identity = f"{case.recording_id:02d}:{case.ego_id}:{case.frame}"
    return pd.DataFrame({
        "case": case_name, "window_id": identity, "recording_id": case.recording_id,
        "time_s": (np.arange(len(count)) + initial_frame) / 25,
        "observed_npcs": count, "pchip_error_m": per_frame[0], "draw_error_m": per_frame[1],
        "draw_min_error_m": per_frame[1:].min(axis=0), "draw_max_error_m": per_frame[1:].max(axis=0),
        "window_pchip_ade_m": case.pchip, "window_draw_ade_m": getattr(case, SINGLE),
        "window_best_ade_m": case.min_ade_k_m,
    })


def highd_case(case, truth, reference, samples, active, name):
    visible = np.broadcast_to(active[:, None], (len(active), len(truth)))
    return error_frames("highD", name, case, truth.transpose(1, 0, 2), reference.transpose(1, 0, 2),
                        samples[:case.draws].transpose(0, 2, 1, 3), visible, 1)


def highd_replay(cases, device):
    from torch.utils.data import default_collate

    from diffusion.highD.data import (
        BackgroundTrajectoryDataset,
        decode_residual_trajectory,
        load_data_bundle,
        split_rows,
    )
    from diffusion.highD.train import load_checkpoint
    from hierarchical_world_model.src.core.utils import load_yaml

    config_path = PROJECT_ROOT / "diffusion/highD/config.yaml"
    config = load_yaml(config_path)
    settings = config["evaluation"]
    model, checkpoint = load_checkpoint(ROOT / "highD/checkpoints/best_background_diffusion.pt", device=device)
    model.eval()
    torch.set_float32_matmul_precision("high")
    bundle = load_data_bundle(config, config_path.parent)
    rows = split_rows(bundle.arrays, "test")
    contract = checkpoint["dataset_contract"]
    dataset = BackgroundTrajectoryDataset(bundle, rows, contract)
    index = {int(row): i for i, row in enumerate(rows)}
    batch_size, draws = settings["batch_size"], settings["samples_per_condition"]
    requested = {index[case.row_index] // batch_size for case in cases.values()}
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    selected = {}
    for batch_index in range(max(requested, default=-1) + 1):
        start = batch_index * batch_size
        stop = min(start + batch_size, len(dataset))
        # The archive used one noise call per batch. Advance that exact stream even
        # for batches that do not require model inference.
        noise = torch.randn((draws * (stop - start), model.config.horizon_steps, model.config.target_dim),
                            device=device, generator=generator)
        if batch_index not in requested:
            continue
        batch = default_collate([dataset[i] for i in range(start, stop)])
        condition = batch["condition"].to(device).repeat_interleave(draws, dim=0)
        mask = batch["target_mask"].to(device).repeat_interleave(draws, dim=0)
        residual = model.sample_ddim(condition, mask, initial_noise=noise, inference_steps=settings["ddim_steps"])
        active = batch["target_mask"][:, 0].numpy().reshape(stop - start, -1, 2)[:, :, 0].astype(bool)
        reference = batch["trajectory_reference"].numpy()
        samples = decode_residual_trajectory(residual.cpu().numpy().reshape(stop - start, draws, *noise.shape[1:]),
                                             reference[:, None], active[:, None], contract)
        for case in cases.values():
            local = index[case.row_index] - start
            if 0 <= local < stop - start:
                truth = batch["future_states"][local, :, 1:, :2].numpy()
                selected[case.row_index] = (truth, reference[local], samples[local], active[local])
    return [highd_case(case, *selected[case.row_index], name) for name, case in cases.items()]


def write_cases(directory: Path, tables):
    path = directory / CASE_FILE
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["case"])
    table.to_csv(path, index=False)
    return path


@torch.inference_mode()
def replay(dataset, device):
    cases = diagnostic_cases(diagnostic_pairs(dataset))
    if dataset == "highD":
        tables = highd_replay(cases, device)
    else:
        inputs = roundabout_case_inputs(cases.values(), device) if dataset == "rounD" else curved_case_inputs(dataset, cases.values(), device)
        tables = []
        for (name, case), data in zip(cases.items(), inputs, strict=True):
            scene, truth, _, observed, reference, _, samples = data
            first, last = scene.activity[1:].T
            frames = np.arange(truth.shape[1])
            visible = observed[1:] & (frames >= first[:, None]) & (frames <= last[:, None])
            tables.append(error_frames(dataset, name, case, truth[1:, :, :2], reference[1:, :, :2],
                                       np.asarray(samples)[:, 1:, :, :2], visible, 0))
    return write_cases(evidence_directory(dataset), tables)


if __name__ == "__main__":
    from normalizing_flow.shared.utils import select_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, action="append", dest="datasets")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for dataset in args.datasets or DATASETS:
        print(replay(dataset, select_device(args.device)), flush=True)
