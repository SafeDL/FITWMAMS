"""Replay original 16-draw RNG blocks, score and qualify only the first eight."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from diffusion.comparison.distribution_score import scores
from diffusion.comparison.multidraw import PROJECT_ROOT, ROOT, load_yaml
from diffusion.highD import data as source
from diffusion.highD.evaluate import _errors
from diffusion.highD.train import load_checkpoint
from hierarchical_world_model.src import qualification as q
from hierarchical_world_model.src.scene_geometry import SceneGeometry


def qualify(job):
    initial, active, size, tracks, maps, masks = job
    s = load_yaml(PROJECT_ROOT / "hierarchical_world_model/config.yaml")
    tracking = q.TrackingConfig(**s["tracking"])
    cfg = q.WorldModelConfig(**s["dynamics"])
    n, k = tracks.shape[:2]
    references = q.tracking_reference(
        initial[:, 1:, :2].repeat(k, axis=0),
        tracks.reshape(n * k, 149, 6, 2),
        dt=cfg.dt_s,
        window=tracking.derivative_window,
    )
    state = torch.as_tensor(initial[:, 1:].repeat(k, axis=0), dtype=torch.float64)
    present = torch.as_tensor(active.repeat(k, axis=0))
    dynamics = q.KinematicTrafficDynamics(
        q.DynamicsConfig(
            speed_max_mps=q.HIGHD_INTEGRATION_SPEED_MAX_MPS,
            acceleration_min_mps2=cfg.min_acceleration_mps2,
            acceleration_max_mps2=cfg.max_acceleration_mps2,
        )
    )
    states = [state.numpy().copy()]
    for ref in torch.as_tensor(references).transpose(0, 1)[:-1]:
        action = q.tracking_actions(
            state.float(),
            ref,
            tracking,
            min_acceleration=cfg.min_acceleration_mps2,
            max_acceleration=cfg.max_acceleration_mps2,
            max_yaw_rate=cfg.max_yaw_rate_rps,
        )
        state = dynamics.step(state, action.double(), present, cfg.dt_s)
        states.append(state.numpy().copy())
    states = np.stack(states, axis=1).reshape(n, k, 150, 6, 6)
    output = []
    for i in range(n):
        keep = active[i]
        valid = np.r_[True, keep]
        g = SceneGeometry.from_map_polylines(maps[i], masks[i])
        initial_bad = any(q.initial_state_geometry(initial[i], valid, size[i], g))
        dims = size[i, 1:]
        ref = references[i * k : (i + 1) * k]
        span = q.rectangle_lateral_span(ref[..., 3], dims)
        invalid = (
            g.offroad(ref[..., :2], vehicle_width_m=span)
            | (ref[..., 2] > 70)
            | (ref[..., 4] < cfg.min_acceleration_mps2)
            | (ref[..., 4] > cfg.max_acceleration_mps2)
            | (np.abs(ref[..., 5]) > cfg.max_yaw_rate_rps)
        )
        x = states[i]
        span = q.rectangle_lateral_span(np.arctan2(x[..., 3], x[..., 2]), dims)
        road = g.boundary_clearance(x[..., :2], vehicle_width_m=span) < 0
        pair = np.triu(keep[:, None] & keep[None, :], 1)
        bad = (
            (invalid[:, :, keep] | road[:, :, keep]).any((1, 2))
            | initial_bad
            | ~np.isfinite(ref).all((1, 2, 3))
        )
        if pair.any():
            bad |= (q.initial_state_separation(x, dims)[:, :, pair] <= 0).any((1, 2))
            bad |= (
                q.initial_state_collision_envelope(x[:, 1:-1], dims, cfg.dt_s)[
                    :, :, pair
                ]
                <= 0
            ).any((1, 2))
        if i == 0:
            j = n % k
            original = q.reference_qualification(
                initial[i],
                valid,
                size[i],
                g,
                tracks[i, j],
                tracking_config=tracking,
                dynamics_config=cfg,
            )
            if original["qualified"] == bad[j]:
                raise ValueError("batched qualification differs")
        output.append(~bad)
    return np.stack(output)


@torch.inference_mode()
def replay():
    directory = ROOT / "highD"
    config_path = PROJECT_ROOT / "diffusion/highD/config.yaml"
    config = load_yaml(config_path)
    spec = config["evaluation"]
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    data = source.load_data_bundle(config, config_path.parent)
    rows = source.split_rows(data.arrays, "test")
    model, checkpoint = load_checkpoint(
        directory / "checkpoints/best_background_diffusion.pt", device=device
    )
    model.eval()
    contract = checkpoint["dataset_contract"]
    loader = source.make_loader(
        source.BackgroundTrajectoryDataset(data, rows, contract),
        batch_size=spec["batch_size"],
        shuffle=False,
        workers=0,
        seed=0,
    )
    random = torch.Generator(device=device).manual_seed(spec["seed"])
    draws = spec["samples_per_condition"]
    for i, b in enumerate(loader):
        cond = b["condition"].to(device)
        mask = b["target_mask"].to(device)
        raw = model.sample_ddim(
            cond.repeat_interleave(draws, dim=0),
            mask.repeat_interleave(draws, dim=0),
            inference_steps=spec["ddim_steps"],
            generator=random,
        )
        zero = model.sample_ddim(
            cond,
            mask,
            inference_steps=spec["ddim_steps"],
            initial_noise=torch.zeros_like(mask, dtype=cond.dtype),
        )
        active = (
            b["target_mask"][:, 0]
            .numpy()
            .reshape(len(cond), 6, 2)[:, :, 0]
            .astype(bool)
        )
        pchip = b["trajectory_reference"].numpy()
        samples = source.decode_residual_trajectory(
            raw.cpu().numpy().reshape(len(cond), draws, 149, 12)[:, :8],
            pchip[:, None],
            active[:, None],
            contract,
        )
        zero = source.decode_residual_trajectory(
            zero.cpu().numpy(), pchip, active, contract
        )
        tracks = np.concatenate([pchip[:, None], zero[:, None], samples], axis=1)
        yield i, len(loader), data.arrays, b, tracks, active


def main():
    directory = ROOT / "highD"
    original = pd.read_csv(directory / "position_scores.csv")
    results = []
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(int, range(5)))
        pending = deque()
        for i, batches, arrays, b, tracks, active in replay():
            samples = tracks[:, 2:]
            pchip = tracks[:, 0]
            ade = _errors(tracks, b["future_states"].numpy()[:, :, 1:, :2], active)[0]
            a, c = np.triu_indices(8, 1)
            dist = _errors(samples[:, a] - samples[:, c], np.zeros_like(pchip), active)[
                0
            ].mean(1)
            keep = active.any(1)
            index = b["row_index"].numpy()[keep]
            result = pd.DataFrame(
                {
                    "row_index": index,
                    "pchip": ade[keep, 0],
                    "residual_zero_latent": ade[keep, 1],
                    "residual_single_draw": ade[keep, 2],
                    "residual_sample_mean": ade[keep, 2:].mean(1),
                    "pairwise_distance_m": dist[keep],
                    "draws": 8,
                    "weight": 1,
                }
            )
            job = (
                b["c0_states"].numpy()[keep],
                active[keep],
                arrays["vehicle_dimensions"][index],
                tracks[keep],
                arrays["map_polylines"][index],
                arrays["map_polyline_valid"][index],
            )
            pending.append((result, pool.submit(qualify, job)))
            while len(pending) > 9 or (i == batches - 1 and pending):
                t, future = pending.popleft()
                t[["pass_pchip", "pass_zero", *[f"pass_{j}" for j in range(8)]]] = (
                    future.result()
                )
                results.append(t)
            if i % 10 == 0:
                print(i, batches, flush=True)
    t = pd.concat(results, ignore_index=True)
    assert len(t) == 9841 and t.row_index.equals(original.row_index)
    for key in ("pchip", "residual_zero_latent", "residual_single_draw"):
        np.testing.assert_allclose(t[key], original[key], atol=2e-4)
    t["recording_id"] = original.recording_id
    scores(t).to_csv(directory / "eight_draws.csv", index=False)


if __name__ == "__main__":
    main()
