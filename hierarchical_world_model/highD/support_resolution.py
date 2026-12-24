"""Val and controlled quadrature diagnostics for the first NPC-versus-ego geometric conflict check."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from hierarchical_world_model.src.error_trajectories import DT, MODEL_PATH, STEPS, ErrorTrajectoryBank
from hierarchical_world_model.src.motion import lateral_direction, observed_acceleration
from hierarchical_world_model.src.plan_applicability import conflict_scores, forecast_poses
from hierarchical_world_model.src.scene_geometry import paired_rectangle_separation
from tools.artifact_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "results/hierarchical_world_model/highD"
CACHE = PROJECT_ROOT / "natural_dataset/highD/prepared/sequence_cache"
COUNTS = (4, 8, 16, 32, 64, 128)
SUPPORT = 1 / 16
BANK_SEED = 20261015


def sobol_indices(weights, published):
    points = qmc.Sobol(2, scramble=True, seed=BANK_SEED).random_base2(7)
    np.testing.assert_allclose(points[:16], published, atol=1e-7, rtol=0)
    indices = torch.searchsorted(
        weights.float().cumsum(-1).contiguous(),
        torch.tensor(points.T, device=weights.device, dtype=torch.float32)
        .reshape(1, -1)
        .expand(len(weights), -1)
        .contiguous(),
    )
    return indices.clamp_max(31).reshape(len(weights), 2, -1)


def evaluate(context, bank, trajectories, weights, index):
    device = context.current.device
    owned = torch.zeros_like(context.current_valid[:, 1:])
    times = torch.arange(1, STEPS + 1, device=device) * DT
    xy, yaw, group, changing = forecast_poses(context, owned, times)
    acceleration = observed_acceleration(
        context.current, history=context.history, history_valid=context.history_valid, dt=DT
    )
    sign = lateral_direction(context.current, acceleration)
    displacement = xy[:, :, 1:, 1] - context.current[:, None, 1:, 1]
    peak = displacement.gather(1, displacement.abs().argmax(1, keepdim=True)).squeeze(1)
    sign[:, 1:] = torch.where(peak < 0, -1.0, 1.0)
    valid = context.current_valid[:, 1:] & context.current_valid[:, :1]
    ahead = context.current[:, :1, 0] > context.current[:, 1:, 0]
    directed = ahead[:, None] | (changing[:, None] & (displacement.abs() > 0.25))
    rows, slots = (valid & directed.any(1)).nonzero(as_tuple=True)
    estimates = torch.zeros((*valid.shape, len(COUNTS) + 1), device=device, dtype=torch.float64)
    # Enumerate the full empirical product measure. Each representative is one complete trajectory.
    for r, s in zip(rows.split(128), slots.split(128), strict=True):
        if not len(r):
            continue
        i, j = s + 1, torch.zeros_like(s)
        gi, gj = group[r, i], group[r, j]

        def poses(actor, groups):
            errors = trajectories[groups].clone()
            errors[..., 1:] *= sign[r, actor, None, None, None]
            return xy[r, :, actor][:, None] + errors[..., :2], yaw[r, :, actor][:, None] + errors[..., 2]

        pi, hi = poses(i, gi)
        pj, hj = poses(j, gj)
        gap = paired_rectangle_separation(
            pi[:, :, None],
            hi[:, :, None],
            context.vehicle_dimensions[r, i][:, None, None, None],
            pj[:, None],
            hj[:, None],
            context.vehicle_dimensions[r, j][:, None, None, None],
        )
        hits = ((gap <= 0) & directed[r, :, s][:, None, None]).any(-1)
        mass = weights[gi, :, None] * weights[gj, None, :]
        estimates[r, s, 0] = (hits * mass).sum((1, 2))
        draws = hits[torch.arange(len(r), device=device)[:, None], index[gi, 0], index[gj, 1]]
        estimates[r, s, 1:] = draws.double().cumsum(1)[:, [n - 1 for n in COUNTS]] / draws.new_tensor(
            COUNTS, dtype=torch.float64
        )
    # Disable other NPCs as *opponents* by retaining only a single NPC at a time.
    for slot in range(6):
        mask = context.current_valid.clone()
        mask[:, 1:] = False
        mask[:, slot + 1] = valid[:, slot]
        single = SimpleNamespace(**{**vars(context), "current_valid": mask})
        actual, _, _ = conflict_scores(single, owned, bank)
        torch.testing.assert_close(actual[:, slot].double(), estimates[:, slot, 1 + COUNTS.index(16)])
    return estimates[valid].cpu().numpy(), valid.nonzero().cpu().numpy()


def summarize(values):
    exact = values[:, 0]
    positive = exact >= SUPPORT
    rows = []
    for n, approx in zip(COUNTS, values[:, 1:].T, strict=True):
        error = np.abs(approx - exact)
        triggered = approx >= SUPPORT
        rows.append(
            dict(
                draws=n,
                pairs=len(exact),
                positive_pairs=int(positive.sum()),
                nonzero_pairs=int((exact > 0).sum()),
                support_threshold=SUPPORT,
                absolute_error=error.mean(),
                nonzero_absolute_error=error[exact > 0].mean() if (exact > 0).any() else np.nan,
                triggered=int(triggered.sum()),
                any_vote=int((approx > 0).sum()),
                missed=int((positive & ~triggered).sum()),
                extra=int((~positive & triggered).sum()),
            )
        )
    return pd.DataFrame(rows)


def cluster_sizes(weights, groups):
    """Recover integer Train counts, including the denominator of each empirical law."""
    sizes = json.loads((ROOT / "bridge/calibration.json").read_text())["groups"]
    totals = weights.new_tensor([sizes[name] for name in groups], dtype=torch.int64)
    counts = (weights * totals[:, None]).round().long()
    if not torch.equal(counts.sum(1), totals) or (counts < 0).any():
        raise ValueError("Invalid cluster counts")
    torch.testing.assert_close(counts.double() / totals[:, None], weights, atol=1e-14, rtol=0)
    return counts


def certified_grid_gate(pi, pj, dims, counts_i, counts_j):
    """One pair on the grid. A job may skip separated forecasts or stop on a mass bound."""
    # If the two envelopes of centre positions remain farther apart than the
    # sum of circumradii at every instant, no pair of rectangles can intersect.
    delta = torch.maximum(
        pj[..., :2].amin(1) - pi[..., :2].amax(0), pi[..., :2].amin(0) - pj[..., :2].amax(1)
    )
    possible = (delta.amax(-1) <= torch.linalg.vector_norm(dims) + 1e-4).any(-1)
    rows = possible.nonzero().flatten()
    masses, ids = (counts_i[:, None] * counts_j[None]).flatten().sort(descending=True, stable=True)
    total = masses.sum()
    cutoff = (total + 15) // 16
    score = torch.zeros_like(possible, dtype=torch.long)
    tested = torch.zeros_like(score)
    seen = 0
    start = 0
    for end in (16, 32, 64, 128, 256, 512, 1024):
        if not len(rows):
            break
        chosen = ids[start:end]
        left = pi[chosen // len(counts_j)]
        right = pj[rows[:, None], chosen % len(counts_j)]
        separation = paired_rectangle_separation(
            left[..., :2], left[..., 2], dims, right[..., :2], right[..., 2], dims
        )
        hits = (separation <= 0).any(-1)
        score[rows] += (hits * masses[start:end]).sum(-1)
        tested[rows] = end
        seen = seen + masses[start:end].sum()
        undecided = (score[rows] < cutoff) & (score[rows] + total - seen >= cutoff)
        rows = rows[undecided]
        start = end
    if len(rows):
        raise ValueError("Incomplete mass partition")
    return score >= cutoff, tested


def boundary_grid(trajectories, weights, index, counts):
    """Numerical integration stress test on analytic two-vehicle forecasts, not a rollout."""
    device = trajectories.device
    time = torch.arange(1, STEPS + 1, device=device) * DT
    gap = torch.arange(1, 241, device=device) / 20
    speed = torch.arange(1, 11, device=device, dtype=gap.dtype)
    gap, speed = torch.cartesian_prod(gap, speed).T
    dims = trajectories.new_tensor([4.8, 1.8])
    # A straight leader, a braking leader, and an NPC entering the leader's lane.
    for name, own, other, braking, lateral in (
        ("following", 6, 0, 0.0, 0.0),
        ("braking", 6, 1, 2.0, 0.0),
        ("merging", 7, 0, 0.0, 4.0),
    ):
        nominal_i = torch.zeros_like(trajectories[own, 0])
        nominal_i[..., 1] = lateral * (time / time[-1] - 1)
        nominal_i[..., 2] = np.arctan2(lateral / (STEPS * DT), 25.0)
        pi = trajectories[own] + nominal_i
        all_scores, costs, nominal_decisions = [], [], []
        for delta, closing in zip(gap.split(128), speed.split(128), strict=True):
            nominal_j = trajectories.new_zeros((len(delta), STEPS, 3))
            nominal_j[..., 0] = 4.8 + delta[:, None] - closing[:, None] * time - braking * time.square() / 2
            nominal_gap = paired_rectangle_separation(
                nominal_i[..., :2], nominal_i[..., 2], dims, nominal_j[..., :2], nominal_j[..., 2], dims
            )
            nominal_decisions.append((nominal_gap <= 0).any(-1))
            pj = trajectories[other][None] + nominal_j[:, None]
            separation = paired_rectangle_separation(
                pi[None, :, None, :, :2],
                pi[None, :, None, :, 2],
                dims,
                pj[:, None, :, :, :2],
                pj[:, None, :, :, 2],
                dims,
            )
            hits = (separation <= 0).any(-1)
            mass = weights[own, :, None] * weights[other, None, :]
            exact = (hits * mass).sum((1, 2))
            selected, tested = certified_grid_gate(pi, pj, dims, counts[own], counts[other])
            pair_counts = counts[own, :, None] * counts[other, None, :]
            oracle = (hits * pair_counts).sum((1, 2)) * 16 >= pair_counts.sum()
            torch.testing.assert_close(oracle, selected)
            torch.testing.assert_close(oracle, exact >= SUPPORT)
            costs.append(tested)
            draws = hits[:, index[own, 0], index[other, 1]].double()
            all_scores.append(torch.stack([exact] + [draws[:, :n].mean(1) for n in COUNTS], 1))
        scores = torch.cat(all_scores).cpu().numpy()
        table = summarize(scores).assign(condition=name)
        positive = scores[:, 0] >= SUPPORT
        nominal = torch.cat(nominal_decisions).cpu().numpy()
        checks = torch.cat(costs).cpu().numpy()
        cost = dict(
            condition=name,
            pairs=len(checks),
            mismatches=0,
            nominal_missed=int((positive & ~nominal).sum()),
            nominal_extra=int((~positive & nominal).sum()),
            mean_sat_pairs=checks.mean(),
            exhaustive_sat_pairs=1024,
            total_sat_pairs=checks.sum(),
            **{f"stop_{k}": int((checks == k).sum()) for k in [0, 16, 32, 64, 128, 256, 512, 1024]},
        )
        yield table, cost


def controlled(bank, trajectories, weights, index):
    """Score tracker prefixes before any terminal event, with no policy re-execution."""
    folder = ROOT / "evidence/interaction/controlled"
    scores = []
    for condition in ("natural", "intervention"):
        series = []
        for path in sorted((folder / "source").glob("*.npz")):
            with (
                np.load(path) as inputs,
                np.load(folder / "runs/tracker" / str(BANK_SEED) / path.name) as run,
            ):
                valid = inputs["agent_valid"][:25]
                states = run[f"{condition}_states"]
                history = np.concatenate((inputs["agent_states"][:25], states))
                masks = np.concatenate((valid, np.repeat(valid[-1:], len(states), axis=0)))
                terminal = (run[f"{condition}_crashed"] | run[f"{condition}_offroad"]).any(axis=1)
                stop = int(np.flatnonzero(terminal)[0] + 1) if terminal.any() else len(states)
                plan = np.concatenate((history[24:25, 1:, :2], inputs["reference_positions"]))
                features = {
                    k: inputs[k] for k in ("map_polylines", "map_polyline_valid", "vehicle_dimensions")
                }
                for t in range(0, min(stop, len(plan) - STEPS), 5):
                    series.append(
                        dict(
                            **features,
                            history=history[t : t + 25],
                            history_valid=masks[t : t + 25],
                            planned_current_xy=plan[t],
                            planned_path_xy=plan[t + 1 : t + 1 + STEPS],
                        )
                    )
        fields = {
            k: torch.as_tensor(np.stack([x[k] for x in series]), device=weights.device) for k in series[0]
        }
        context = SimpleNamespace(
            **fields,
            current=fields["history"][:, -1],
            current_valid=fields["history_valid"][:, -1],
            response_index=0,
        )
        values, _ = evaluate(context, bank, trajectories, weights, index)
        scores.append(summarize(values).assign(condition=condition, prefixes=len(series)))
    return pd.concat(scores)


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = ErrorTrajectoryBank.load(MODEL_PATH).to(device)
    with np.load(MODEL_PATH) as f:
        trajectories = torch.as_tensor(f["trajectories"], device=device, dtype=torch.float32)
        weights = torch.as_tensor(f["weights"], device=device, dtype=torch.float64)
        index = sobol_indices(weights, f["points"])
        counts = cluster_sizes(weights, f["groups"])
    samples, costs = zip(*boundary_grid(trajectories, weights, index, counts), strict=True)
    pd.DataFrame(costs).to_csv(ROOT / "bridge/support_certificate.csv", index=False)
    grid = pd.concat(samples)
    grid.to_csv(ROOT / "bridge/support_boundary_grid.csv", index=False)
    checks = controlled(bank, trajectories, weights, index)
    checks.to_csv(ROOT / "bridge/support_controlled.csv", index=False)
    print(checks.to_string(index=False))
    arrays = {
        name: np.load(CACHE / f"{name}.npy", mmap_mode="r")
        for name in (
            "sequence_id",
            "agent_states",
            "agent_valid",
            "split_index",
            "vehicle_dimensions",
            "map_polylines",
            "map_polyline_valid",
        )
    }
    val = np.flatnonzero(arrays["split_index"] == 1)
    with np.load(ROOT / "diffusion_plans/val/positions.npz") as f:
        np.testing.assert_array_equal(f["sequence_id"], arrays["sequence_id"][val])
        plans = f["positions"]
    scores, recordings = [], []
    for start in range(0, len(val), 256):
        subset = val[start : start + 256]
        features = {
            k: torch.as_tensor(arrays[k][subset], device=device)
            for k in ("vehicle_dimensions", "map_polylines", "map_polyline_valid")
        }
        history = torch.tensor(arrays["agent_states"][subset, :25], device=device)
        valid = torch.tensor(arrays["agent_valid"][subset, :25], device=device)
        context = SimpleNamespace(
            **features,
            current=history[:, -1],
            current_valid=valid[:, -1],
            history=history,
            history_valid=valid,
            response_index=0,
            planned_current_xy=history[:, -1, 1:, :2],
            planned_path_xy=torch.tensor(plans[start : start + len(subset)], device=device),
        )
        values, positions = evaluate(context, bank, trajectories, weights, index)
        scores.append(values)
        recordings.extend(int(name.split("_")[1]) for name in arrays["sequence_id"][subset[positions[:, 0]]])
    values = np.concatenate(scores)
    summary = summarize(values)
    parts = [
        summarize(values[np.asarray(recordings) == rec]).assign(recording=rec)
        for rec in sorted(set(recordings))
    ]
    pd.concat(parts).to_csv(ROOT / "bridge/support_by_recording.csv", index=False)
    summary.assign(val_windows=len(val), recordings=len(parts)).to_csv(
        ROOT / "bridge/support_resolution.csv", index=False
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
