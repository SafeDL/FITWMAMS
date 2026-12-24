"""Fit freezeable NPC and empirical trajectory support from Train observations."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hierarchical_world_model.rounD.world import (
    FORECAST_FRAMES,
    forward,
    leader_for,
    merge_gap,
    tangent,
)
from normalizing_flow.rounD.conditions import observation, observed_frames, read_events
from process_dataset.rounD.config import HISTORY, RESULTS, SEED, WORK, N
from process_dataset.rounD.road import RoundaboutRoadGraph
from process_dataset.shared.geometry import wrap


def extract(recording, rows):
    graph = RoundaboutRoadGraph()
    circulating = frozenset(graph.circulating)
    keys, actions, errors, gap_samples = set(), [], [], []
    rng = np.random.default_rng(SEED + recording)
    for row in rows.itertuples(index=False):
        scene, state, _ = observation(row, graph)
        count = len(scene.paths)
        observed = state[:count, HISTORY:HISTORY + N]
        present = observed_frames(row)[:count, HISTORY:]
        track = list(map(int, row.track_ids.split()))
        for i, path in enumerate(scene.paths):
            for k in range(0, N - FORECAST_FRAMES[-1], 10):
                key = (track[i], k + row.frame)
                if key in keys or not present[i, k:k + FORECAST_FRAMES[-1] + 1].all():
                    continue
                keys.add(key)
                pos = observed[:, k]
                speed = np.linalg.norm(pos[:, 3:5], axis=1)
                state_now = np.column_stack((pos[:, :3], speed, pos[:, 5]))
                self_state = state_now[i]
                obs = observed[i, k + FORECAST_FRAMES, :3]
                predicted = forward(path, self_state)
                polar = tangent(predicted[:, 2])
                delta = obs[:, :2] - predicted[:, :2]
                error = np.column_stack((np.sum(delta * polar, -1), delta[:, 1] * polar[:, 0] - delta[:, 0] * polar[:, 1],
                                         wrap(obs[:, 2] - predicted[:, 2])))
                if rng.random() < .14:
                    errors.append(error)
                other = (np.arange(count) != i) & present[:, k]
                distance, arrival, _ = merge_gap(path, self_state, [p for j, p in enumerate(scene.paths) if other[j]],
                                                 state_now[other], circulating)
                speed_leader, gap = leader_for(path, self_state, state_now[other], scene.size[other], scene.size[i])
                after = observed[i, k + 5, 5]
                acc = np.median(observed[i, k:k + 10, 5])
                if 2.5 <= distance < 18 and np.isfinite(arrival) and speed[i] >= 1.:
                    # Binary action proxy for gap acceptance using forward arrival
                    # and braking observed after the decision frame.
                    delay = abs(arrival - max(0., distance - 1.5) / max(speed[i], 2.))
                    gap_samples.append([delay, int(after >= -.65), distance, speed[i], float(after)])
                if (not np.isfinite(arrival) or arrival > 4) and speed[i] > 2:
                    actions.append([speed[i], speed_leader, gap, float(acc)])
    return (np.array(actions).reshape(-1, 4), np.array(errors).reshape(-1, len(FORECAST_FRAMES), 3),
            np.array(gap_samples).reshape(-1, 5))


def gap_errors(gaps, cutoffs):
    accepted = gaps[:, 1].astype(bool)
    if len(accepted) < 30 or len(np.unique(accepted)) != 2:
        raise ValueError("Insufficient observed entry decisions for gap calibration")
    return np.array([.5 * (((gaps[:, 0] >= x) & ~accepted).mean() / (~accepted).mean()
                           + ((gaps[:, 0] < x) & accepted).mean() / accepted.mean()) for x in cutoffs])


def fit():
    rows = read_events()
    train = [(int(i), part) for i, part in rows[rows.split == "train"].groupby("recording_id")]
    val = [(int(i), part) for i, part in rows[rows.split == "val"].groupby("recording_id")]
    with ProcessPoolExecutor(max_workers=15) as pool:
        observed = list(pool.map(extract, *zip(*train)))
        val_gaps = np.concatenate([result[2] for result in pool.map(extract, *zip(*val))])
    actions, errors, gaps = (np.concatenate(part) for part in zip(*observed))
    speed, leader, gap, acc = actions.T
    def loss(parameters):
        v0, a, b, time, s0 = parameters
        desired = s0 + np.maximum(0, speed * time + speed * (speed - leader) / (2 * np.sqrt(a * b)))
        expected = np.clip(a * (1 - (speed / v0) ** 4 - (desired / np.maximum(.25, gap)) ** 2), -7., 4.)
        return np.clip(expected - acc, -8., 8.)

    fit = least_squares(loss, [11., 1.4, 2.0, 1.0, 1.5], bounds=([6., .4, .8, .3, .4], [18., 3., 5., 2.5, 4.]),
                        loss="soft_l1", max_nfev=100)
    cutoffs = np.linspace(.8, 3.4, 27)
    cost = gap_errors(gaps, cutoffs)
    val_cost = gap_errors(val_gaps, cutoffs)
    candidates = cost <= cost.min() + .02
    selected = int(np.argmin(np.where(candidates, val_cost + .25 * cost, np.inf)))
    gap_cut = float(cutoffs[selected])
    order = np.argsort(np.linalg.norm(errors[..., :2], axis=-1).max(axis=-1))
    # Preserve whole multivariate error trajectories and the temporal dependence
    # within each draw. Pair the two marginals by a fixed permutation.
    representatives = errors[order[np.minimum(((np.arange(16) + .5) * len(errors) / 16).astype(int), len(errors) - 1)]]
    shuffled = representatives[np.random.default_rng(SEED + 81).permutation(16)]
    library = np.stack((representatives, shuffled), axis=1)
    directory = RESULTS / "world_assets"
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gaps, columns=["delay_s", "accepted_proxy", "distance_m", "speed_mps", "acceleration_mps2"]).to_csv(
        directory / "gap_train_observations.csv", index=False)
    pd.DataFrame({"cutoff_s": cutoffs, "train_balanced_error": cost, "val_balanced_error": val_cost,
                  "candidate": candidates}).to_csv(directory / "gap_train_fit.csv", index=False)
    np.savez_compressed(WORK / "npc_calibration.npz", parameters=[*fit.x, gap_cut], errors=library,
                        train_recordings=[i for i, _ in train], val_recordings=[i for i, _ in val],
                        actions=len(actions), error_trajectories=len(errors),
                        gap_observations=len(gaps), gap_balanced_error=cost[selected],
                        val_gap_observations=len(val_gaps), val_gap_balanced_error=val_cost[selected],
                        idm_mae=np.mean(np.abs(fit.fun)))
    print("NPC Fit", fit.x, gap_cut, len(actions), len(gaps), len(errors), flush=True)


if __name__ == "__main__":
    fit()
