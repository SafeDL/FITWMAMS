"""Independent recording-level diagnostics for risk-driven event construction."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from tools.evt import fit_evt_model

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/risk_construction"
SEED = 20260926
TARGET_PROBABILITIES = (0.02, 0.01, 0.005, 0.002, 0.001)
BOOTSTRAP_REPLICATES = 200
INTERVAL_REPLICATES = 10000
METHODS = ("random", "ttc", "peak", "envelope_evt")
DISPLAY_NAMES = {
    "random": "Random",
    "ttc": "Minimum TTC",
    "peak": "Envelope peak",
    "envelope_evt": "Envelope + exposure / POT",
}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def fit_evaluation_evt(values):
    # Match the released estimator; the inner IID bootstrap is deliberately off.
    return fit_evt_model(
        values,
        return_periods=(50, 100, 200, 500, 1000),
        min_exceedances=200,
        max_tail_fraction=0.20,
        max_threshold_candidates=400,
        min_threshold_exceedance_rate=0.01,
        bootstrap_samples=0,
        random_seed=SEED,
    )


def recording_bootstrap_values(frame, recordings):
    return np.concatenate(
        [frame.loc[frame.recording_id == recording, "event_risk"].to_numpy()
         for recording in recordings]
    )


def _bootstrap_fit(job):
    replicate, blocks, draws = job
    model = fit_evaluation_evt(np.concatenate([blocks[index] for index in draws]))
    return {
        "replicate": replicate,
        "u": model.u,
        "xi": model.xi,
        "beta": model.beta,
        "tail_fraction": model.exceedance_rate,
        "sampled_recording_indices": json.dumps(draws.tolist()),
        **model.return_levels,
    }


def cluster_rate_interval(numerators, denominators, *, seed=SEED):
    numerators = np.asarray(numerators, float)
    denominators = np.asarray(denominators, float)
    draws = np.random.default_rng(seed).integers(
        len(numerators), size=(INTERVAL_REPLICATES, len(numerators))
    )
    total = denominators[draws].sum(axis=1)
    values = numerators[draws].sum(axis=1) / np.maximum(total, 1)
    return np.quantile(values[total > 0], (0.025, 0.975)).tolist()


def run_evt_validation(*, workers=8):
    from ads.common.instances import file_hash

    RESULTS.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results/evt/natural_segments.csv"
    events = pd.read_csv(ROOT / "results/evt/event_bank/events.csv")
    frame = pd.read_csv(source)[["segment_id", "recording_id", "event_risk"]]
    frame = frame.merge(
        events[["event_id", "split"]], left_on="segment_id", right_on="event_id",
        validate="one_to_one",
    )
    fit = frame.loc[frame.split != "test"]
    heldout = frame.loc[frame.split == "test"]
    protocol = {
        "seed": SEED,
        "fit_recordings": sorted(fit.recording_id.unique().astype(int).tolist()),
        "heldout_recordings": sorted(heldout.recording_id.unique().astype(int).tolist()),
        "fit_events": len(fit),
        "heldout_events": len(heldout),
        "target_probabilities": list(TARGET_PROBABILITIES),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_unit": "recording; resample complete recordings with replacement",
        "bootstrap_refit": "repeat the complete 400-candidate threshold scan and GPD MLE",
        "calibration_interval": "95% heldout recording percentile bootstrap; fitted thresholds fixed",
        "production_evt_sha256": file_hash(ROOT / "results/evt/evt_model.json"),
        "source_segments_sha256": file_hash(source),
        "event_bank_sha256": file_hash(ROOT / "results/evt/event_bank/events.csv"),
        "implementation_sha256": file_hash(Path(__file__)),
        "production_assets_modified": False,
        "threshold_tuning_on_heldout_recordings": False,
    }
    protocol_path = RESULTS / "evt_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("The frozen EVT evaluation protocol changed")
    write_json(protocol_path, protocol)
    values = fit.event_risk.to_numpy(float)
    model = fit_evaluation_evt(values)
    pd.DataFrame(model.threshold_candidates).to_csv(
        RESULTS / "evaluation_threshold_scan.csv", index=False
    )
    calibration, recording_rows = [], []
    for alpha in TARGET_PROBABILITIES:
        thresholds = {
            "pot_gpd": model.return_level(1 / alpha),
            "empirical_quantile": float(np.quantile(values, 1 - alpha)),
        }
        for method, threshold in thresholds.items():
            group = heldout.assign(exceeded=heldout.event_risk > threshold).groupby(
                "recording_id"
            ).agg(exceedances=("exceeded", "sum"), events=("exceeded", "size"))
            rate = float(group.exceedances.sum() / group.events.sum())
            interval = cluster_rate_interval(group.exceedances, group.events)
            calibration.append({
                "method": method, "target_probability": alpha, "threshold": threshold,
                "heldout_exceedances": int(group.exceedances.sum()),
                "heldout_events": len(heldout), "observed_probability": rate,
                "absolute_error": abs(rate - alpha), "signed_error": rate - alpha,
                "observed_ci95_lower": interval[0], "observed_ci95_upper": interval[1],
                "gpd_branch": bool(threshold > model.u),
            })
            recording_rows.extend(
                {"method": method, "target_probability": alpha, "threshold": threshold,
                 "recording_id": int(recording), "exceedances": int(row.exceedances),
                 "events": int(row.events)}
                for recording, row in group.iterrows()
            )
    pd.DataFrame(calibration).to_csv(RESULTS / "tail_calibration.csv", index=False)
    pd.DataFrame(recording_rows).to_csv(RESULTS / "tail_calibration_by_recording.csv", index=False)
    summary = {
        **protocol,
        "fit": {"u": model.u, "xi": model.xi, "beta": model.beta,
                "tail_fraction": model.exceedance_rate, "tail_events": int((values > model.u).sum()),
                "return_levels": model.return_levels},
        "calibration": calibration,
        "mean_absolute_calibration_error": {
            name: float(np.mean([row["absolute_error"] for row in calibration if row["method"] == name]))
            for name in ("pot_gpd", "empirical_quantile")
        },
        "bootstrap_status": "running",
    }
    write_json(RESULTS / "evt_validation.json", summary)
    print(json.dumps({"evt_fit": summary["fit"], "calibration": summary["mean_absolute_calibration_error"]}), flush=True)
    blocks = [group.event_risk.to_numpy(float) for _, group in fit.groupby("recording_id", sort=True)]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(blocks), size=(BOOTSTRAP_REPLICATES, len(blocks)))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(
            _bootstrap_fit, [(i, blocks, draw) for i, draw in enumerate(draws)]
        ):
            rows.append(row)
            if len(rows) % 10 == 0:
                pd.DataFrame(rows).to_csv(RESULTS / "recording_bootstrap.csv", index=False)
                print(f"EVT recording bootstrap {len(rows)}/{BOOTSTRAP_REPLICATES}", flush=True)
    samples = pd.DataFrame(rows)
    samples.to_csv(RESULTS / "recording_bootstrap.csv", index=False)
    summary["bootstrap_status"] = "complete"
    summary["parameter_ci95"] = {
        name: np.quantile(samples[name], (0.025, 0.5, 0.975)).tolist()
        for name in ("u", "xi", "beta", "tail_fraction", "z100", "z1000")
    }
    summary["production_evt_unchanged"] = protocol["production_evt_sha256"] == file_hash(ROOT / "results/evt/evt_model.json")
    write_json(RESULTS / "evt_validation.json", summary)
    return summary


def minimum_following_ttc(states, valid, dimensions):
    """Minimum constant-velocity front TTC over the logged 150-frame event."""
    states, valid, dimensions = np.asarray(states), np.asarray(valid), np.asarray(dimensions)
    dx = states[..., 1:, 0] - states[..., :1, 0]
    dy = states[..., 1:, 1] - states[..., :1, 1]
    closing = states[..., :1, 2] - states[..., 1:, 2]
    half_length = (dimensions[..., :1, 0] + dimensions[..., 1:, 0]) / 2
    half_width = (dimensions[..., :1, 1] + dimensions[..., 1:, 1]) / 2
    gap = dx - half_length[..., None, :]
    present = valid[..., :1] & valid[..., 1:]
    eligible = present & (gap > 0) & (np.abs(dy) < half_width[..., None, :]) & (closing > 0.05)
    ttc = np.full(gap.shape, np.inf)
    np.divide(gap, closing, out=ttc, where=eligible)
    return ttc.min(axis=(-2, -1))


def ranked_representatives(events, method, *, u):
    frame = events.copy()
    if method == "random":
        frame = frame.sort_values("event_id")
        frame = frame.iloc[np.random.default_rng(SEED).permutation(len(frame))]
    elif method == "ttc":
        frame = frame.sort_values(["minimum_ttc_s", "event_id"], kind="stable")
    elif method == "peak":
        frame = frame.sort_values(["peak_instant_risk", "event_id"], ascending=[False, True], kind="stable")
    elif method == "envelope_evt":
        frame = frame.loc[frame.event_risk > u].sort_values(
            ["event_risk", "event_id"], ascending=[False, True], kind="stable"
        )
    else:
        raise ValueError(method)
    return frame.drop_duplicates("interaction_group", keep="first").reset_index(drop=True)
