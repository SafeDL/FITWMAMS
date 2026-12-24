"""Out-of-recording checks of POT probabilities at and beyond the fit maximum."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from process_dataset.comparison.nested_evt import DEVELOPMENT
from process_dataset.comparison.refit_evt import DEST, DOMAINS, grouped_folds, windows
from process_dataset.shared.multi_topology_evt import fit_calibration_model
from process_dataset.shared.risk_construction import fit_evaluation_evt


def evaluate_maximum(domain, protocol, fold, fit, valid):
    if (
        not set(fit.split) <= DEVELOPMENT
        or set(fit.recording_id) & set(valid.recording_id)
        or fit.empty
        or valid.empty
        or not set(valid.split) <= ({"test"} if protocol == "frozen" else DEVELOPMENT)
    ):
        raise ValueError(
            "Expected disjoint recording blocks and development-only fitting"
        )
    x = fit.event_risk.to_numpy()
    y = valid.event_risk.to_numpy()
    estimator = fit_evaluation_evt if domain == "highD" else fit_calibration_model
    model = estimator(x)
    maximum = x.max()
    endpoint = model.u - model.beta / model.xi if model.xi < 0 else np.inf
    if not model.u < maximum < endpoint:
        raise ValueError("Training maximum outside the fitted tail support")
    tail = x[x > model.u] - model.u
    exp_scale = tail.mean()
    p_max = float(model.survival(maximum))
    # This fixed probability gives half an expected exceedance in the fitting sample.
    p = 1 / (2 * len(x))
    z = model.return_level(2 * len(x))
    if (
        not model.u < z < endpoint
        or not np.isclose(model.survival(z), p, rtol=1e-8, atol=0.0)
        or (z > maximum) != (p < p_max)
    ):
        raise ValueError("Inconsistent POT inverse or support")
    above = y > maximum
    return {
        "dataset": domain,
        "protocol": protocol,
        "fold": fold,
        "fit_recordings": fit.recording_id.nunique(),
        "eval_recordings": valid.recording_id.nunique(),
        "n_fit": len(x),
        "n_eval": len(y),
        "u": model.u,
        "xi": model.xi,
        "beta": model.beta,
        "tail_rate": model.exceedance_rate,
        "endpoint": endpoint,
        "fit_max": maximum,
        "eval_max": y.max(),
        "hits_above_max": above.sum(),
        "recordings_above_max": valid.loc[above, "recording_id"].nunique(),
        "outside_support": (y >= endpoint).sum(),
        "gpd_p_max": p_max,
        "exponential_p_max": model.exceedance_rate
        * np.exp(-(maximum - model.u) / exp_scale),
        "empirical_p_max": 0.0,
        "rank_p_max": 1 / (len(x) + 1),
        "probe_p": p,
        "probe_level": z,
        "probe_beyond_max": z > maximum,
        "probe_hits": (y > z).sum(),
        "z1000": model.return_level(1000),
        "hits_z1000": (y > model.return_level(1000)).sum(),
    }


def jobs():
    for domain in DOMAINS:
        data = windows(domain)
        dev = data[data.split.isin(DEVELOPMENT)]
        test = data[data.split.eq("test")]
        if len(dev) + len(test) != len(data):
            raise ValueError("Unexpected recording split")
        yield domain, "frozen", 0, dev, test
        # Reverse the usual 4:1 split to expose more unseen extremes. Evaluation
        # sets overlap between folds, so keep all five rows as repeated diagnostics.
        for fold, (valid, fit) in enumerate(grouped_folds(dev), 1):
            yield domain, "small_fit", fold, fit, valid


def main():
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(evaluate_maximum, *job) for job in jobs()]
        table = pd.DataFrame([task.result() for task in tasks])
    archive = pd.read_csv(DEST / "calibration.csv")
    for row in table[table.protocol == "frozen"].itertuples():
        old = archive[
            (archive.dataset == row.dataset) & (archive.target_rate == 0.001)
        ].iloc[0]
        np.testing.assert_allclose(
            [row.u, row.xi, row.beta, row.z1000],
            [old.pot_u, old.gpd_xi, old.gpd_beta, old.risk_level],
            rtol=1e-6,
        )
        if row.hits_z1000 != old.exceedances or row.n_eval != old.test_windows:
            raise ValueError("Held-out population differs from the frozen protocol")
    table.to_csv(DEST / "tail_extrapolation.csv", index=False)
    print(
        table[
            [
                "dataset",
                "protocol",
                "fold",
                "hits_above_max",
                "outside_support",
                "probe_beyond_max",
                "probe_hits",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
