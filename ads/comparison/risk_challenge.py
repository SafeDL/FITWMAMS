"""Risk-band thresholds, profile effects and enrichment decomposition."""

import numpy as np
import pandas as pd

from hierarchical_world_model.exid_ind.curved_qualification import reference_envelope
from process_dataset.shared.recording_split import SEED
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json
from tools.evt import GPDTailModel

# The frozen compliant_mechanism module imports reference_envelope here.
__all__ = ["BANDS", "levels", "profile_effects", "reference_envelope", "split_enrichment"]

RESULTS = PROJECT_ROOT / "results"
BANDS = ("1-0.5%", "0.5-0.2%", "0.2-0.1%")
PROFILES = {"3:2:1": (3, 2, 1), "1:1:1": (1, 1, 1), "1:2:3": (1, 2, 3)}
REPLICATES = 10000


def levels(domain):
    path = RESULTS / "evt" / domain / ("evt_model.json" if domain == "highD" else "evt_population.json")
    model = GPDTailModel.from_dict(read_artifact_json(path))
    edges = [model.return_level(t) for t in (100, 200, 500, 1000)]
    if not (model.u < edges[0] and np.all(np.diff(edges) > 0)):
        raise ValueError("Bands must be ordered and entirely inside the fitted tail")
    return model, edges


def profile_effects(tail):
    """Post-stratify at equal site weight, sharing resampled cell counts across profiles."""
    counts = tail.groupby(["site", "band"], observed=True).violation.agg(["sum", "size"])
    cells = pd.MultiIndex.from_product([sorted(tail.site.unique()), BANDS], names=["site", "band"])
    cells_present = counts.reindex(cells).fillna(0)
    if (cells_present["size"] == 0).any():
        raise ValueError(
            f"Unsupported target cells: {cells_present[cells_present['size'] == 0].index.tolist()}"
        )
    n = cells_present["size"].to_numpy(int)
    rates = cells_present["sum"].to_numpy() / n
    means = tail.groupby(["site", "band"], observed=True).risk.mean().reindex(cells).to_numpy()
    # For a binary endpoint, a within-cell empirical bootstrap is a binomial draw.
    rng = np.random.default_rng(SEED)
    boot = rng.binomial(n, rates, size=(REPLICATES, len(n))) / n
    output, baseline = [], None
    for profile, ratios in PROFILES.items():
        weights = np.tile(ratios, len(n) // 3).astype(float)
        weights /= weights.sum()
        probability = 100 * (rates @ weights)
        simulated = 100 * (boot @ weights)
        if baseline is None:
            baseline = probability, simulated
        low, high = np.quantile(simulated - baseline[1], [0.025, 0.975])
        output.append(
            {
                "profile": profile,
                "sites": len(n) // 3,
                "matched_windows": n.sum(),
                "min_cell": n.min(),
                "effective_n": 1 / np.sum(weights**2 / n),
                "mean_risk": means @ weights,
                "violation_pct": probability,
                "difference_pp": probability - baseline[0],
                "lower_pp": low,
                "upper_pp": high,
            }
        )
    return output


def split_enrichment(data, threshold):
    """Symmetric share/rate decomposition at a fixed risk cutoff, in percentage points."""
    counts = np.zeros((2, 2, 2), dtype=int)
    for i, name in enumerate(["natural", "tail"]):
        rows = data[data.panel.eq(name)]
        np.add.at(counts[i], ((rows.risk > threshold).to_numpy(int), rows.violation.to_numpy(int)), 1)
    if (counts.sum(2) == 0).any():
        raise ValueError("Both sides of the cutoff must have observations in both priors")
    rng = np.random.default_rng(SEED)
    # Independent panels of unique roots. Keep the observed four-way association.
    draws = np.stack(
        [rng.multinomial(c.sum(), c.ravel() / c.sum(), size=REPLICATES) for c in counts], axis=1
    ).reshape(-1, 2, 2, 2)
    tables = np.concatenate([counts[None], draws], axis=0)
    n = tables.sum(-1)
    if (n == 0).any():
        raise ValueError("Insufficient support for an unstratified panel bootstrap")
    shares = n / n.sum(2, keepdims=True)
    rates = 100 * tables[..., 1] / n
    mix = ((shares[:, 1] - shares[:, 0]) * rates.mean(1)).sum(1)
    within = (shares.mean(1) * (rates[:, 1] - rates[:, 0])).sum(1)
    total = 100 * tables[..., 1].sum(2) / n.sum(2)
    diff = total[:, 1] - total[:, 0]
    np.testing.assert_allclose(mix + within, diff, atol=1e-10)
    result = {"risk_cutoff": threshold, "replicates": REPLICATES}
    for i, prior in enumerate(("natural", "tail")):
        for j, side in enumerate(("below_or_equal", "above")):
            key = f"{prior}_{side}"
            result[key + "_n"] = n[0, i, j]
            result[key + "_violations"] = counts[i, j, 1]
            result[key + "_pct"] = rates[0, i, j]
    for key, values in [("share", mix), ("within", within), ("net", diff)]:
        result[key + "_pp"] = values[0]
        result[key + "_lo_pp"], result[key + "_hi_pp"] = np.quantile(values[1:], [0.025, 0.975])
    return result
