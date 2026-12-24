"""Post-freeze analysis of risk mixtures on already admitted, independent generated scenes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from hierarchical_world_model.exid_ind.curved_qualification import reference_envelope
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json
from tools.evt import GPDTailModel

RESULTS = PROJECT_ROOT / "results"
ADS = RESULTS / "ads"
DEST = ADS / "dataset_comparison"
BANDS = ("1-0.5%", "0.5-0.2%", "0.2-0.1%")
PROFILES = {"3:2:1": (3, 2, 1), "1:1:1": (1, 1, 1), "1:2:3": (1, 2, 3)}
REPLICATES = 10000


def lanelet(domain):
    exid = domain == "exiD"
    root = ADS / ("exiD/carl/independent" if exid else "inD/vector_planner/evaluation")
    sealed = read_artifact_json(root / ("sealed_panel.json" if exid else "panel.json"))["panels"]
    base = pd.read_csv(root / ("Base.csv" if exid else f"{SEED}/Base.csv"), low_memory=False)
    base = base.loc[base.source.isin(sealed)].set_index("instance_id", verify_integrity=True)
    for panel, rows in sealed.items():
        for item in rows:
            uid = item["instance_id"]
            row = base.loc[uid]
            if (
                row.source != panel
                or row.root_sha256 != item["root_sha256"]
                or row.exogenous_sha256 != item["exogenous_sha256"]
            ):
                raise ValueError(f"Identity mismatch for {uid}")
            yield (
                panel,
                uid,
                item["root_sha256"],
                item["exogenous_sha256"],
                item["scene"]["topology"],
                item["reference_event_risk"],
                row.collision,
                row.offroad,
            )


def roundabout():
    root = ADS / "rounD/flow_planner/independent"
    for panel, scenes in read_artifact_json(root / "sealed_panels.json")["cohorts"].items():
        base = pd.read_csv(root / f"Official_{panel}.csv").set_index("instance_id", verify_integrity=True)
        for item in scenes:
            uid = item["instance_id"]
            row = base.loc[uid]
            path = PROJECT_ROOT / item["path"]
            if (
                sha256(path) != item["sha256"]
                or row.scene_sha256 != item["sha256"]
                or row.physical_key != item["physical_key"]
            ):
                raise ValueError(f"Changed rounD scene {uid}")
            with np.load(path) as z:
                scene = SimpleNamespace(activity=z["activity"], size=z["physical"][:, 4:6])
                risk = reference_envelope(scene, z["reference"])
            yield (
                panel,
                uid,
                item["root_id"],
                item["reference_identity"],
                0,
                risk,
                row.collision,
                row.offroad,
            )


def straight(planner):
    base = ADS / "highD" / planner / "repair/independent"
    probe = pd.read_csv(ADS / "highD/evaluation/reference_probe.csv")
    probe = probe.loc[probe.ads.eq(planner)].set_index("instance_id", verify_integrity=True)
    for panel in ("tail", "natural"):
        name = panel + "_generated"
        if planner == "carl":
            data = pd.read_csv(base / "paired.csv")
            data = data.loc[data.panel.eq(name)]
        else:
            data = pd.read_csv(base / (name + ".csv"))
        for row in data.itertuples():
            if probe.at[row.instance_id, "panel"] != name:
                raise ValueError(f"Changed highD panel {row.instance_id}")
            yield (
                panel,
                row.instance_id,
                row.root,
                row.exogenous_sha256,
                0,
                probe.at[row.instance_id, "risk"],
                row.official_collision,
                row.official_offroad,
            )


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
            dict(
                profile=profile,
                sites=len(n) // 3,
                matched_windows=n.sum(),
                min_cell=n.min(),
                effective_n=1 / np.sum(weights**2 / n),
                mean_risk=means @ weights,
                violation_pct=probability,
                difference_pp=probability - baseline[0],
                lower_pp=low,
                upper_pp=high,
            )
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
    result = dict(risk_cutoff=threshold, replicates=REPLICATES)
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


def checked_panel(domain, planner, records):
    data = pd.DataFrame(
        records, columns=["panel", "uid", "root", "stream", "site", "risk", "collision", "offroad"]
    )
    if (
        data.groupby("panel").size().to_dict() != {"natural": 5000, "tail": 5000}
        or not np.isfinite(data.risk).all()
        or not all(data[k].is_unique for k in ("uid", "root", "stream"))
    ):
        raise ValueError(f"Expected distinct matched input identities for {domain} {planner}")
    data["violation"] = data.collision | data.offroad
    model, edges = levels(domain)
    endpoint = model.u - model.beta / model.xi if model.xi < 0 else np.inf
    # The open extreme bin is never treated as having a known return probability beyond support.
    data["band"] = (
        pd.cut(
            data.risk, [-np.inf, model.u, *edges, endpoint], labels=["body", "u-1%", *BANDS, "beyond_0.1%"]
        )
        .astype(object)
        .fillna("outside_support")
    )
    if np.isfinite(endpoint):
        data.loc[data.risk >= endpoint, "band"] = "outside_support"
    stamp = dict(
        dataset=domain, ads=planner, risk_source="straight_probe" if domain == "highD" else "reference"
    )
    counts = (
        data.groupby(["panel", "site", "band"])
        .agg(
            windows=("risk", "size"),
            mean_risk=("risk", "mean"),
            violations=("violation", "sum"),
            collisions=("collision", "sum"),
            offroad=("offroad", "sum"),
        )
        .reset_index()
        .assign(**stamp)
    )
    panels = []
    published = pd.read_csv(DEST / "generated_panel_failure_enrichment.csv")
    for name, group in data.groupby("panel"):
        check = published.loc[
            published.dataset.eq(domain)
            & published.ads.eq(planner)
            & published.panel.eq(name + "_generated"),
            "before",
        ].item()
        if group.violation.sum() != check:
            raise ValueError("Outcomes differ from published panel")
        panels.append(
            dict(
                **stamp,
                panel=name,
                windows=len(group),
                mean_risk=group.risk.mean(),
                u=model.u,
                above_u=(group.risk > model.u).sum(),
                above_one_percent=(group.risk > edges[0]).sum(),
                above_observed_max=(group.risk > model.calibration_values.max()).sum(),
                outside_support=group.band.eq("outside_support").sum(),
                violations=check,
                collisions=group.collision.sum(),
                offroad=group.offroad.sum(),
            )
        )
    return data, model, edges, stamp, panels, counts


def audit(domain, planner, records):
    data, _, edges, stamp, panels, counts = checked_panel(domain, planner, records)
    profiles = pd.DataFrame(profile_effects(data[data.panel.eq("tail")])).assign(**stamp)
    print(domain, planner, profiles.violation_pct.round(3).tolist(), flush=True)
    parts = pd.DataFrame([dict(**stamp, **split_enrichment(data, edges[0]))])
    return pd.DataFrame(panels), counts, profiles, parts


def main():
    results = [
        audit("exiD", "carl", lanelet("exiD")),
        audit("inD", "vector_planner", lanelet("inD")),
        audit("rounD", "flow_planner", roundabout()),
    ]
    for planner in ("carl", "diffusion_planner"):
        results.append(audit("highD", planner, straight(planner)))
    for name, frames in zip(
        ("reference_risk", "risk_cells", "risk_mixtures", "risk_decomposition"), zip(*results), strict=True
    ):
        pd.concat(frames, ignore_index=True).to_csv(DEST / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
