"""Fit POT alternatives using only development recordings, then replay frozen Test calibration."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from process_dataset.shared.multi_topology_evt import fit_calibration_model
from process_dataset.shared.recording_split import SEED
from process_dataset.shared.risk_construction import fit_evaluation_evt
from tools.artifact_paths import PROJECT_ROOT
from tools.evt import GPDTailModel, fit_gpd_excess

ROOT = PROJECT_ROOT / "results/evt"
DEST = ROOT / "dataset_comparison"
LEVELS = np.array([0.02, 0.01, 0.005, 0.002, 0.001])
FRACTIONS = (0.021, 0.025, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20)
DOMAINS = ("highD", "exiD", "rounD", "inD")


def windows(domain):
    path = ROOT / domain
    if domain == "highD":
        files = [path / "event_bank/events.csv"]
    elif domain == "rounD":
        files = [path / "events.csv"]
    else:
        files = sorted((path / "execution").glob("*.csv"))
    table = pd.concat(
        [
            pd.read_csv(
                file,
                usecols=lambda k: k in ("recording_id", "event_risk", "split", "site_id", "topology"),
            )
            for file in files
        ],
        ignore_index=True,
    )
    if domain == "rounD":
        table["site_id"] = table.topology
    elif "site_id" not in table:
        table["site_id"] = 0
    if table.groupby("recording_id").split.nunique().max() != 1 or not np.isfinite(table.event_risk).all():
        raise ValueError("Non-finite scores or overlapping recordings")
    return table


def grouped_folds(development):
    if development.split.eq("test").any():
        raise ValueError("Test cannot select a POT threshold")
    rng = np.random.default_rng(SEED)
    if development.groupby("recording_id").site_id.nunique().max() > 1:
        sequence = rng.permutation(np.sort(development.recording_id.unique()))
    else:
        sequence = []
        for _, site in development.groupby("site_id"):
            sequence.extend(rng.permutation(np.sort(site.recording_id.unique())))
    for j in range(5):
        valid = development.recording_id.isin(sequence[j::5])
        yield development[~valid], development[valid]


def parameters(x, fraction):
    u = np.quantile(x, 1 - fraction)
    excess = x[x > u] - u
    if len(excess) < 80 or len(excess) / len(x) <= max(LEVELS):
        return {}
    mle = fit_gpd_excess(excess)
    scale = excess.mean()
    models = {"gpd": mle, "exponential": (0.0, scale)}
    return {kind: (u, shape, beta, len(excess) / len(x)) for kind, (shape, beta) in models.items()}


def predict(params):
    u, shape, scale, rate = params
    y = u + genpareto.isf(LEVELS / rate, shape, scale=scale)
    if not np.isfinite(y).all() or not np.all(np.diff(y) > 0):
        raise ValueError("Invalid tail quantile")
    return y


def candidates(frame):
    sites = {k: g.event_risk.to_numpy() for k, g in frame.groupby("site_id")}
    x = frame.event_risk.to_numpy()
    for q in FRACTIONS:
        fits = parameters(x, q)
        local = {k: parameters(values, q) for k, values in sites.items()} if len(sites) > 1 else {}
        for kind, fit in fits.items():
            main = predict(fit)
            for weight in [0.0, 0.5, 1.0] if local else [0.0]:
                by_site = {
                    k: (1 - weight) * main + weight * predict(v[kind]) for k, v in local.items() if kind in v
                }
                yield (kind, q, weight), (main, by_site)


def evaluate(data, model):
    main, local = model
    stats = []
    for (recording, group), rows in data.groupby(["recording_id", "site_id"]):
        x = np.sort(rows.event_risk.to_numpy())
        threshold = local.get(group, main)
        k = x.searchsorted(threshold, side="right")
        # Sum of pinball loss at quantiles 1-p, with a common positive weight 1/p per target.
        tail = np.r_[np.cumsum(x[::-1])[::-1], 0.0]
        loss = (tail[k] - (len(x) - k) * threshold) / LEVELS + len(x) * threshold - tail[0]
        stats.append((recording, len(x), len(x) - k, loss, threshold, group))
    return stats


def aggregate(rows):
    n = np.array([r[1] for r in rows])
    hits = np.stack([r[2] for r in rows])
    losses = np.stack([r[3] for r in rows])
    ids, codes = np.unique([r[0] for r in rows], return_inverse=True)
    if len(ids) == len(n):
        return n, hits, losses
    membership = (codes[:, None] == np.arange(len(ids))).T.astype(int)
    return membership @ n, membership @ hits, membership @ losses


def select(train):
    folds = []
    for fit, validation in grouped_folds(train):
        records = {}
        for key, model in candidates(fit):
            n, hits, losses = aggregate(evaluate(validation, model))
            records[key] = (
                losses.sum() / n.sum() / len(LEVELS),
                100 * np.abs(hits.sum(0) / n.sum() - LEVELS).mean(),
            )
        folds.append(records)
    options = []
    for kind, q, w in sorted(set.intersection(*(set(f) for f in folds))):
        loss, mae = np.mean([f[kind, q, w] for f in folds], axis=0)
        options.append(
            dict(
                family=kind,
                tail_fraction=q,
                site_weight=w,
                validation_loss=loss,
                validation_mae_pp=mae,
            )
        )
    return pd.DataFrame(options).sort_values(["validation_loss", "site_weight", "tail_fraction"])


def incumbent_levels(domain, training):
    fit = fit_evaluation_evt if domain == "highD" else fit_calibration_model
    model = fit(training.event_risk.to_numpy())
    return np.array([model.return_level(1 / p) for p in LEVELS])


def incumbent_scores(domain, development):
    """Refit the original stability rule on exactly the same five training folds."""
    scores = []
    for training, valid in grouped_folds(development):
        levels = incumbent_levels(domain, training)
        n, hits, losses = aggregate(evaluate(valid, (levels, {})))
        scores.append(
            (
                losses.sum() / n.sum() / len(LEVELS),
                100 * np.abs(hits.sum(0) / n.sum() - LEVELS).mean(),
            )
        )
    return np.mean(scores, axis=0)


def operating_rule(domain, options, baseline):
    """Keep the lowest quantile loss subject to no increase in fold calibration error."""
    loss, error = baseline
    options = options.copy()
    options.loc[options.index.max() + 1] = dict(
        family="stability",
        tail_fraction=np.nan,
        site_weight=0.0,
        validation_loss=loss,
        validation_mae_pp=error,
    )
    eligible = options.validation_mae_pp.le(error)
    if domain == "rounD":
        eligible &= options.site_weight.eq(0)
    best = options[eligible].sort_values(["validation_loss", "validation_mae_pp", "site_weight"]).index[0]
    options["selected"] = options.index == best
    return options


def population_levels(domain, data, choice):
    """One active model per domain for screening. Frozen training memberships remain read-only."""
    path = ROOT / domain / ("evt_model.json" if domain == "highD" else "evt_population.json")
    frozen = GPDTailModel.from_dict(json.loads(path.read_text()))
    np.testing.assert_allclose(np.sort(data.event_risk), frozen.calibration_values, atol=1e-7)
    old_level = frozen.return_level(100)
    stable = choice.family == "stability"
    grouped = choice.site_weight > 0
    global_fit = (
        (frozen.u, frozen.xi, frozen.beta, frozen.exceedance_rate)
        if stable
        else parameters(data.event_risk.to_numpy(), choice.tail_fraction)[choice.family]
    )
    global_levels = predict(global_fit)
    rows = []
    groups = [(-1, data)]
    if grouped:
        groups.extend(data.groupby("site_id"))
    for site, frame in groups:
        x = frame.event_risk.to_numpy()
        local = parameters(x, choice.tail_fraction).get(choice.family) if site != -1 else global_fit
        u, xi, beta, rate = local or global_fit
        weight = choice.site_weight if site != -1 and local else 0.0
        levels = global_levels if not weight else (1 - weight) * global_levels + weight * predict(local)
        if stable:
            np.testing.assert_allclose(levels[1], old_level, atol=1e-10)
        before, after = x > old_level, x > levels[1]
        rows.append(
            dict(
                group=site,
                n=len(frame),
                family=choice.family,
                fallback=local is None,
                u=u,
                xi=xi,
                beta=beta,
                rate=rate,
                weight=weight,
                **{f"z{round(1 / p)}": v for p, v in zip(LEVELS, levels, strict=True)},
                old_z100=old_level,
                old_hits=before.sum(),
                hits=after.sum(),
                entered=(after & ~before).sum(),
                left=(before & ~after).sum(),
                old_training_tail=(x > frozen.u).sum(),
                fit_excess=(x > u).sum(),
                changed_if_rebuilt=((x > frozen.u) != (x > u)).sum(),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / domain / "refit_parameters.csv", index=False)
    return table.iloc[1:] if grouped else table


def challenge_levels(domain):
    table = pd.read_csv(ROOT / domain / "refit_parameters.csv", float_precision="round_trip")
    if table.group.duplicated().any() or -1 not in table.group.values or not np.isfinite(table.z100).all():
        raise ValueError("Missing or inconsistent population cutoffs")
    return table.set_index("group").z100.to_dict()


def refit(domain):
    data = windows(domain)
    train = data[~data.split.eq("test")]
    directory = ROOT / domain
    options = select(train)
    # rounD has a single site. Preserve the original pooled rule, and audit
    # its entry/circulating/exit stratification separately.
    choice = (options[options.site_weight.eq(0)] if domain == "rounD" else options).iloc[0]
    key = (choice.family, choice.tail_fraction, choice.site_weight)
    models = dict(candidates(train))
    selected = models[key]
    baseline = incumbent_scores(domain, train)
    ranked = operating_rule(domain, options, baseline)
    active = ranked[ranked.selected].iloc[0]
    ranked.assign(grid_winner=ranked.index == choice.name).to_csv(
        directory / "threshold_selection_cv.csv", index=False
    )
    support = population_levels(domain, data, active)
    original = (
        pd.read_csv(DEST / "calibration.csv").query("dataset == @domain").set_index("target_rate").loc[LEVELS]
    )
    test = data[data.split.eq("test")]
    methods = {
        "frozen": (original.risk_level.to_numpy(), {}),
        "empirical": (np.quantile(train.event_risk, 1 - LEVELS), {}),
        "refit": selected,
    }
    if train.site_id.nunique() > 1:
        local = {
            group: np.quantile(rows.event_risk, 1 - LEVELS)
            for group, rows in train.groupby("site_id")
            if group in selected[1]
        }
        methods["local_empirical"] = (methods["empirical"][0], local)
        if domain == "rounD":
            alternative = options.loc[options.site_weight.eq(1)].iloc[0]
            methods["maneuver_refit"] = models[(alternative.family, alternative.tail_fraction, 1.0)]
        else:
            methods["pooled_refit"] = (selected[0], {})
    operating = "frozen" if active.family == "stability" else "refit"
    if operating == "refit" and choice.name != active.name:
        operating = "constrained"
        methods[operating] = models[active.family, active.tail_fraction, active.site_weight]
    stats = {k: evaluate(test, v) for k, v in methods.items()}
    counts = []
    for method, records in stats.items():
        for rec, n, hits, losses, levels, group in records:
            for target, h, loss, level in zip(LEVELS, hits, losses, levels, strict=True):
                counts.append(
                    dict(
                        method=method,
                        recording=rec,
                        group=group,
                        target=target,
                        level=level,
                        n=n,
                        hits=h,
                        loss=loss / n,
                    )
                )
    baseline_n, baseline_hits, _ = aggregate(stats["frozen"])
    np.testing.assert_array_equal(baseline_hits.sum(0), original.exceedances.to_numpy())
    if baseline_n.sum() != original.test_windows.iloc[0] or len(train) != original.fit_windows.iloc[0]:
        raise ValueError("Unexpected Test or development support")
    pd.DataFrame(counts).to_csv(directory / "refit_by_recording.csv", index=False)
    picks = np.random.default_rng(SEED).integers(len(baseline_n), size=(10000, len(baseline_n)))

    def error(n, hits):
        rate = hits[picks].sum(1) / n[picks].sum(1)[:, None]
        return 100 * np.abs(rate - LEVELS).mean(1)

    baseline_error = error(baseline_n, baseline_hits)
    output = []
    for method, records in stats.items():
        n, hits, losses = aggregate(records)
        mae = 100 * np.abs(hits.sum(0) / n.sum() - LEVELS).mean()
        lo, hi = np.quantile(error(n, hits) - baseline_error, [0.025, 0.975])
        output.append(
            dict(
                dataset=domain,
                method=method,
                fit_recordings=train.recording_id.nunique(),
                test_recordings=len(n),
                windows=n.sum(),
                mae_pp=mae,
                loss=losses.sum() / n.sum() / len(LEVELS),
                diff_lo_pp=lo,
                diff_hi_pp=hi,
                **{f"hits_{int(p * 1000)}permille": int(k) for p, k in zip(LEVELS, hits.sum(0), strict=True)},
            )
        )
    print(domain, key, [round(r["mae_pp"], 4) for r in output], flush=True)
    held = {r["method"]: r["mae_pp"] for r in output}
    decision = dict(
        dataset=domain,
        method=operating,
        family=active.family,
        fraction=active.tail_fraction,
        site_weight=active.site_weight,
        original_cv_loss=baseline[0],
        cv_loss=active.validation_loss,
        original_cv_mae_pp=baseline[1],
        cv_mae_pp=active.validation_mae_pp,
        original_test_mae_pp=held["frozen"],
        test_mae_pp=held[operating],
        **support[
            [
                "n",
                "old_hits",
                "hits",
                "entered",
                "left",
                "old_training_tail",
                "fit_excess",
                "changed_if_rebuilt",
            ]
        ]
        .sum()
        .astype(int)
        .to_dict(),
    )
    return output, decision


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        output = list(pool.map(refit, DOMAINS))
    pd.DataFrame([row for _, row in output]).to_csv(DEST / "selection.csv", index=False)
    pd.DataFrame([r for rows, _ in output for r in rows]).to_csv(DEST / "refit.csv", index=False)
