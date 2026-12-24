"""Five outer recording folds evaluate the complete POT selection rule within Train + Val."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from process_dataset.comparison.refit_evt import (
    DEST,
    DOMAINS,
    LEVELS,
    ROOT,
    candidates,
    evaluate,
    grouped_folds,
    incumbent_levels,
    incumbent_scores,
    operating_rule,
    select,
    windows,
)

DEVELOPMENT = {"train", "val", "train_val"}


def outer_fold(job):
    domain, fold, fit, valid = job
    if (
        set(fit.recording_id) & set(valid.recording_id)
        or not (set(fit.split) | set(valid.split)) <= DEVELOPMENT
    ):
        raise ValueError("Expected disjoint development recordings")
    fits = dict(candidates(fit))
    options = select(fit)
    main = np.quantile(fit.event_risk, 1 - LEVELS)
    models = {"empirical": ((main, {}), None)}
    for weight, name in [(0.0, "pooled"), (0.5, "partial"), (1.0, "local")]:
        by_weight = options.loc[options.site_weight.eq(weight)]
        if by_weight.empty:
            continue
        chosen = by_weight.iloc[0]
        key = (chosen.family, chosen.tail_fraction, weight)
        models[name] = (fits[key], key)
    if "local" in models:
        # Match the fitted strata and the small-group fallback of the local POT model.
        supported = models["local"][0][1]
        local = {
            k: np.quantile(g.event_risk, 1 - LEVELS) for k, g in fit.groupby("site_id") if k in supported
        }
        models["local_empirical"] = ((main, local), None)
    ranked = operating_rule(domain, options, incumbent_scores(domain, fit))
    first = ranked[ranked.selected].iloc[0]
    models["stability"] = ((incumbent_levels(domain, fit), {}), ("stability", None, 0.0))
    if first.family == "stability":
        models["selected"] = models["stability"]
    else:
        choice = first.family, first.tail_fraction, first.site_weight
        models["selected"] = (fits[choice], choice)
    rows = []
    for name, (model, key) in models.items():
        for recording, n, hits, loss, thresholds, group in evaluate(valid, model):
            for p, count, score, level in zip(LEVELS, hits, loss, thresholds, strict=True):
                rows.append(
                    dict(
                        fold=fold,
                        method=name,
                        recording=recording,
                        group=group,
                        family=key[0] if key else "empirical",
                        fraction=key[1] if key else None,
                        weight=key[2] if key else float(name == "local_empirical"),
                        local_fit=group in model[1] and (key is None or key[2] > 0),
                        target=p,
                        level=level,
                        n=n,
                        hits=count,
                        loss_sum=score,
                    )
                )
    return domain, pd.DataFrame(rows)


def summarize(domain, table):
    output = []
    for method, g in table.groupby("method"):
        if g.groupby("recording").fold.nunique().max() > 1:
            raise ValueError("Recording present in multiple validation folds")
        if g.fold.nunique() != 5:
            raise ValueError("Missing outer fold")
        counts = g.groupby(["fold", "target"])[["hits", "n"]].sum()
        overall = counts.groupby("target").sum()
        by_fold = (
            (counts.hits / counts.n - counts.index.get_level_values("target")).abs().groupby("fold").mean()
        )
        output.append(
            dict(
                dataset=domain,
                method=method,
                recordings=g.recording.nunique(),
                windows=int(overall.n.iloc[0]),
                loss=g.loss_sum.sum() / g.n.sum(),
                oof_mae_pp=100 * np.mean(np.abs(overall.hits / overall.n - overall.index)),
                mean_fold_mae_pp=100 * by_fold.mean(),
                **{f"fold_{i}_mae_pp": 100 * v for i, v in by_fold.items()},
            )
        )
    return output


if __name__ == "__main__":
    jobs, evidence = [], {domain: [] for domain in DOMAINS}
    for domain in DOMAINS:
        data = windows(domain)
        development = data[data.split.isin(DEVELOPMENT)]
        if len(development) != data.split.ne("test").sum() or development.empty:
            raise ValueError(f"Unknown split format for {domain}")
        jobs.extend((domain, i, a, b) for i, (a, b) in enumerate(grouped_folds(development), 1))
    with ProcessPoolExecutor(max_workers=12) as pool:
        for domain, rows in pool.map(outer_fold, jobs):
            evidence[domain].append(rows)
    output = []
    for domain, parts in evidence.items():
        table = pd.concat(parts, ignore_index=True)
        output.extend(summarize(domain, table))
        table.to_csv(ROOT / domain / "nested_by_recording.csv", index=False)
    summary = pd.DataFrame(output)
    summary.to_csv(DEST / "nested.csv", index=False)
    print(summary.round(4).to_string(index=False))
