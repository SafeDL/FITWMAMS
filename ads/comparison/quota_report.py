"""M1 full-denominator contrasts and equal-cost within-ADS comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from ads.comparison import quota_study as q
from ads.comparison.frozen_tables import verify_table
from ads.comparison.protocol import seed
from ads.comparison.quota_cache import outcomes
from ads.comparison.quota_scale import OUTPUT, scales
from ads.failure_search.risk_quota import completed_by_budget
from process_dataset.shared.risk_bands import BANDS


def summary(x):
    return {
        "n": len(x),
        "violations": x.violation.sum(),
        "collisions": x.collision.sum(),
        "offroad": x.offroad.sum(),
        "violation_pct": 100 * x.violation.mean(),
        "invalid": (~x.world_valid_prefix).sum(),
        "truncated": x.truncated.sum(),
        "usable": x.usable.sum(),
        "failures": x.failure.sum(),
        "qualified": x.qualified.sum(),
        "qualified_pct": 100 * x.qualified.mean(),
        "ads_steps": x.steps.sum(),
        "witness_steps": x.witness_steps.sum(),
    }


def contrast(x, y, alternative="greater"):
    if not len(x) or not len(y):
        return {"rr": np.nan, "pp": np.nan, "p": np.nan}
    a, b = x.violation.mean(), y.violation.mean()
    p = fisher_exact(
        [[r.violation.sum(), (~r.violation).sum()] for r in (x, y)],
        alternative=alternative,
    ).pvalue
    return {"rr": a / b if b else np.inf if a else np.nan, "pp": 100 * (a - b), "p": p}


def bands(data):
    low = data[data.evt == "B1"]
    deep = data[data.evt == "B3"]
    for name in BANDS:
        rows = data[data.evt == name]
        result = dict(band=name, **summary(rows))
        if name != "B1":
            result.update({"vs_B1_" + k: v for k, v in contrast(rows, low).items()})
        if name in BANDS[3:]:
            result.update(
                {"vs_B3_" + k: v for k, v in contrast(rows, deep, "less").items()}
            )
        yield result


def report(domain, data):
    roster = pd.read_csv(q.ROSTER).query("domain==@domain")
    charge = int(pd.read_csv(q.FRONT).query("domain==@domain").background_steps.sum())
    plan = roster.merge(data, on=["domain", "root_id"], validate="m:1", how="left")
    assert plan.steps.notna().all() and plan.site.eq(plan.topology).all()
    edges = scales(domain)
    for size, group in plan.groupby("size"):
        ids = np.sort(group.root_id.unique())
        order = pd.Series(
            np.random.default_rng(seed(domain, int(size), "quota_order")).permutation(
                len(ids)
            ),
            index=ids,
        )
        ordered = group.assign(order=group.root_id.map(order)).sort_values("order")
        arms = {(m, p): x for (m, p), x in ordered.groupby(["method", "profile"])}
        limit = min(int(x.steps.sum() + x.witness_steps.sum()) for x in arms.values())
        free = arms["free", "3:2:1"]
        for (method, profile), x in arms.items():
            assert len(x) == size and x.root_id.is_unique
            light = arms[method, "3:2:1"]
            previous = {"2:2:2": "3:2:1", "1:2:3": "2:2:2"}.get(profile)
            bound = gain = np.nan
            if previous and method != "free":
                left = arms[method, previous]
                assert len(set(x.root_id) - set(left.root_id)) == size // 6
                gain = x.risk.mean() - left.risk.mean()
                bound = (edges[method][1] - edges[method][0]) / 6
                assert gain >= bound - 1e-12
            result = dict(
                size=size,
                method=method,
                profile=profile,
                delivered=len(x),
                shortfall=size - len(x),
                completion=len(x) / size,
                mean_risk=x.risk.mean(),
                increase=gain,
                lower_bound=bound,
                **summary(x),
                background_steps=charge,
                total_steps=charge + x.steps.sum() + x.witness_steps.sum(),
                equal_steps=charge + limit,
                wall_s=x.batch_share_s.sum(),
            )
            for name, baseline in (("free", free), ("321", light)):
                result["vs_" + name + "_rr"] = (
                    x.violation.mean() / baseline.violation.mean()
                    if baseline.violation.any()
                    else np.nan
                )
                result["vs_" + name + "_pp"] = 100 * (
                    x.violation.mean() - baseline.violation.mean()
                )
            prefix = completed_by_budget(x, limit)
            result.update({"equal_" + k: v for k, v in prefix.items()})
            for k in ("failures", "qualified"):
                result["equal_" + k + "_per_100k"] = prefix[k] * 1e5 / (charge + limit)
            yield result


def main():
    risks, comparisons = [], []
    for group, (domain, planner) in q.study.GROUPS.items():
        data = outcomes(group)
        assert len(data) == q.SIZE and data.evt.isin(BANDS).all()
        verify_table(OUTPUT / f"{group}_quota_execution.csv.gz", data)
        tag = {"domain": domain, "planner": planner}
        risks.extend({**tag, **r} for r in bands(data))
        comparisons.extend({**tag, **r} for r in report(domain, data))
    verify_table(OUTPUT / "quota_bands.csv", pd.DataFrame(risks))
    verify_table(OUTPUT / "quota_comparison.csv", pd.DataFrame(comparisons))


if __name__ == "__main__":
    main()
