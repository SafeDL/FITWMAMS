"""Retrospective fixed-size sampling on the sealed generated tail panels."""

import numpy as np
import pandas as pd

from ads.comparison.risk_challenge import (
    DEST,
    checked_panel,
    lanelet,
    roundabout,
    straight,
)
from ads.failure_search.risk_quota import PROFILES, capacity, risk_pools, select
from process_dataset.shared.recording_split import SEED


def selections(inputs, levels):
    banks = {
        method: risk_pools(inputs.root, inputs.site, inputs.risk, edges, SEED)
        for method, edges in levels.items()
    }
    blocks = min(map(capacity, banks.values()))
    if not blocks:
        raise ValueError("No common matched sample across all sites and bands")
    selections = {}
    for method, cells in banks.items():
        for profile in PROFILES:
            selections[method, profile] = select(cells, profile, blocks)

    # Controls keep the same site counts without fixing the band mix.
    edges = levels["evt"]
    eligible = inputs[inputs.risk.between(edges[0], edges[-1], inclusive="right")]
    first, top = [], []
    rng = np.random.default_rng(SEED)
    for _, group in eligible.sort_values("root").groupby("site"):
        first.extend(rng.permutation(group.root)[: 6 * blocks])
        top.extend(group.nlargest(6 * blocks, "risk").root)
    selections["uniform", "free"] = first
    selections["highest_risk", "free"] = top
    return banks, blocks, selections


def compare(domain, planner, records):
    data, model, edges, stamp, _, _ = checked_panel(domain, planner, records)
    tail = data[data.panel.eq("tail")].copy()
    levels = {
        "evt": np.array(edges),
        "empirical": np.quantile(model.calibration_values, [0.99, 0.995, 0.998, 0.999]),
    }
    banks, blocks, rosters = selections(tail[["root", "site", "risk"]], levels)
    base = tail.set_index("root", verify_integrity=True)
    site_sizes = {site: 6 * blocks for site in tail.site.unique()}
    output = []
    for (method, profile), roots in rosters.items():
        key = method if method in levels else "evt"
        chosen = base.loc[roots]
        if (
            not chosen.index.is_unique
            or chosen.site.value_counts().to_dict() != site_sizes
        ):
            raise ValueError("Unmatched site counts or duplicate root")
        bands = np.searchsorted(levels[key], chosen.risk, side="left") - 1
        if not np.isin(bands, [0, 1, 2]).all():
            raise ValueError("Selected sample outside the eligible interval")
        counts = np.bincount(bands, minlength=3)
        if profile in PROFILES:
            np.testing.assert_array_equal(
                counts, np.array(PROFILES[profile]) * blocks * tail.site.nunique()
            )
        baseline = set(rosters[key, "3:2:1"])
        added = chosen.loc[~chosen.index.isin(baseline)]
        removed = base.loc[sorted(baseline - set(roots))]
        gain = chosen.risk.sum() - base.loc[sorted(baseline), "risk"].sum()
        bound = len(added) * (levels[key][2] - levels[key][1])
        if profile in PROFILES and gain + 1e-10 < bound:
            raise ValueError("Matched risk bound failed")
        output.append(
            dict(
                **stamp,
                method=method,
                profile=profile,
                sites=chosen.site.nunique(),
                admitted=len(tail),
                eligible=sum(map(len, banks[key].values())),
                capacity=capacity(banks[key]),
                blocks=blocks,
                selected=len(chosen),
                light=counts[0],
                middle=counts[1],
                deep=counts[2],
                shared_with_light=len(chosen) - len(added),
                mean_risk=chosen.risk.mean(),
                shift=gain / len(chosen),
                minimum_shift=bound / len(chosen) if profile in PROFILES else np.nan,
                collisions=chosen.collision.sum(),
                offroad=chosen.offroad.sum(),
                violations=chosen.violation.sum(),
                violation_pct=chosen.violation.mean() * 100,
                removed_violations=removed.violation.sum(),
                added_violations=added.violation.sum(),
            )
        )
    return output


def main():
    rows = []
    for name in ("carl", "diffusion_planner"):
        rows.extend(compare("highD", name, straight(name)))
    rows.extend(compare("exiD", "carl", lanelet("exiD")))
    rows.extend(compare("rounD", "flow_planner", roundabout()))
    rows.extend(compare("inD", "vector_planner", lanelet("inD")))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "risk_quota.csv", index=False, float_format="%.10g")
    print(
        table[
            [
                "dataset",
                "ads",
                "method",
                "profile",
                "selected",
                "mean_risk",
                "violations",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
