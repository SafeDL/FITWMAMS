"""Stratified root bootstrap for whole-cell mixtures and shared-prefix quotas."""

import numpy as np
import pandas as pd

from ads.comparison import risk_quota as quota
from ads.comparison.protocol import TABLES, seed
from ads.failure_search.risk_quota import PROFILES

DRAWS = 20000


def summarize(bank, violations, blocks, tag):
    """One binary outcome per root. Binomial draws resample each empirical cell."""
    rng = np.random.default_rng(seed(tag["dataset"], tag["method"], "mixture"))
    v = violations
    if not v.index.is_unique or not v.isin([True, False]).all():
        raise ValueError("Expected one complete binary outcome per root")
    sites = len({k[0] for k in bank})
    if not sites or len(bank) != sites * 3:
        raise ValueError("Enumerate all sites and risk bands, including empty ones")
    need = 210 // (6 * sites)
    assert need * 6 * sites == 210
    inventory = []
    full = np.zeros((len(PROFILES), DRAWS + 1))
    lists = np.zeros_like(full)
    missing = 0
    for (site, b), roots in bank.items():
        obs = v.loc[roots].to_numpy(dtype=int)
        n = len(obs)
        count = int(obs.sum())
        inventory.append(
            {
                **tag,
                "site": site,
                "band": b,
                "roots": n,
                "violations": count,
                "rate": count / n if n else np.nan,
                "required": (3, 2, 3)[b] * need,
                "shortfall": max(0, (3, 2, 3)[b] * need - n),
            }
        )
        if not n:
            missing += 1
            continue
        sample = np.r_[count, rng.binomial(n, count / n, DRAWS)] / n
        if blocks:
            k = (3, 2, 3)[b]
            if n < blocks * k:
                raise ValueError("Insufficient quota inventory")
            # An individual prefix block can belong to all, two or one of the lists.
            values = obs[: k * blocks].reshape(k, blocks).sum(axis=1)
            draws = rng.binomial(blocks, values[:, None] / blocks, size=(k, DRAWS))
            prefixes = np.column_stack([values, draws]).cumsum(axis=0)
        for j, counts in enumerate(PROFILES.values()):
            full[j] += sample * counts[b] / (6 * sites)
            if blocks:
                lists[j] += prefixes[counts[b] - 1] / (6 * sites * blocks)
    estimates = []
    for source, x in (("full", full), ("quota", lists)):
        if missing or source == "quota" and not blocks:
            x[:] = np.nan
        for j, name in enumerate(PROFILES):
            effect = x[j] - x[0]
            lo, hi, l99, h99 = np.quantile(effect[1:], [0.025, 0.975, 0.005, 0.995])
            estimates.append(
                {
                    **tag,
                    "population": source,
                    "profile": name,
                    "empty_cells": missing,
                    "roots": sum(map(len, bank.values()))
                    if source == "full"
                    else 6 * sites * blocks,
                    "rate": x[j, 0],
                    "difference": effect[0],
                    "low95": lo,
                    "high95": hi,
                    "low99": l99,
                    "high99": h99,
                    "replicates": DRAWS,
                }
            )
    return inventory, estimates


def historical():
    cells, summary = [], []
    for d, p in (
        ("highD", "carl"),
        ("highD", "diffusion_planner"),
        ("exiD", "carl"),
        ("rounD", "flow_planner"),
        ("inD", "vector_planner"),
    ):
        records = (
            quota.straight(p)
            if d == "highD"
            else quota.roundabout()
            if d == "rounD"
            else quota.lanelet(d)
        )
        data, model, edges, stamp, _, _ = quota.checked_panel(d, p, records)
        tail = data[data.panel == "tail"]
        levels = {
            "evt": np.asarray(edges),
            "empirical": np.quantile(
                model.calibration_values, [0.99, 0.995, 0.998, 0.999]
            ),
        }
        banks, blocks, rosters = quota.selections(
            tail[["root", "site", "risk"]], levels
        )
        y = tail.set_index("root").violation
        for method, bank in banks.items():
            inventory, rows = summarize(bank, y, blocks, {**stamp, "method": method})
            for r in rows:
                if r["population"] == "quota":
                    np.testing.assert_allclose(
                        r["rate"], y.loc[rosters[method, r["profile"]]].mean()
                    )
            cells.extend(inventory)
            summary.extend(rows)
    pd.DataFrame(cells).to_csv(TABLES / "risk_inventory.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(TABLES / "risk_mixtures.csv", index=False)
    print(table.query("profile=='1:2:3' and population=='full'").to_string(index=False))


if __name__ == "__main__":
    historical()
