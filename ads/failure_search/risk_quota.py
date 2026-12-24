"""Sample admitted roots by realized input risk, before observing any ADS outcome."""

import numpy as np
import pandas as pd

from process_dataset.shared.risk_bands import BANDS, classify

PROFILES = {"3:2:1": (3, 2, 1), "1:1:1": (2, 2, 2), "1:2:3": (1, 2, 3)}


def risk_pools(roots, sites, risk, edges, seed):
    """Shuffle once per input bank so comparisons reuse prefixes of the same cells."""
    edges = np.asarray(edges, dtype=float)
    data = pd.DataFrame({"root": roots, "site": sites, "risk": risk})
    if (
        edges.shape != (4,)
        or not np.isfinite(edges).all()
        or not np.all(np.diff(edges) > 0)
        or data.empty
        or data.isna().any().any()
        or not data.root.is_unique
        or not np.isfinite(data.risk).all()
    ):
        raise ValueError(
            "Need distinct admitted roots, known strata and four increasing edges"
        )
    data = data.sort_values("root").reset_index(drop=True)
    data = data.iloc[np.random.default_rng(seed).permutation(len(data))]
    data["band"] = np.searchsorted(edges, data.risk, side="left") - 1
    cells = {}
    for site, rows in data.groupby("site", sort=True):
        for band in range(3):
            cells[site, band] = rows.loc[rows.band.eq(band), "root"].to_numpy()
    return cells


def capacity(cells):
    """Per-site maximum common block count for all three profiles."""
    return min(len(pool) // (3, 2, 3)[band] for (_, band), pool in cells.items())


def select(cells, profile, blocks):
    if not isinstance(blocks, (int, np.integer)) or not 0 < blocks <= capacity(cells):
        raise ValueError("Insufficient support for the requested profile comparison")
    counts = PROFILES[profile]
    return np.concatenate(
        [pool[: blocks * counts[band]] for (_, band), pool in cells.items()]
    )


def allocation(capacities, blocks):
    """Largest remainder allocation, with site order breaking exact ties."""
    total = sum(capacities.values())
    if not 0 < blocks <= total:
        raise ValueError("Insufficient common site capacity")
    shares = {s: divmod(k * blocks, total) for s, k in capacities.items()}
    order = sorted(shares, key=lambda s: (-shares[s][1], s))
    extra = set(order[: blocks - sum(q for q, _ in shares.values())])
    return {s: q + int(s in extra) for s, (q, _) in shares.items()}


def delivery(pool, edges, size, seed):
    """Nested prefixes from the same permutation of observed-support inputs."""
    if size % 6 or not pool.root_id.is_unique or pool.topology.isna().any():
        raise ValueError("Invalid quota or duplicate input")
    ordered = pool.sort_values("root_id")
    ordered = ordered.iloc[np.random.default_rng(seed).permutation(len(pool))]
    cells, maxima = {}, {}
    for site, group in ordered.groupby("topology"):
        for method, cuts in edges.items():
            labels = classify(group.risk, cuts)
            for band in BANDS[:3]:
                cells[site, method, band] = group.root_id[labels == band].tolist()
            maxima[site, method] = min(
                len(cells[site, method, b]) // n for b, n in zip(BANDS[:3], (3, 2, 3))
            )
        cells[site, "free", "all"] = group.root_id[
            group.risk <= edges["evt"][2]
        ].tolist()
    common = {s: min(maxima[s, m] for m in edges) for s in ordered.topology.unique()}
    counts = allocation(common, size // 6)
    for site, blocks in sorted(counts.items()):
        for method in ("free", "empirical", "evt"):
            for name, ratio in PROFILES.items():
                profile = "2:2:2" if name == "1:1:1" else name
                targets = (
                    {"all": 6} if method == "free" else dict(zip(BANDS[:3], ratio))
                )
                for band, n in targets.items():
                    members = cells[site, method, band]
                    need = blocks * n
                    yield (
                        {
                            "size": size,
                            "method": method,
                            "profile": profile,
                            "site": site,
                            "band": band,
                            "available": len(members),
                            "k_evt": maxima[site, "evt"],
                            "k_emp": maxima[site, "empirical"],
                            "k_common": common[site],
                            "blocks": blocks,
                            "requested": need,
                            "shortfall": max(0, need - len(members)),
                        },
                        members[:need],
                    )


def completed_by_budget(rows, budget):
    """Intake already paid. Count F on completion, Q only after both replays."""
    cost = rows.steps + rows.witness_steps
    if budget < 0 or (rows.steps <= 0).any() or (rows.witness_steps < 0).any():
        raise ValueError("Invalid physical step ledger")
    end = cost.cumsum()
    observed = end - rows.witness_steps <= budget
    done = end <= budget
    return {
        "executed": int(observed.sum()),
        "completed": int(done.sum()),
        "failures": int((rows.failure & observed).sum()),
        "qualified": int((rows.qualified & done).sum()),
        "ads_censored": int((~observed).sum()),
        "verification_censored": int((observed & ~done).sum()),
    }
