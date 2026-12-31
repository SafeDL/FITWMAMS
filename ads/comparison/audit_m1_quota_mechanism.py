"""固定初态条件重采样的可达曲线及逐站风险配额替换。"""

import numpy as np
import pandas as pd

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_conformal_band_exposure import tail_pool
from ads.comparison.audit_safety_transitions import check, save
from ads.comparison.quota_knots import read_draws

PROFILES = ("3:2:1", "2:2:2", "1:2:3")
LIMITS = (4, 8, 16, 32)
REACH = {
    "highD": [29, 39, 45, 47],
    "exiD": [17, 24, 30, 34],
    "rounD": [11, 19, 24, 35],
    "inD": [13, 17, 20, 22],
}
EXPOSURE = [
    [17, 21, 28],
    [22, 33, 44],
    [168, 177, 191],
    [477, 554, 647],
    [534, 539, 566],
]


def first_hit(labels, goal):
    seen = set()
    for i, band in enumerate(labels, 1):
        if band in frozen.BANDS:
            seen.add(band)
        if len(seen) >= goal:
            return i, True
    return len(labels), False


def reachability(domain, draws):
    draws = draws.sort_values(["origin", "draw"])
    records = []
    for origin, part in draws.groupby("origin"):
        for goal in (2, 3):
            time, event = first_hit(part.evt, goal)
            records.append(
                {
                    "domain": domain,
                    "origin": origin,
                    "seed_sha256": part.root_sha256.iloc[0],
                    "goal": goal,
                    "time": time,
                    "event": event,
                }
            )
    hits = pd.DataFrame(records)
    bootstrap = np.random.default_rng(frozen.SEED).integers(0, 64, (10000, 64))
    rows = []
    for limit in LIMITS:
        sample = draws[draws.draw < limit]
        row = {
            "domain": domain,
            "starts": 64,
            "attempts": limit,
            "total": len(sample),
            "admitted": sample.admitted.sum(),
        }
        metrics = {"admission": sample.groupby("origin").admitted.mean().to_numpy()}
        for goal, block in hits.groupby("goal"):
            reached = (block.event & (block.time <= limit)).to_numpy()
            row[f"reached_{goal}"] = reached.sum()
            metrics[f"reach_{goal}"] = reached
        for k, values in metrics.items():
            row[k] = values.mean()
            row[k + "_low95"], row[k + "_high95"] = np.quantile(
                values[bootstrap].mean(axis=1), [0.025, 0.975]
            )
        rows.append(row)
    return rows, records


def exposure(s):
    return dict(
        n=len(s),
        risk=s.risk.mean(),
        violation_rate=s.violation.mean(),
        valid_n=(s.world_valid_prefix & ~s.truncated).sum(),
        invalid=(~s.world_valid_prefix).sum(),
        truncated=s.truncated.sum(),
        valid_violations=(s.violation & s.world_valid_prefix & ~s.truncated).sum(),
        **{k: s[k].sum() for k in frozen.ENDPOINTS},
    )


def replacement(old, new, bound):
    removed = old.loc[~old.index.isin(new.index)]
    added = new.loc[~new.index.isin(old.index)]
    assert len(removed) * 6 == len(old) == len(new) == len(added) * 6
    assert removed.band.eq("B1").all() and added.band.eq("B3").all()
    delta = new.risk.mean() - old.risk.mean()
    assert (
        delta >= bound
        and new.violation.sum() - old.violation.sum()
        == added.violation.sum() - removed.violation.sum()
    )
    return dict(
        shared=len(old) - len(removed),
        risk_delta=delta,
        replaced_pp=100 * (added.violation.mean() - removed.violation.mean()),
        replaced_rr=added.violation.mean() / removed.violation.mean()
        if removed.violation.any()
        else "undefined",
        lower_bound=bound,
        violation_delta=added.violation.sum() - removed.violation.sum(),
        **{
            f"{name}_{k}": v
            for name, part in (("removed", removed), ("added", added))
            for k, v in exposure(part).items()
        },
    )


def main():
    design, registry = frozen._registry()
    roster = frozen._read(frozen.QUOTA / "quota_roster.csv")
    curves, hits, profiles, changes, checks = [], [], [], [], {}
    for domain, expected in REACH.items():
        rows, cases = reachability(domain, read_draws(domain))
        curves.extend(rows)
        hits.extend(cases)
        checks[domain + "_two"] = check([int(r["reached_2"]) for r in rows], expected)
    checks["draws"] = check(
        sum(r["total"] for r in curves if r["attempts"] == 32), 8192
    )
    for (group, (domain, _)), expected in zip(
        frozen.GROUPS.items(), EXPOSURE, strict=True
    ):
        base = tail_pool(group, design, registry)
        n = 600 if domain == "exiD" else 1200
        z1, z2 = design["scales"][domain]["evt"][:2]
        plan = roster[
            (roster.method == "evt") & (roster.domain == domain) & (roster["size"] == n)
        ]
        data = plan.merge(
            base[
                [
                    "root_id",
                    "risk",
                    "site",
                    "evt",
                    "world_valid_prefix",
                    "truncated",
                    *frozen.ENDPOINTS,
                ]
            ],
            on=["root_id", "site"],
            how="left",
            validate="m:1",
        )
        assert data.band.equals(data.evt) and len(data) == 3 * n
        for site, part in [*data.groupby("site"), ("pooled", data)]:
            previous = None
            for profile in PROFILES:
                s = part[part.profile == profile].set_index(
                    "root_id", verify_integrity=True
                )
                counts = s.band.value_counts().reindex(frozen.BANDS, fill_value=0)
                assert counts.tolist() == [
                    int(w) * len(s) // 6 for w in profile.split(":")
                ]
                tag = {"group": group, "site": site, "profile": profile}
                profiles.append(dict(**tag, **counts.to_dict(), **exposure(s)))
                if previous is not None:
                    changes.append(
                        dict(
                            **tag,
                            from_profile=previous.profile.iloc[0],
                            **replacement(previous, s, (z2 - z1) / 6),
                        )
                    )
                previous = s
        checks[group + "_exposure"] = check(
            [int(r["violation"]) for r in profiles[-3:]], expected
        )
    save(
        frozen.QUOTA / "mechanism_audit",
        {
            "reachability": curves,
            "first_hit": hits,
            "exposure": profiles,
            "replacements": changes,
        },
        checks,
        source="conditional_knots / quota_roster (evt) / acceptance Base tail + extension",
        ci="初态整簇有放回抽样 10000 次，95% 百分位。首达从 1 计，event=False 为第 32 次右删失。合规率含合规超支持尝试，仅 B1/B2/B3 计入可达。",
        exposure="预分配总数为分母，另列背景无效、截尾与可用违规。替换在同站比较互斥子集。",
    )


if __name__ == "__main__":
    main()
