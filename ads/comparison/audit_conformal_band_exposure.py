"""同一长尾库存、定向共形反事实移交交通世界下的分级暴露。"""

from itertools import combinations

import numpy as np
from scipy.stats import fisher_exact, norm

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, save

BANDS = ("B0", "B1_prime", "B2", "B3", "above_observed")
NA = "undefined"


def tail_pool(group, design, registry):
    domain = frozen.GROUPS[group][0]
    pool = registry[(registry.domain == domain) & (registry.prior == "tail")]
    assert len(pool) == 7500
    base = frozen._shards(
        group, pool, "Base", design["weights"][group], frozen._limits(design, domain)
    )
    return base.join(
        pool.set_index("instance_id")[["topology", "evt"]],
        validate="1:1",
        rsuffix="_pool",
    ).rename(columns={"topology": "site"})


def bands(risk, edges):
    if not np.isfinite(risk).all() or not np.all(np.diff(edges) > 0):
        raise ValueError("风险或阈值不合法")
    return np.array(BANDS)[np.searchsorted(edges, risk, side="left")]


def contrast(a, b, weights):
    # 各站一行，列为事件数及总数，a 为较高风险档。
    x, n = a.T
    y, m = b.T
    total = n + m
    events = x + y
    use = (n > 0) & (m > 0)
    t = total[use]
    e = events[use]
    var = np.sum(n[use] * m[use] * e * (t - e) / (t * t * (t - 1)))
    z = float((x[use] - n[use] * e / t).sum() / np.sqrt(var)) if var > 0 else NA
    X, N, Y, M = map(int, (x.sum(), n.sum(), y.sum(), m.sum()))
    cells = [[X, N - X], [Y, M - Y]]
    # 以支持内尾部三档库存为站点权重，限有共同分母的站点。
    use &= weights > 0
    std_rr = std_pp = NA
    if use.any():
        high = np.average(x[use] / n[use], weights=weights[use])
        low = np.average(y[use] / m[use], weights=weights[use])
        std_rr = high / low if low else NA
        std_pp = 100 * (high - low)
    return {
        "std_rr": std_rr,
        "std_pp": std_pp,
        "target_events": X,
        "target_nonevents": N - X,
        "reference_events": Y,
        "reference_nonevents": M - Y,
        "target_rate": X / N if N else NA,
        "reference_rate": Y / M if M else NA,
        "rr": X * M / (N * Y) if N * Y else NA,
        "pp": 100 * (X / N - Y / M) if N * M else NA,
        "fisher_greater_p": fisher_exact(cells, alternative="greater").pvalue
        if N * M
        else NA,
        "common_sites": int(use.sum()),
        "cmh_z": z,
        "cmh_greater_p": norm.sf(z) if var > 0 else NA,
    }


def main():
    design, registry = frozen._registry()
    rows, tests, checks, edges = [], [], {}, {}
    for group, (domain, _) in frozen.GROUPS.items():
        base = tail_pool(group, design, registry)
        edges[domain] = [
            design["threshold"][domain],
            *design["scales"][domain]["evt"][:3],
        ]
        base["band"] = bands(base.risk, edges[domain])
        checks[group + "_exclusive_inventory"] = check(
            int(base.band.value_counts().sum()), 7500
        )
        extra = base.risk > edges[domain][2]
        checks[group + "_B3_plus_identity"] = check(
            int(extra.sum()), int(base.band.isin(BANDS[3:]).sum())
        )
        for scope, frame in [
            ("assigned", base),
            ("valid", base[base.world_valid_prefix & ~base.truncated]),
        ]:
            for site, part in [*frame.groupby("site"), ("pooled", frame)]:
                tag = {"group": group, "scope": scope, "site": site}
                blocks = {k: part[part.band == k] for k in BANDS}
                blocks["B3_plus"] = part[part.risk > edges[domain][2]]
                for k, s in blocks.items():
                    rows.append(
                        dict(
                            **tag,
                            band=k,
                            n=len(s),
                            background_invalid=(~s.world_valid_prefix).sum(),
                            truncated=s.truncated.sum(),
                            safe=(~s.violation).sum(),
                            collision_only=(s.collision & ~s.offroad).sum(),
                            offroad_only=(s.offroad & ~s.collision).sum(),
                            both=(s.collision & s.offroad).sum(),
                            **{ep: s[ep].sum() for ep in frozen.ENDPOINTS},
                        )
                    )
                weights = (
                    part.loc[part.band.isin(BANDS[1:4]), "site"]
                    .value_counts()
                    .reindex(part.site.unique(), fill_value=0)
                    .to_numpy()
                )
                for ep in frozen.ENDPOINTS:
                    counts = {
                        k: s.groupby("site")[ep]
                        .agg(["sum", "size"])
                        .reindex(part.site.unique(), fill_value=0)
                        .to_numpy(float)
                        for k, s in blocks.items()
                    }
                    for ref, target in combinations((*BANDS[:4], "B3_plus"), 2):
                        if ref == "B3":
                            continue
                        tests.append(
                            dict(
                                **tag,
                                endpoint=ep,
                                target=target,
                                reference=ref,
                                **contrast(counts[target], counts[ref], weights),
                            )
                        )
    save(
        frozen.QUOTA / "conformal_band_exposure_audit",
        {"exposure": rows, "contrasts": tests},
        checks,
        edges=edges,
        source="quota_pool + closed_loop/acceptance/Base/tail{,_extension}",
        primary="assigned",
        rule="按 u、z(1%)、z(0.1%)、观测上界右闭分档。B3_plus 含 B3 和超观测部分。倍率和百分点用原始率，std 列以同口径支持内尾部三档总量为权重在共同站点标准化，CMH 按站分层，Fisher 单侧。空分母、零参照率倍率或零方差检验记 undefined。文档未给逐档事件初值。",
    )


if __name__ == "__main__":
    main()
