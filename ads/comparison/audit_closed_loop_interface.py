"""从三轮供材到训练抽取的逐例溯源及等容量标签屏蔽重放。"""

import numpy as np
import pandas as pd

from ads.comparison import natural_repair_selection as selection
from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, save
from ads.comparison.protocol import seed
from ads.failure_search.submodular_coverage import offline_submodular_select

VARIANTS = ("full", "risk", "interaction", "neither")


def masked_cell(risk, interaction, variant):
    # 固定合法类别表示单一合并档，评价始终使用原始标签。
    return (
        risk if variant in ("full", "risk") else "B1",
        interaction if variant in ("full", "interaction") else "social_game",
    )


def linked(group):
    root = frozen.ADS.joinpath(*frozen.GROUPS[group], "closed_loop")
    pool, mode = selection._load_sealed_pool(group)
    assert mode == "witnessed_Q" and pool.Q.all()
    supply = root / "supply"
    path = supply / "choices.csv.gz"
    assert (
        frozen.sha256(path) == frozen._json(supply / "protocol.json")["choices_sha256"]
    )
    choices = frozen._read(path)
    keep = ["instance_id", "found", "mode", "count", "digest", "trace_sha256"]
    data = pool.merge(
        choices.loc[choices.arm == "minimal", keep], on="instance_id", validate="1:1"
    )
    assert len(data) == len(pool)
    data = data.set_index("instance_id")
    data["K_only"] = data.operator.eq(
        "k_base_latent" if group in ("carl", "diffusion_planner") else "knots"
    )
    data["cascade"] = data.causal_class.eq("cascade_two_hop")
    assert data.cascade.eq(data.has_cascade).all()
    roster = selection.load_roster(group, frozen.MAIN)
    assert roster.selection_rank.tolist() == list(range(len(roster)))
    columns = [
        "run",
        "attempt",
        "root_id",
        "policy_stream",
        "outcome_sha256",
        "digest",
        "trace_sha256",
        "archive",
        "risk_band",
        "causal_class",
        "mode",
        "count",
    ]
    pd.testing.assert_frame_equal(
        data.loc[roster.instance_id, columns],
        roster.set_index("instance_id")[columns],
        check_exact=True,
        check_dtype=False,
    )
    train = root / "natural_repair/training"
    protocol = frozen._json(train / "protocol.json")
    assert protocol["roster_sha256"] == frozen.sha256(
        root / "natural_repair/selection/roster.csv"
    )
    assert protocol["supply_protocol_sha256"] == frozen.sha256(supply / "protocol.json")
    receipt = frozen._json(train / frozen.MAIN / "receipt.json")
    assert receipt["protocol"] == frozen.sha256(train / "protocol.json") and receipt[
        "selected"
    ] == len(roster)
    draws = frozen._read(train / frozen.MAIN / "draws.csv")
    assert len(draws) == protocol["updates"] * protocol["batch"]
    assert draws.case.between(0, len(roster) - 1).all()
    counts = draws.case.value_counts()
    data["training_draws"] = 0
    data.loc[roster.instance_id, "training_draws"] = counts.reindex(
        roster.index, fill_value=0
    ).to_numpy()
    return data, roster


def replay(data, roster):
    eligible = data[data.found]
    ordered = sorted(eligible.index, key=lambda k: (seed("closed_loop_supply", k), k))
    items = [
        {
            "instance_id": r.Index,
            "root_id": r.root_id,
            "cell_g": (r.risk_band, r.causal_class),
            "shape": pd.read_pickle(r.path)["shape"],
        }
        for r in eligible.loc[ordered].itertuples()
    ]
    ranks = {}
    for variant in VARIANTS:
        candidates = [dict(x, cell_g=masked_cell(*x["cell_g"], variant)) for x in items]
        ranked = offline_submodular_select(candidates)
        picked = [x for x in ranked if x["marginal_gain"] > 0]
        assert all(x["marginal_gain"] > 0 for x in ranked[: len(picked)])
        ranks[variant] = [x["instance_id"] for x in picked]
        if variant == "full":
            assert ranks[variant] == roster.instance_id.tolist()
            np.testing.assert_allclose(
                [x["marginal_gain"] for x in picked],
                roster.marginal_gain,
                rtol=0,
                atol=1e-12,
            )
    return ranks


def main():
    lines, coverage, distributions, sources = [], [], [], []
    for group in frozen.GROUPS:
        data, roster = linked(group)
        ranks = replay(data, roster)
        limit = min(map(len, ranks.values()))
        for (mode, length), n in (
            data[data.found].groupby(["mode", "count"]).size().items()
        ):
            distributions.append(
                {
                    "group": group,
                    "variant": "all_H",
                    "scope": "eligible",
                    "mode": mode,
                    "length": int(length),
                    "n": n,
                }
            )
        for variant, ids in ranks.items():
            data[variant + "_rank"] = (
                data.index.map(dict(zip(ids, range(len(ids)), strict=True)))
                .fillna(-1)
                .astype(int)
            )
            for scope, keys in [("equal", ids[:limit]), ("saturation", ids)]:
                part = data.loc[keys]
                count = (
                    part[["root_id", "risk_band", "causal_class"]]
                    .drop_duplicates()
                    .shape[0]
                )
                tag = {"group": group, "variant": variant, "scope": scope}
                coverage.append(
                    dict(
                        **tag,
                        n=len(part),
                        seeds=part.root_id.nunique(),
                        seed_cells=count,
                    )
                )
                for (mode, length), n in part.groupby(["mode", "count"]).size().items():
                    distributions.append(
                        dict(**tag, mode=mode, length=int(length), n=n)
                    )
        for source, part in [
            ("all", data),
            ("K_only", data[data.K_only]),
            ("cascade", data[data.cascade]),
        ]:
            sources.append(
                {
                    "group": group,
                    "source": source,
                    "Q": len(part),
                    "H": part.found.sum(),
                    "selected": (part.full_rank >= 0).sum(),
                    "trained": (part.training_draws > 0).sum(),
                }
            )
        columns = [
            "group",
            "run",
            "attempt",
            "root_id",
            "outcome_sha256",
            "operator",
            "K_only",
            "risk_band",
            "causal_class",
            "cascade",
            "found",
            "training_draws",
            *[v + "_rank" for v in VARIANTS],
        ]
        lines.append(data[columns].reset_index())
    source = pd.DataFrame(sources)
    cov = pd.DataFrame(coverage)
    totals = source.groupby("source")[["Q", "H", "trained"]].sum()
    checks = {
        k: check(totals.loc[k].tolist(), v)
        for k, v in {
            "all": [4869, 4424, 1898],
            "K_only": [1254, 1098, 560],
            "cascade": [29, 26, 18],
        }.items()
    }
    checks["K_trained"] = check(
        source.loc[source.source == "K_only", "trained"].tolist(),
        [98, 26, 127, 151, 158],
    )
    checks["unverified"] = check(int((source.selected - source.trained).sum()), 0)
    equal = cov[cov.scope == "equal"]
    checks["prefixes"] = check(
        equal.loc[equal.variant == "full", "n"].tolist(), [340, 303, 331, 445, 415]
    )
    checks["equal_total"] = check(
        int(equal.loc[equal.variant == "full", "n"].sum()), 1834
    )
    checks["seed_cells"] = check(
        equal.groupby("variant").seed_cells.sum().loc[list(VARIANTS)].tolist(),
        [457, 451, 444, 438],
    )
    checks["saturation"] = check(
        cov[cov.scope == "saturation"]
        .groupby("variant")
        .n.sum()
        .loc[list(VARIANTS)]
        .tolist(),
        [1898, 1889, 1845, 1834],
    )
    urban = equal[equal.group == "inD"].set_index("variant")
    checks["inD_gain"] = check(
        int(urban.at["full", "seed_cells"] - urban.at["neither", "seed_cells"]), 11
    )
    quota = frozen.QUOTA / "mechanism_audit/exposure.csv"
    exposure = frozen._read(quota)
    checks["quota_increasing"] = check(
        int(
            sum(
                (s.violation.diff().iloc[1:] > 0).all()
                for _, s in exposure[exposure.site == "pooled"].groupby("group")
            )
        ),
        5,
    )
    save(
        frozen.OUTPUT / "closed_loop_interface_audit",
        {
            "lineage": pd.concat(lines),
            "coverage": cov,
            "teacher": distributions,
            "sources": source,
        },
        checks,
        groups=list(frozen.GROUPS),
        variants=VARIANTS,
        quota=str(quota),
        quota_sha256=frozen.sha256(quota),
        source="supply/discovery, supply/choices, natural_repair/selection/roster, training/minimal_k_star_natural/draws",
        rule="rank 从 0 计，-1 未选。按 ADS 取四种饱和容量的最小前缀，种子×原风险×原交互格在各 ADS 内去重后加总。教师模式和时长未用于选材。仅作结构覆盖证据。",
    )


if __name__ == "__main__":
    main()
