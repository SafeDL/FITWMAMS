"""Matched quotas and independent safety decisions on small synthetic ledgers."""

from itertools import product

import pandas as pd
import torch

from ads.common import handback_fit as fit
from ads.comparison import handback_effects as effects
from ads.comparison import handback_supply as supply


def tables():
    rows = []
    for source, i in product(("fresh", "full", "constrained"), range(8)):
        rows.append(
            {
                "supply": source,
                "instance_id": f"{source}-{i}",
                "root_id": f"r{i//2}",
                "outcome_sha256": str(i // 2 if i in (0, 1) else i),
                "F": True,
                "Q": i != 7,
                "maneuver": "entry",
                "collision": True,
                "offroad": False,
                "run": 0,
                "attempt": i,
                "ads_steps": 1 + 25 * (i % 3),
            }
        )
    cases = pd.DataFrame(rows)
    choices = pd.DataFrame(
        [
            {"instance_id": x, "arm": a, "found": True}
            for x, a in product(cases.instance_id, supply.ARMS)
        ]
    )
    return cases, choices


def test_unfiltered_failures_and_posthoc_matching():
    cases, choices = tables()
    pools = dict(supply.populations(cases))
    assert len(pools["allF"]) == 8 and not pools["allF"].Q.all()
    assert (
        len(pools["B"]) == 6 and len(pools["C"]) == 3 and pools["C"].root_id.is_unique
    )
    assert set(pools["C"].instance_id).issubset(pools["B"].instance_id)
    selected, counts = supply.select(cases, choices)
    assert selected.groupby("candidate").size().to_dict() == {
        **{"allF_" + arm: 4 for arm in supply.ARMS},
        **{s + "_" + a: 3 for s, a in product(supply.SUPPLIERS, supply.SUPERVISION)},
    }
    assert counts.trained.equals(counts.common)
    for _, x in selected.groupby("source"):
        assert x.instance_id.nunique() == x.groupby("arm").size().max()
    choices.loc[
        choices.arm.eq("minimal") & choices.instance_id.isin(pools["C"].instance_id),
        "found",
    ] = False
    _, counts = supply.select(cases, choices)
    missing = counts.query("source=='C' and arm=='minimal'").iloc[0]
    assert missing.trained == 0 and missing.shortfall == missing.quota > 0


def test_case_and_tick_draws():
    samples = [([0, 1, 2, 3], 2), ([0, 1, 2], 3)]
    draws = list(fit.draws(samples, 3, 4))
    assert draws == list(fit.draws(samples, 3, 4))
    assert all(
        {i, j} == {0, 1}
        for (i, _, _), (j, _, _) in zip(draws[::2], draws[1::2], strict=True)
    )
    for i, (_, count) in enumerate(samples):
        ticks = [t for case, t, _ in draws if case == i]
        assert sorted(ticks) == sorted(list(range(count)) * (6 // count))
    assert all(after == -1 if i else after in (2, 3) for i, _, after in draws)
    assert fit.mean(torch.tensor([1.0, 2.0, 4.0]), 2) == 2.0


def test_pairing_retains_invalid_and_truncated_as_worst():
    old = pd.DataFrame(
        {
            "collision": [True] * 110 + [False] * 90,
            "offroad": False,
            "progress_m": 10.0,
            "world_valid_prefix": True,
            "truncated": False,
            "usable": True,
        }
    )
    old["violation"] = old.collision
    new = old.copy()
    new.loc[:, "collision"] = False
    new.loc[:, "violation"] = False
    new.loc[110:159, ["world_valid_prefix", "usable"]] = False
    new.loc[160:184, "truncated"] = True
    new.loc[160:184, "usable"] = False
    new.loc[185:, "progress_m"] = 9.0
    main, *_ = effects.paired("g", "tail", "Base", "D_minimal", old, new)
    assert (
        main["missing_pairs"] == 75 and main["eliminated"] == 110 and main["added"] == 0
    )
    assert main["high99"] < 0 <= main["worst_high99"] and not main["superior"]
    assert main["pair_safe"] == 15 and main["safe_progress_change_m"] == -1.0


def test_offline_control_required():
    names = [
        "Base",
        "Natural-Keep-Only",
        "A_minimal",
        "B_minimal",
        "C_minimal",
        "D_minimal",
        "D_full",
    ]
    pairs = list(effects.contrasts(names))
    assert len(pairs) == len(set(pairs))
    assert all((k, "D_minimal") in pairs for k in names if k != "D_minimal")
    table = pd.DataFrame(
        [
            {
                "group": "g",
                "reference": ref,
                "primary_pass": True,
                "total_difference": 1,
                "metric": "failure_distinct",
            }
            for ref in range(6)
        ]
        + [
            {"group": "g", "reference": "full", "total_difference": 1, "metric": k}
            for k in ("matches_1s", "matches_2s", "witnessed_cover_1m")
        ]
    )
    e = pd.DataFrame(
        [
            {
                "candidate": "D_minimal",
                "control": k,
                "prior": "tail",
                "endpoint": "violation",
                "superior": k != "C_minimal",
            }
            for k in names
            if k != "D_minimal"
        ]
    )
    row = effects.gates("g", e, table)[0]
    assert row["repair"] and not row["online"]
    e["superior"] = True
    assert effects.gates("g", e, table)[0]["online"]
