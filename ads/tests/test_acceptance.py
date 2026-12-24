import numpy as np
import pandas as pd
import pytest

from ads.comparison.acceptance_intake import SITES, inventory
from ads.comparison.acceptance_report import paired
from ads.comparison.recorded_tables import compare, groups
from diffusion.comparison.matched_windows import distances


@pytest.mark.parametrize("domain", SITES)
def test_inventory_requires_both_scales_and_every_stratum(domain):
    n = SITES[domain]
    needed = 35 // n
    site = np.repeat(np.arange(n), 8 * needed)
    risk = np.tile(np.repeat([1.0, 2.0, 3.0], np.array([3, 2, 3]) * needed), n)
    data = pd.DataFrame(
        {"topology": site, "risk": risk, "root_id": np.arange(len(site))}
    )
    edges = {name: [0, 1, 2, 3] for name in ("evt", "empirical")}
    counts, lists = inventory(domain, data, edges)
    assert all(x["deliverable"] == 210 and x["shortfall"] == 0 for x in counts)
    x = pd.DataFrame(lists)
    for _, part in x.groupby("method"):
        assert part.groupby("profile").root_id.nunique().eq(210).all()
        assert part.root_id.nunique() == 280
        light, heavy = (
            set(part[part.profile == k].root_id) for k in ("3:2:1", "1:2:3")
        )
        assert len(light - heavy) == len(heavy - light) == 70
    counts, lists = inventory(domain, data.iloc[:-1], edges)
    assert not lists and sum(x["shortfall"] for x in counts) == 2
    counts, lists = inventory(domain, data, {**edges, "empirical": [0, 1, 2, 2.99]})
    assert not lists and sum(x["shortfall"] for x in counts) == 105


def test_incomplete_pairs_use_all_root_bounds():
    base = pd.Series([True, True, True, False, False])
    after = pd.Series([False, False, True, True, False])
    good = pd.Series([True, True, True, True, False])
    row = paired(base, after, good)
    assert row["pairs"] == 4 and row["added"] == 1 and row["eliminated"] == 2
    assert row["difference"] == -0.25 and row["worst"] == 0 and row["best"] == -0.4
    with pytest.raises(ValueError):
        paired(base, after[::-1], good)
    missing = paired(base, after, good & False)
    assert np.isnan(missing["difference"]) and missing["worst"] == 1


def test_visible_endpoint_per_actor_and_best_whole_window():
    mask = np.array([[True, True, False], [False, True, True], [False, False, False]])
    truth = np.zeros((3, 3, 2))
    samples = np.zeros((2, 3, 3, 2))
    samples[0, 0, :, 0] = 4
    samples[1, 1, :, 0] = 6
    samples[:, ~mask] = 100
    ade, fde = distances(samples, truth, mask)
    np.testing.assert_array_equal(ade, [2, 3])
    np.testing.assert_array_equal(fde, [2, 3])


def test_recorded_history_groups_include_rejected_iterations():
    roster = pd.DataFrame(
        {"group": [1, 2], "window": ["a", "b"], "pool": "pair", "ranking": "random"}
    )
    rows = []
    for record in roster.itertuples(index=False):
        for method in ("original", "scored", "fallback"):
            aligned = record.group == 1 or method == "original"
            for i in range(2 if aligned and method != "original" else 1):
                rows.append(
                    {
                        "method": method,
                        "window": record.window,
                        "group": record.group,
                        "iteration": i,
                        "admitted": aligned,
                        "reason": "admitted" if aligned else "unaligned",
                        "ads_steps": 1 if aligned else 0,
                        "background_steps": 0,
                        "valid": aligned,
                        "violation": method == "scored",
                        "selected": 2 if aligned else np.nan,
                        "selection_s": 0,
                        "score_nonzero": False,
                        "changed": False,
                    }
                )
    data = groups(roster, pd.DataFrame(rows), 2)
    scored = data[data.method == "scored"]
    assert (
        scored.failure.sum() == 1
        and scored.steps.sum() == 2
        and scored.unaligned.sum() == 1
    )
    result = list(compare(data))[-1]
    assert result["gained"] == 1 and result["groups"] == 2


def test_incremental_claim_requires_robust_base_advantage():
    from collections import defaultdict

    from ads.comparison.acceptance_report import ARMS, effects

    roots = np.arange(500)
    frame = pd.DataFrame(
        {
            "root_id": roots,
            "paired": True,
            "prior": "tail",
            "usable": True,
            "world_valid_prefix": True,
            "clear": True,
            "progress_m": 1.0,
            "steps": 149,
            "batch_share_s": 1.0,
            **dict.fromkeys(
                ["stall", "end_risk", "missing", "truncated", "offroad", "conflict"],
                False,
            ),
        }
    )
    outcomes = []
    for arm, count in zip(ARMS, (100, 130, 10), strict=True):
        hit = roots < count
        outcomes.append(
            frame.assign(
                arm=arm, violation=hit, collision=hit, extended=hit, failure=hit
            )
        )
    data = pd.concat(outcomes, ignore_index=True)
    for incomplete in (False, True):
        if incomplete:
            missing = (data.arm == "Base") & data.root_id.ge(390)
            data.loc[missing, ["usable", "world_valid_prefix"]] = False
        result = defaultdict(list)
        effects(data, "both", {}, result)
        primary = [r for r in result["pairs"] if r["endpoint"] == "violation"]
        base, keep = primary
        assert base["tested"] and base["high99"] < 0
        assert keep["high99"] < 0 and keep["pairs"] == 500
        assert (
            bool(base["superior"])
            == bool(keep["tested"])
            == bool(keep["superior"])
            == (not incomplete)
        )
        assert not any(
            r["tested"] for r in result["pairs"] if r["endpoint"] != "violation"
        )
