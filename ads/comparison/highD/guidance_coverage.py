"""Trace each verified supply failure through handback and frozen coverage selection."""

import json

import numpy as np
import pandas as pd

from ads.comparison.closed_loop_figures import DATA_DIR, GROUPS
from ads.comparison.highD.guidance_replay import evidence
from process_dataset.shared.recording_split import sha256

CSV = DATA_DIR / "guidance_coverage.csv"
KEEP = "retained"
ZERO = "zero_gain"
FAILED = "no_verified_handback"


def group_flow(group):
    """Recompute selection in memory without writing to the sealed training directories."""
    from ads.comparison import natural_repair_selection as selection
    from ads.failure_search.submodular_coverage import SubmodularCoverage

    root = selection.supply.folder(group)
    sel = selection.selection_dir(group)
    spec = json.loads((sel / "protocol.json").read_text())
    assert spec["rule"] == "marginal_gain_gt_zero"
    assert spec["supply_protocol_sha256"] == sha256(root / "protocol.json")
    assert spec["choices_sha256"] == sha256(root / "choices.csv.gz")
    assert spec["capacity_sha256"] == sha256(sel / "capacity.csv")
    choices = pd.read_csv(root / "choices.csv.gz")
    minimal = choices[choices.arm.eq("minimal")].set_index(
        "instance_id", verify_integrity=True
    )
    assert not minimal.censored.any()
    assert minimal.found.equals(minimal.outcome.eq("qualified"))
    assert (
        minimal.loc[minimal.found, "returned"] < minimal.loc[minimal.found, "steps"]
    ).all()
    pool, mode = selection._load_sealed_pool(group)
    assert (
        mode == "witnessed_Q"
        and pool.Q.all()
        and set(pool.instance_id) == set(minimal.index)
    )
    assert pool.outcome_sha256.is_unique
    live, cap = selection._select_one(
        group, pool, choices, selection.MAIN_CANDIDATE, "minimal"
    )
    saved = selection.load_roster(group, selection.MAIN_CANDIDATE)
    assert live.instance_id.equals(saved.instance_id)
    np.testing.assert_allclose(live.marginal_gain, saved.marginal_gain, atol=1e-12)
    assert cap["eligible"] == minimal.found.sum() and cap["selected"] == len(saved)
    order = saved.set_index("instance_id", verify_integrity=True)
    out = pool[["instance_id", "run", "attempt"]].copy()
    out["group"] = group
    out["handback"] = out.instance_id.map(minimal.outcome)
    out["rank"] = (out.instance_id.map(order.selection_rank) + 1).astype("Int64")
    out["outcome"] = np.select(
        [out["rank"].notna(), out.handback.eq("qualified")],
        [KEEP, ZERO],
        default=FAILED,
    )
    out["gain"] = out.instance_id.map(order.marginal_gain)
    out.loc[out.outcome.eq(ZERO), "gain"] = 0.0
    if group == "carl":
        example = evidence()[0]
        assert (
            out.loc[out.instance_id.eq(example["instance_id"]), "outcome"].item()
            == ZERO
        )
        # Check the D1 example against all four scales, in the actual retained order.
        coverage = SubmodularCoverage()
        for row in saved.itertuples():
            coverage.add(
                row.root_id,
                (row.risk_band, row.causal_class),
                pd.read_pickle(row.path)["shape"],
            )
        assert (
            coverage.marginal_gain(
                example["root_id"],
                (example["risk_band"], example["causal_class"]),
                pd.read_pickle(example["path"])["shape"],
            )
            == 0
        )
    return out[
        [
            "group",
            "run",
            "attempt",
            "instance_id",
            "handback",
            "outcome",
            "rank",
            "gain",
        ]
    ]


def read(frame=None):
    if frame is None:
        frame = pd.read_csv(CSV, dtype={"rank": "Int64"}, float_precision="round_trip")
    assert not frame.duplicated(["group", "run", "attempt"]).any()
    assert not frame.duplicated(["group", "instance_id"]).any()
    assert set(frame.group) == set(GROUPS)
    assert frame.outcome.isin([KEEP, ZERO, FAILED]).all()
    assert frame.handback.eq("qualified").equals(frame.outcome.ne(FAILED))
    assert frame.gain.isna().equals(frame.outcome.eq(FAILED))
    assert frame.gain.eq(0).equals(frame.outcome.eq(ZERO))
    assert frame.gain.gt(0).equals(frame.outcome.eq(KEEP))
    assert frame["rank"].notna().equals(frame.outcome.eq(KEEP))
    caps = pd.read_csv(DATA_DIR / "natural_repair_capacity.csv")
    caps = caps[caps.candidate.eq("minimal_k_star_natural")].set_index(
        "group", verify_integrity=True
    )
    counts = pd.crosstab(frame.group, frame.outcome).loc[
        list(GROUPS), [KEEP, ZERO, FAILED]
    ]
    gains = {}
    for group, part in frame.groupby("group"):
        assert set(part.run) == {0, 1, 2}
        cap = caps.loc[group]
        assert (
            counts.at[group, KEEP] == cap.selected
            and counts.at[group, ZERO] == cap.dropped_zero_gain
        )
        assert len(part) - counts.at[group, FAILED] == cap.eligible
        ranked = part[part.outcome.eq(KEEP)].sort_values("rank")
        np.testing.assert_array_equal(
            ranked["rank"].to_numpy(int), np.arange(1, len(ranked) + 1)
        )
        gains[group] = ranked.gain.to_numpy()
        assert np.all(np.diff(gains[group]) <= 1e-12)
        np.testing.assert_allclose(
            gains[group].sum(), [cap.utility_F, cap.full_pool_utility_F]
        )
    return counts, gains


if __name__ == "__main__":
    result = pd.concat([group_flow(g) for g in GROUPS], ignore_index=True)
    print(read(result)[0])
    result.to_csv(CSV, index=False)
    print(CSV)
