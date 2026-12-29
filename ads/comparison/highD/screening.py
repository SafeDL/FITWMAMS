"""Recover the highD quota proposals, including references rejected before scoring."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common.instances import GeneratedInstance, array_hash, json_hash
from ads.comparison import acceptance_intake
from ads.comparison.highD.discovery import probe_risk, source
from ads.comparison.protocol import SEED, seed, sha256
from ads.comparison.quota_scale import OUTPUT
from process_dataset.shared.risk_bands import BANDS, classify

PROFILES = ("3:2:1", "2:2:2", "1:2:3")
PROPOSALS = OUTPUT / "highD_screening.csv"
DESIGN = OUTPUT / "quota_design.json"
HISTORICAL = Path("results/ads/highD/safety/retention/protocol.json")


def frozen_table(name):
    """The frozen manifest predates relocation of the quota directory."""
    design = json.loads(DESIGN.read_text())
    path = OUTPUT / name
    (digest,) = [v for k, v in design["files"].items() if Path(k).name == name]
    if design["master"] != SEED or sha256(path) != digest:
        raise ValueError(f"Frozen input changed: {name}")
    return pd.read_csv(path, float_precision="round_trip")


def limits():
    return json.loads(DESIGN.read_text())["scales"]["highD"]["evt"]


def replay_batch(generator, charge, expected, namespace):
    """Observe decoded references without changing qualification, batching or random streams."""
    seen = {}
    validate = GeneratedInstance.validate

    def remember(item):
        validate(item)
        seen[item.source_metadata["prior_draw_index"]] = item

    # GeneratedSource discards decoded instances on rejection. Capture them immediately
    # after validation, scoring only after the original intake code has finished.
    with patch.object(GeneratedInstance, "validate", remember):
        rows, items, _, steps = acceptance_intake.straight(generator)
    if (len(rows), len(items), steps) != (
        charge.proposed,
        charge.admitted,
        charge.background_steps,
    ):
        raise ValueError(f"Batch counts changed at {charge.layer}/{charge.batch}")
    result = pd.DataFrame(rows)
    # An invalid initial geometry is rejected before any reference exists.
    missing = ~result.proposal_index.isin(seen)
    if (
        not result.loc[missing, "reason"]
        .str.startswith("generated initial environment is invalid")
        .all()
    ):
        raise ValueError("Unexpected missing reference")
    scores = dict(zip(seen, probe_risk(list(seen.values())), strict=True))
    result["risk"] = result.proposal_index.map(scores).astype(float)
    passed = result.admitted
    for key in ("root_sha256", "exogenous_sha256", "risk"):
        np.testing.assert_array_equal(result.loc[passed, key], expected[key])

    # Recover the original identity namespace for comparison only. Never change
    # the live sampler assets, the qualification result or the sealed roster.
    indices = result.loc[passed, "proposal_index"]
    seeds = [generator.prior_identity(int(i))[0] for i in indices]
    np.testing.assert_array_equal(
        [json_hash({"seed": key, "assets": namespace}) for key in seeds], expected.root_id
    )
    np.testing.assert_array_equal(
        [array_hash(item.arrays(), namespace) for item in items], expected.instance_id
    )
    result["ordinal"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result.loc[passed, "ordinal"] = expected.ordinal.to_numpy()
    result["evt"] = "unscored"
    result.loc[~missing, "evt"] = classify(result.loc[~missing, "risk"], limits())
    np.testing.assert_array_equal(result.loc[passed, "evt"], expected.evt)
    return result.assign(layer=charge.layer, batch=charge.batch)[
        ["layer", "batch", "proposal_index", "ordinal", "admitted", "reason", "risk", "evt"]
    ]


def replay(chunk):
    torch.set_num_threads(1)
    (layer,) = chunk.layer.unique()
    generator, _, _ = source(seed("acceptance", "highD", layer), "tail", "final_test")
    original = json.loads(HISTORICAL.read_text())["assets"]["world_implementation"]
    namespace = dict(generator.assets, world_implementation=original)
    pool = frozen_table("quota_pool.csv")
    pool = pool[(pool.domain == "highD") & (pool.layer == layer)]
    generator.index = int(chunk.begin.iloc[0])
    tables = []
    for charge in chunk.itertuples():
        expected = pool.loc[pool.batch == charge.batch].sort_values("ordinal")
        tables.append(replay_batch(generator, charge, expected, namespace))
    print(layer, chunk.batch.min(), chunk.batch.max(), "verified", flush=True)
    return pd.concat(tables, ignore_index=True)


def read_proposals():
    data = pd.read_csv(PROPOSALS, float_precision="round_trip", dtype={"ordinal": "Int64"})
    costs = frozen_table("quota_admission.csv")
    costs = costs[costs.domain == "highD"].set_index(["layer", "batch"]).sort_index()
    counts = data.groupby(["layer", "batch"]).admitted.agg(["size", "sum"])
    pd.testing.assert_index_equal(counts.index, costs.index)
    np.testing.assert_array_equal(counts, costs[["proposed", "admitted"]])
    np.testing.assert_array_equal(data.proposal_index, data.groupby("layer").cumcount())
    np.testing.assert_array_equal(data.admitted, data.reason.eq("admitted"))
    np.testing.assert_array_equal(data.admitted, data.ordinal.notna())
    scored = data.risk.notna()
    np.testing.assert_array_equal(scored, data.evt.ne("unscored"))
    np.testing.assert_array_equal(
        classify(data.loc[scored, "risk"], limits()), data.loc[scored, "evt"]
    )
    pool = frozen_table("quota_pool.csv")
    fields = ["layer", "batch", "ordinal", "risk", "evt"]
    pd.testing.assert_frame_equal(
        data.loc[data.admitted, fields].reset_index(drop=True),
        pool.loc[pool.domain == "highD", fields].reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    return data


def deliveries():
    """Verify paired replacements per site without using any ADS outcomes."""
    pool = frozen_table("quota_pool.csv")
    roster = frozen_table("quota_roster.csv")
    plan = roster[roster.method == "evt"].merge(
        pool[["domain", "root_id", "topology", "risk", "evt"]],
        on=["domain", "root_id"],
        how="left",
        validate="m:1",
    )
    np.testing.assert_array_equal(plan.band, plan.evt)
    np.testing.assert_array_equal(plan.site, plan.topology)
    for (_, size), rows in plan.groupby(["domain", "size"]):
        groups = [
            rows[rows.profile == p].set_index("root_id", verify_integrity=True) for p in PROFILES
        ]
        for group, profile in zip(groups, PROFILES, strict=True):
            assert len(group) == size
            counts = pd.crosstab(group.site, group.band).reindex(columns=BANDS[:3], fill_value=0)
            target = np.array(profile.split(":"), dtype=int)
            np.testing.assert_array_equal(counts, np.outer(counts.sum(axis=1) // 6, target))
        for before, after in pairwise(groups):
            removed = before.loc[before.index.difference(after.index)]
            added = after.loc[after.index.difference(before.index)]
            assert len(removed) == size // 6
            assert removed.band.eq(BANDS[0]).all() and added.band.eq(BANDS[2]).all()
            pd.testing.assert_series_equal(
                removed.groupby("site").size(), added.groupby("site").size()
            )
    return plan


def main():
    ledger = frozen_table("quota_admission.csv")
    ledger = ledger.loc[ledger.domain == "highD"].sort_values(["layer", "batch"])
    ledger["begin"] = ledger.groupby("layer").proposed.cumsum() - ledger.proposed
    jobs = [group for _, group in ledger.groupby(["layer", ledger.batch // 25])]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as workers:
        data = pd.concat(workers.map(replay, jobs), ignore_index=True)
    data.to_csv(PROPOSALS, index=False)
    print(PROPOSALS, pd.crosstab(data.evt, data.admitted), data.reason.value_counts(), sep="\n")


if __name__ == "__main__":
    main()
