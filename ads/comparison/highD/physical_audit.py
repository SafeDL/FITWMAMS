"""Rehash available historical physical inputs without replaying any policy."""

from multiprocessing import get_context

import numpy as np
import pandas as pd

from ads.common.instances import array_hash
from ads.comparison.highD.safety_stream import CACHE, DEST
from ads.comparison.protocol import sha256
from ads.diffusion_planner.repair_cohorts import read


def identity(path):
    with np.load(path) as data:
        keys = ("initial_states", "vehicle_dimensions", "valid")
        return path.stem, array_hash({k: data[k] for k in keys}, {}) if set(
            keys
        ) <= set(data.files) else None


if __name__ == "__main__":
    table = pd.read_csv(DEST / "streams.csv")
    assert read(DEST / "seal.json")["streams"] == sha256(DEST / "streams.csv")
    ids = set(table.instance)
    with get_context("fork").Pool(3) as pool:
        rows = list(pool.imap_unordered(identity, CACHE.glob("*.npz"), chunksize=128))
    a = pd.DataFrame(rows, columns=["instance", "physical"])
    prior = a[~a.instance.isin(ids)]
    fresh = a[a.instance.isin(ids)]
    assert len(table.merge(fresh)) == len(table)
    assert not set(prior.physical) & set(table.physical)
    pd.DataFrame(
        [
            dict(
                files=len(a),
                historical=len(prior),
                unavailable=prior.physical.isna().sum(),
                distinct=prior.physical.nunique(),
                fresh=len(fresh),
                overlap=0,
            )
        ]
    ).to_csv(DEST / "physical_audit.csv", index=False)
