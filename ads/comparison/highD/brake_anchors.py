"""Protected highD identities shared by repair and evaluation."""

import pandas as pd

from ads.comparison.highD.challenge_pool import OUT, ROOT
from ads.diffusion_planner.repair_cohorts import OUTPUT, PRIOR, read


def protected(*, include_challenge=True):
    hashes = set(
        read(OUTPUT / "materials/split.json")["connected_roots"]["roots_to_component"]
    )
    for x in read(OUTPUT / "materials/keep_inventory.json")["rows"]:
        hashes.update([x["root"], x["instance"], x["parent"], x["exogenous"]])
    for path in ROOT.rglob("*_identities.json"):
        for x in read(path):
            hashes.update([x["root"], x["instance_id"], x["exogenous_sha256"]])
    for path in [
        PRIOR / "used_holdouts.csv",
        ROOT / "carl/repair/independent/paired.csv",
        *[OUTPUT / "independent" / f"{k}_generated.csv" for k in ("tail", "natural")],
    ]:
        hashes.update(
            pd.read_csv(
                path, usecols=["instance_id", "root", "exogenous_sha256"]
            ).values.ravel()
        )
    if not include_challenge:
        return hashes
    for path in [OUT / "pool.csv", OUT / "replication/pool.csv"]:
        hashes.update(
            pd.read_csv(path, usecols=["instance", "root", "exogenous"]).values.ravel()
        )
    return hashes
