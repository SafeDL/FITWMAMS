"""Read frozen M1 Base episodes in Step E order without invoking a policy."""

import pandas as pd

from ads.common.randomness import PolicyRandomContext
from ads.comparison import quota_study as q
from ads.comparison.protocol import SEED, sha256
from ads.comparison.quota_scale import OUTPUT, manifest


def base_batches(group):
    domain, planner = q.study.GROUPS[group]
    lock, digest = q.check(group)
    assert lock["scales"][domain] == manifest(domain)
    panel = q.study.inputs(domain, q.SIZE)
    tail = panel.loc[panel.paired & panel.prior.eq("tail")].reset_index(drop=True)
    fields = [
        "layer",
        "batch",
        "ordinal",
        *q.study.intake.IDENTITIES,
        "risk",
        "topology",
    ]
    offset = 0
    for path, _, _, _, rows in q.batches(group):
        original = tail.iloc[offset : offset + len(rows)]
        pd.testing.assert_frame_equal(
            original[fields].reset_index(drop=True),
            rows[fields].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        stamp, values = pd.read_pickle(path)
        assert stamp == digest and len(values) == len(rows)
        outcomes = {r["instance"]: r for r in values}
        ordered = []
        for entry in original.itertuples():
            r = outcomes[entry.instance_id]
            stream = (
                entry.policy_stream
                if domain == "rounD"
                else PolicyRandomContext(
                    planner, SEED, "final_test", entry.instance_id
                ).identity
            )
            assert r["policy_stream"] == stream
            assert r["arm"] == "Base" and r["weight"] == lock["weights"][group]
            assert r["violation"] == (r["collision"] or r["offroad"])
            assert 0 < r["steps"] <= 149 and r["witness_steps"] >= 0
            if r["world_valid_prefix"] and r["violation"]:
                assert "shape" in r and "verified" in r
            ordered.append(r)
        yield path, original, ordered
        offset += len(rows)
    assert offset == len(tail) == q.SIZE


def main():
    files = []
    for group in q.study.GROUPS:
        streams = set()
        for path, bank, values in base_batches(group):
            streams.update(r["policy_stream"] for r in values)
            files.append(
                {
                    "group": group,
                    "layer": bank.layer.iloc[0],
                    "batch": bank.batch.iloc[0],
                    "first_ordinal": bank.ordinal.iloc[0],
                    "n": len(bank),
                    "file": str(path.relative_to(OUTPUT)),
                    "sha256": sha256(path),
                }
            )
        assert len(streams) == q.SIZE
    index = OUTPUT / "base_batches.csv"
    table = pd.DataFrame(files)
    if index.exists():
        assert index.read_text() == table.to_csv(index=False)
    else:
        table.to_csv(index, index=False)


if __name__ == "__main__":
    main()
