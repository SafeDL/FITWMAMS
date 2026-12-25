"""Verify frozen Base episodes without loading a policy or generating scenarios."""

import json
from pathlib import Path

import pandas as pd

from ads.common.randomness import PolicyRandomContext
from ads.comparison import quota_study as q
from ads.comparison.frozen_tables import verify_table
from ads.comparison.protocol import SEED, sha256
from ads.comparison.quota_scale import OUTPUT, manifest

TAIL_FILES = (q.POOL, q.FRONT, q.INVENTORY, q.ROSTER, q.study.SIZE)


def _design(group, lock_path, files):
    """Check the data used for reporting. Execution still checks the full source lock."""
    domain, planner = q.study.GROUPS[group]
    lock = json.loads(lock_path.read_text())
    if (
        lock["master"] != SEED
        or lock["purpose"] != q.study.execution.MODE
        or lock["world"] != "Emp"
        or lock["shield"]
        or lock["batch"] != q.study.WIDTH
        or lock["per_domain"] != q.SIZE
        or lock["scales"][domain] != manifest(domain)
        or lock["weights"][group] != q.study.execution.weights(domain, planner)["Base"]
    ):
        raise ValueError(f"{group} 冻结配额协议不符 {lock_path}")
    for path in files:
        recorded = [v for k, v in lock["files"].items() if Path(k).name == path.name]
        if recorded != [sha256(path)]:
            raise ValueError(f"冻结配额输入摘要不符 {path}")
    return lock, sha256(lock_path)


def base_batches(group, *, lock_path=q.LOCK, files=TAIL_FILES, batches=q.batches):
    domain, planner = q.study.GROUPS[group]
    lock, digest = _design(group, lock_path, files)
    seen = set()
    for path, _, _, _, rows in batches(group):
        stamp, values = pd.read_pickle(path)
        outcomes = {r["instance"]: r for r in values}
        if (
            stamp != digest
            or len(values) != len(rows)
            or set(outcomes) != set(rows.instance_id)
            or len(outcomes) != len(values)
            or seen.intersection(outcomes)
        ):
            raise ValueError(f"冻结批次身份不符 {path}")
        seen.update(outcomes)
        ordered = []
        for entry in rows.itertuples():
            r = outcomes[entry.instance_id]
            if domain == "rounD":
                stream = PolicyRandomContext("diffusion_planner", SEED, "final_test", entry.root_id)
            else:
                stream = PolicyRandomContext(planner, SEED, "final_test", entry.instance_id)
            if (
                r["policy_stream"] != stream.identity
                or r["arm"] != "Base"
                or r["weight"] != lock["weights"][group]
                or r["violation"] != (r["collision"] or r["offroad"])
                or not 0 < r["steps"] <= 149
                or r["witness_steps"] < 0
            ):
                raise ValueError(f"冻结策略或计量不符 {path} {entry.instance_id}")
            if r["world_valid_prefix"] and r["violation"] and not {"shape", "verified"} <= r.keys():
                raise ValueError(f"冻结失效缺少复验记录 {path} {entry.instance_id}")
            ordered.append(r)
        yield path, rows, ordered
    if len(seen) != q.SIZE:
        raise ValueError(f"{group} 冻结样本数不符 {len(seen)}")


def outcomes(group, *, lock_path=q.LOCK, files=TAIL_FILES, batches=q.batches):
    inputs, records = [], []
    for _, rows, values in base_batches(group, lock_path=lock_path, files=files, batches=batches):
        inputs.append(rows)
        for row in values:
            row.pop("shape", None)
            records.append(row)
    x = pd.DataFrame(records).rename(columns={"instance": "instance_id"})
    if x.policy_stream.nunique() != q.SIZE:
        raise ValueError(f"{group} 策略随机源重复")
    x["usable"] = x.world_valid_prefix & ~x.truncated
    x["failure"] = x.violation & x.usable
    x["qualified"] = x.verified.eq(True)
    if (x.qualified & ~x.failure).any():
        raise ValueError(f"{group} 存在非有效失效的复验记录")
    return pd.concat(inputs).merge(x, on="instance_id", validate="1:1")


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
    verify_table(OUTPUT / "base_batches.csv", pd.DataFrame(files))


if __name__ == "__main__":
    main()
