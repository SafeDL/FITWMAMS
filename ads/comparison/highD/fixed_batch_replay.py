"""Check whether changing inference batch membership disrupts paired highD prefixes."""

from unittest.mock import patch

import pandas as pd
import torch

from ads.comparison.highD import continuation_modes as run
from ads.comparison.response_sensitivity import MODES, prefix


def compare(a, b):
    assert all(a[0][k] == b[0][k] for k in ("root", "instance", "policy_stream"))
    return prefix(
        *({"states": s, "handover": t["takeover_started"]} for _, s, t in (a, b))
    )


def replay(records, agent, mode, threshold):
    items = [run.audit.load_case(record) for record in records]
    slots = {item.instance_hash: i for i, item in enumerate(items)}
    original = run.modes.s.plans
    assert len(slots) == 16

    def fixed(policy, episodes, decision):
        # Fill inactive slots with an ignored copy. Never step a terminated episode.
        padded = [episodes[0]] * len(slots)
        keep = [slots[e.instance.instance_hash] for e in episodes]
        for i, ep in zip(keep, episodes, strict=True):
            padded[i] = ep
        plans = original(policy, padded, decision)
        return [plans[i] for i in keep]

    results = {}
    with patch.object(run.modes.s, "plans", fixed):
        engine = run.modes.Factory(mode, threshold)
        for ep in run.modes.evaluate(items, run.MODEL, agent, engine):
            row, states, entered = run.audit.describe(ep, mode)
            row["root"] = ep.instance.root_sample_id
            results[row["instance"]] = (row, states, {"takeover_started": entered})
    assert results.keys() == slots.keys()
    return results


def audit(arm, streams, threshold):
    agent = run.student() if arm == "B" else run.modes.policy(run.MODEL, "official")
    for start in range(0, len(streams), 16):
        old = [
            {
                r[0]["instance"]: r
                for r in pd.read_pickle(
                    run.OUT / "traces" / f"{arm}_{m}_{start:04}.pkl.gz"
                )
            }
            for m in MODES
        ]
        checks = {k: compare(old[0][k], old[1][k]) for k in old[0]}
        selected = {
            k
            for k, r in checks.items()
            if not r["prefix_match"]
            and old[0][k][0]["violation"] != old[1][k][0]["violation"]
        }
        if not selected:
            continue
        records = streams.iloc[start : start + 16].to_dict("records")
        new = [replay(records, agent, m, threshold) for m in MODES]
        print(arm, start, len(selected), flush=True)
        for uid, before in checks.items():
            after = compare(new[0][uid], new[1][uid])
            record = {
                "arm": arm,
                "batch_start": start,
                "instance": uid,
                "root": old[0][uid][0]["root"],
                "selected": uid in selected,
                "match_before": before["prefix_match"],
                "match_fixed": after["prefix_match"],
                "max_pos_before_m": before["max_pos_m"],
                "max_pos_fixed_m": after["max_pos_m"],
            }
            for m, old_mode, new_mode in zip(MODES, old, new, strict=True):
                a, b = old_mode[uid][0], new_mode[uid][0]
                assert a["policy_stream"] == b["policy_stream"]
                record[m + "_steps"] = b["steps"]
                record[m + "_outcome_changed"] = any(
                    a[k] != b[k] for k in ("collision", "offroad", "world_valid_prefix")
                )
                record[m + "_duration_changed"] = a["steps"] != b["steps"]
                record[m + "_progress_change_m"] = b["progress_m"] - a["progress_m"]
            yield record


def main():
    torch.set_num_threads(1)
    streams, threshold = run.bind()
    result = pd.DataFrame(
        r for arm in ("Base", "B") for r in audit(arm, streams, threshold)
    )
    assert not result.duplicated(["arm", "instance"]).any()
    print(result.groupby("arm").sum(numeric_only=True).T)
    result.to_csv(run.OUT / "fixed_batch_replay.csv", index=False)


if __name__ == "__main__":
    main()
