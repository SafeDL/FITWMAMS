"""Offline teacher support check on failed Full prefixes.

This uses the old development roster and retrospective witness offsets only.
No control action has access to the failure time. No labels enter training.
"""

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ads.carl.exiD.student_return import (
    PILOT,
    dev,
    due,
    resume,
    safe_background,
    sha256,
    verified_world,
    witness,
)


def starts(terminal):
    # Same retrospective offsets as highway_witness.verify, deduplicated at zero.
    return list(
        dict.fromkeys(
            max(t for t in range(max(0, terminal - gap) + 1) if due(t))
            for gap in (15, 40, 70)
        )
    )


def outcome(world):
    if not safe_background(world):
        return "background"
    if verified_world(world):
        return "safe"
    contact = world.first_contact_frame[0] >= 0
    if contact and world.offroad[0]:
        return "both"
    if contact:
        return "collision"
    if world.offroad[0]:
        return "offroad"
    raise ValueError("Unclassified outcome")


def branches(entry, data, start):
    previous = sum(due(t) for t in range(start))
    action = data["actions"][previous - 1] if previous else np.zeros(2)
    original, records = resume(entry, assets, "Full", data, "", start, action)
    assert original.frame == int(data["physics_steps"])
    for key in ("trace", "present", "commands"):
        np.testing.assert_array_equal(
            getattr(original, key)[: len(data[key])], data[key]
        )
    np.testing.assert_array_equal(
        [r["action"] for r in records], data["actions"][previous:]
    )
    assert bool(original.offroad[0]) == bool(data["departure"])
    assert (original.first_contact_frame[0] >= 0) == bool(data["collision"])
    for name in ("Base", "yield", "clear"):
        if name == "Base":
            teacher, labels = resume(entry, assets, name, data, "", start, action)
        else:
            teacher, labels = witness.execute_response(
                entry,
                assets,
                data["commands"][:start, 0],
                witness.RESPONSE_FAMILIES[name][0],
            )
            for key in ("trace", "present", "commands"):
                n = start if key == "commands" else start + 1
                np.testing.assert_array_equal(getattr(teacher, key)[:n], data[key][:n])
        assert labels[0]["frame"] == start
        yield {
            "policy": name,
            "student": outcome(original),
            "action_gap": float(
                np.linalg.norm(np.subtract(labels[0]["action"], records[0]["action"]))
            ),
            **handoffs(entry, teacher, labels, start),
        }


def handoffs(entry, base, labels, start):
    result = {
        "teacher": outcome(base),
        "teacher_steps": base.frame,
    }
    source = {k: getattr(base, k) for k in ("trace", "present", "commands")}
    for h in (2, 4):
        end = start + 5 * (h // 2)
        if base.frame <= end:
            # An unsafe or completed teacher prefix has no student decision.
            result[f"return_{h}"] = "no_return"
            result[f"steps_{h}"] = 0
            continue
        assert labels[h]["frame"] == end
        live, _ = resume(
            entry, assets, "Full", source, "", end, labels[h - 1]["action"]
        )
        result[f"return_{h}"] = outcome(live)
        result[f"steps_{h}"] = live.frame
    return result


def evaluate(job):
    i, expected = job
    entry = cases[i]
    meta = entry[0]
    key = meta["instance_id"]
    path = dev.DEV / "Full" / (key + ".npz")
    assert sha256(path) == expected
    rows = []
    with np.load(path) as data:
        assert str(data["instance"]) == key and str(data["arm"]) == "Full"
        assert data["violation"] and data["world_valid_prefix"]
        terminal = int(data["physics_steps"])
        for start in starts(terminal):
            rows.extend(
                {
                    "instance": key,
                    "root": meta["root_sha256"],
                    "exogenous": meta["exogenous_sha256"],
                    "start": start,
                    "terminal": terminal,
                    **branch,
                }
                for branch in branches(entry, data, start)
            )
    return rows


def budget_trace(results, outcomes, roster, reselect):
    """Account for a single forward pass using recorded branch durations."""
    library = results[results.policy != "Base"].sort_values(
        ["start", "policy"], ascending=[False, False]
    )
    candidates = {key: group for key, group in library.groupby("instance")}
    student = outcomes.set_index("instance")
    assert set(candidates) == set(
        student.index[student.violation & student.world_valid_prefix]
    )
    rows = []
    for key in roster.instance:
        steps = int(student.loc[key, "physics_steps"])
        audited, success = 0, False
        if key in candidates:
            for row in candidates[key].itertuples():
                steps += row.teacher_steps
                # Eligibility uses the teacher end time, not the student outcome.
                if row.teacher != "safe" or row.teacher_steps <= row.start + 5:
                    continue
                assert row.steps_2 > 0
                if reselect:
                    steps += row.steps_2
                    if row.return_2 != "safe":
                        continue
                # The first-complete baseline commits before seeing this label.
                audited = row.steps_2
                success = row.return_2 == "safe"
                break
        rows.append((steps, audited, success))
    return np.asarray(rows, dtype=np.int64)


def budget_summary(results, outcomes, roster):
    """Fixed-pool sensitivity to traversal order. Permutations are not new samples."""
    first, revised = [
        budget_trace(results, outcomes, roster, flag) for flag in (False, True)
    ]
    rng = np.random.default_rng(20260926)
    order = rng.uniform(size=(5000, len(first))).argsort(axis=1)
    for count_audit in (False, True):
        limit = first[:, 0].sum() + count_audit * first[:, 1].sum()
        wins = []
        for label, data in (("first", first), ("reselect", revised)):
            cost = data[:, 0] + count_audit * data[:, 1]
            # Do not skip a root or use a partial result when the cap runs out.
            accepted = cost.cumsum() <= limit
            completed = cost[order].cumsum(axis=1) <= limit
            wins.append((completed * data[:, 2][order]).sum(axis=1))
            print(
                label,
                "charge audit",
                count_audit,
                "total",
                cost.sum(),
                "cap",
                limit,
                "completed roots",
                accepted.sum(),
                "successful roots",
                data[accepted, 2].sum(),
            )
        diff = wins[1] - wins[0]
        print(
            "Paired order sensitivity, min/Q2.5/median/Q97.5/max",
            np.quantile(diff, [0, 0.025, 0.5, 0.975, 1]),
            "win/tie/loss",
            (diff > 0).sum(),
            (diff == 0).sum(),
            (diff < 0).sum(),
        )


def summarize(results):
    keys = ["root", "start"]
    assert results.groupby(keys).student.nunique().eq(1).all()
    assert results.groupby(keys).policy.nunique().eq(3).all()
    assert results.student.isin(["collision", "offroad", "both"]).all()
    print(pd.crosstab([results.policy, results.teacher], results.return_2))
    print("Unique roots, each column requires full teacher success")
    passed = results[results.teacher == "safe"].copy()
    passed["observable"] = passed.return_2 != "no_return"
    passed["two"] = passed.return_2 == "safe"
    passed["four"] = passed.return_4 == "safe"
    pool = passed[passed.policy != "Base"]
    for name, rows in [*passed.groupby("policy"), ("either response", pool)]:
        counts = rows.groupby("root")[["observable", "two", "four"]].any()
        print(name, len(counts), counts.sum().to_dict())

    # Table order follows the established 15/40/70 lookbacks and yield/clear.
    # Compare labels only inside the common support. Never discard the other
    # roots from coverage or cost accounting.
    eligible = pool[pool.observable].sort_values(
        ["root", "start", "policy"], ascending=[True, False, False]
    )
    first = eligible.drop_duplicates("root").set_index("root")
    short = eligible[eligible.two].drop_duplicates("root").set_index("root")
    shared = first.loc[short.index]
    print("First full response, observable roots, any passing short response")
    print(int(first.two.sum()), len(first), len(short))
    print("Changed starting frame by changed response direction")
    print(pd.crosstab(shared.start != short.start, shared.policy != short.policy))
    print("Same candidates at two and four decisions")
    print(pd.crosstab(eligible.return_2, eligible.return_4))
    print("All physical steps including prefix replays, one Full check per start")
    print(
        results.drop_duplicates(keys).terminal.sum()
        + results[["teacher_steps", "steps_2", "steps_4"]].to_numpy().sum()
    )


def main():
    global cases, assets
    frozen = dev.read(dev.DEV / "frozen_weights.json")
    protocol = dev.read(dev.DEV / "protocol.json")
    assert sha256(dev.DEV / "protocol.json") == frozen["protocol"]
    assert sha256(dev.DEV / "outcomes.csv") == frozen["development"]
    assert sha256(Path(dev.execute.__code__.co_filename)) == protocol["executor"]
    assert sha256(dev.WORLD / "world_assets/frozen.json") == protocol["world"]
    assert sha256(dev.ROSTER) == protocol["roster"]
    roster = pd.read_csv(dev.ROSTER)
    dev.disjoint("exiD", roster)
    cases = list(dev.entries("exiD"))
    actual = {
        (m["instance_id"], m["root_sha256"], m["exogenous_sha256"]) for m, *_ in cases
    }
    assert len(cases) == len(actual) == roster.root.nunique() == 448
    assert actual == set(zip(roster.instance, roster.root, roster.exogenous))
    assets = dev.world_assets(dev.Observations("exiD", dev.WORLD))
    table = pd.read_csv(dev.DEV / "outcomes.csv").query("arm=='Full'")
    failed = table[table.violation & table.world_valid_prefix].set_index("instance")
    jobs = [
        (i, failed.loc[m["instance_id"], "sha256"])
        for i, (m, *_) in enumerate(cases)
        if m["instance_id"] in failed.index
    ]
    assert len(jobs) == len(failed)
    rows = []
    with get_context("fork").Pool(6) as pool:
        for n, batch in enumerate(pool.imap(evaluate, jobs), 1):
            rows.extend(batch)
            if n % 25 == 0:
                print(n, "of", len(jobs), flush=True)
    results = pd.DataFrame(rows)
    assert not results.duplicated(["root", "start", "policy"]).any()
    assert len(results) == 3 * sum(len(starts(t)) for t in failed.physics_steps)
    summarize(results)
    budget_summary(results, table, roster)
    results.to_csv(PILOT / "teacher_support.csv", index=False)


if __name__ == "__main__":
    main()
