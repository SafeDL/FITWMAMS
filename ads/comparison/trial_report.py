"""Reconcile charged events, paired root streams and per-round discovery outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from ads.comparison import discovery_decision as rules
from ads.comparison import discovery_tables as metrics
from ads.comparison import discovery_trial as trial
from ads.comparison.protocol import SEED, TABLES, freeze, sha256


def directory(domain, planner, stage, index, arm):
    return (
        trial.controls.location(domain, "tail").parent.parent
        / stage
        / planner
        / str(index)
        / arm
    )


def verify_events(data, events, limit):
    assert data.attempt.tolist() == list(range(len(data)))
    assert (events.paid > 0).all() and events.end.iloc[-1] == limit
    assert (events.start + events.paid).equals(events.end)
    assert np.array_equal(events.start, events.end.shift(fill_value=0))
    assert data.physical_steps.sum() == limit
    for phase in ("background", "ads", "witness"):
        x = events[events.phase == phase].set_index("attempt", verify_integrity=True)
        assert np.array_equal(
            data[phase + "_steps"], x.paid.reindex(data.attempt, fill_value=0)
        )
    assert (
        data.loc[data.eligible, "selected"].all()
        and data.loc[data.selected, "admitted"].all()
    )
    assert data.loc[data.admitted, "instance_id"].is_unique
    assert data.loc[data.F, "outcome_sha256"].notna().all()
    assert (data.Q <= data.F).all()
    assert (
        data.loc[data.F, "f_at"].le(limit).all()
        and data.loc[data.Q, "q_at"].le(limit).all()
    )
    for key, phase in (("F", "ads"), ("Q", "witness")):
        completed = data.loc[data[key]]
        times = events[events.phase == phase].set_index("attempt").end
        assert np.array_equal(
            times.loc[completed.attempt], completed[key.lower() + "_at"]
        )
    if "parent_attempt" in data:
        for r in data[data.parent_attempt.notna()].itertuples():
            assert 0 <= r.parent_attempt < r.attempt
            assert data.loc[int(r.parent_attempt), "root_id"] == r.root_id


def verify_rank(data, arm, limit):
    if arm not in trial.RANK:
        return
    for _, x in data[data.operator.eq("ranked")].groupby("batch"):
        cost = x.intake_at.iloc[0] + x.background_steps.sum()
        if cost == limit:
            assert not x.selected.any()
            continue
        assert len(x) == trial.controls.WIDTH
        expected = trial.ordered(x.to_dict("records"), trial.RANK[arm])
        order = x[x.selected].sort_values("rank") if expected else x[x.selected]
        assert order.attempt.tolist() == [r["attempt"] for r in expected]
        if expected:
            assert order.before.iloc[0] == cost
            if len(order) > 1 and pd.notna(order.before.iloc[1]):
                assert order.before.iloc[1] == order.after.iloc[0]


def measure(domain, planner, stage, index, arm):
    root = directory(domain, planner, stage, index, arm)
    spec = json.loads((root / "protocol.json").read_text())
    limit = trial.PILOT if stage == "pilot_steps" else trial.LIMIT
    assert spec["limit"] == limit and spec["master"] == SEED and not spec["shield"]
    assert (
        spec["stage"],
        spec["run"],
        spec["arm"],
        spec["domain"],
        spec["planner"],
    ) == (stage, index, arm, domain, planner)
    data = pd.read_csv(
        root / "attempts.csv.gz", float_precision="round_trip", low_memory=False
    )
    events = pd.read_csv(root / "events.csv.gz")
    verify_events(data, events, limit)
    verify_rank(data, arm, limit)
    shapes = {}
    for r in data[data.F].itertuples():
        trace = pd.read_pickle(root / "traces" / f"{r.attempt:06}.pkl.gz")
        assert not r.Q or "original" in trace
        assert sum(y["steps"] for y in trace["runs"]) == r.ads_steps + r.witness_steps
        shapes[r.attempt] = trace["shape"]
    tag = {
        "domain": domain,
        "ads": planner,
        "stage": stage,
        "run": index,
        "arm": arm,
        "stream": spec["stream"],
    }
    checkpoints = [
        {
            **tag,
            "percent": p,
            **metrics.counts(
                data.sort_values("f_at"), "outcome_sha256", shapes, limit * p // 100
            ),
        }
        for p in metrics.CHECKPOINTS
    ]
    actual = data[data.eligible]
    distinct = data[data.F].sort_values("f_at").drop_duplicates("outcome_sha256")
    by_context = (
        distinct.groupby(
            ["maneuver", "collision", "offroad", "outside_support"], dropna=False
        )
        .size()
        .rename("n")
        .reset_index()
    )
    cost = {
        **checkpoints[-1],
        "weight": spec["weight"],
        "attempts": len(data),
        "admitted": data.admitted.sum(),
        "executed": len(actual),
        "rejected": (~data.admitted).sum(),
        "unselected": (data.admitted & ~data.selected).sum(),
        "censored": data.reason.eq("budget_censored").sum(),
        "invalid": actual.world_valid_prefix.eq(False).sum(),
        "outside": actual.outside_support.eq(True).sum(),
        "outside_failures": distinct.outside_support.eq(True).sum(),
        "elapsed_s": data.wall_s.iloc[0],
        "setup_s": data.setup_s.iloc[0],
        "throughput": limit / data.wall_s.iloc[0],
        **{
            k: data[k].sum()
            for k in (
                "background_steps",
                "ads_steps",
                "witness_steps",
                "intake_s",
                "sort_s",
                "execute_s",
            )
        },
    }
    return data, cost, checkpoints, by_context.assign(**tag)


def reconcile(group):
    ref = group["fresh"]
    for arm in ("full", "highest_risk"):
        other = group[arm]
        fields = [
            "root_id",
            "instance_id",
            "background_steps",
            "ads_steps",
            "witness_steps",
            "F",
            "Q",
            "outcome_sha256",
        ]
        for x in (ref, other):
            assert x.operator.eq("shared").is_monotonic_decreasing
        pd.testing.assert_frame_equal(
            ref[ref.operator == "shared"][fields],
            other[other.operator == "shared"][fields],
            check_dtype=False,
        )
        fresh = other[other.parent.isna()].reset_index(drop=True)
        n = min(len(ref), len(fresh))
        assert n > 0 and fresh.root_id.head(n).equals(ref.root_id.head(n))
        assert fresh.instance_id.head(n - 1).equals(ref.instance_id.head(n - 1))
    a = set(ref.root_id)
    assert a.isdisjoint(group["natural_gap"].root_id)


def report(stage):
    rounds = (
        1
        if stage == "pilot_steps"
        else json.loads((TABLES / "discovery_design.json").read_text())["rounds"]
    )
    prefix = "pilot" if stage == "pilot_steps" else "formal"
    costs, curves, contexts, pairs, tests = [], [], [], [], []
    for d, planner in trial.run.GROUPS.values():
        seen = set()
        for i in range(rounds):
            arms = {}
            now = set()
            for arm in rules.FORMAL:
                data, row, quarter, context = measure(d, planner, stage, i, arm)
                arms[arm] = data
                for k in trial.KEYS:
                    if k in data:
                        now.update(data.loc[data.admitted, k].dropna())
                costs.append(row)
                curves.extend(quarter)
                contexts.append(context)
            reconcile(arms)
            assert seen.isdisjoint(now)
            seen.update(now)
        if stage == "formal":
            paired, test = rules.formal_counts(
                pd.DataFrame(costs[-4 * rounds :]), rounds
            )
            pairs.append(paired.assign(domain=d, ads=planner))
            tests.append(test.assign(domain=d, ads=planner))
    table = pd.DataFrame(costs)
    assert table.groupby(["domain", "ads"]).weight.nunique().eq(1).all()
    for key, part in (
        ("cost", table),
        ("checkpoints", pd.DataFrame(curves)),
        ("context", pd.concat(contexts)),
    ):
        part.to_csv(TABLES / f"{prefix}_{key}.csv", index=False)
    if tests:
        pd.concat(pairs).to_csv(TABLES / "formal_differences.csv", index=False)
        pd.concat(tests).to_csv(TABLES / "formal_tests.csv", index=False)
    print(
        table[
            [
                "domain",
                "ads",
                "arm",
                "run",
                "budget",
                "throughput",
                "failure_distinct",
                "witnessed_distinct",
            ]
        ].to_string(index=False)
    )


def design(rounds):
    costs = TABLES / "pilot_cost.csv"
    pilot = pd.read_csv(costs)
    assert len(pilot) == 20 and pilot.budget.eq(trial.PILOT).all()
    assert pilot.groupby(["domain", "ads"]).arm.nunique().eq(4).all()
    plans = []
    for n in (3, 14, 20):
        minimum = next(
            (w for w in range(n + 1) if binom.sf(w - 1, n, 0.5) <= rules.ALPHA), None
        )
        for probability in (0.8, 0.85, 0.9):
            power = (
                binom.sf(minimum - 1, n, probability) if minimum is not None else 0.0
            )
            plans.append(
                {
                    "rounds": n,
                    "steps": 20 * n * trial.LIMIT,
                    "minimum_wins": minimum,
                    "assumed_win_rate": probability,
                    "single_power": power,
                    "group_lower": max(0.0, 3 * power - 2),
                    "all_lower": max(0.0, 15 * power - 14),
                    "process_hours": n
                    * trial.LIMIT
                    * (1 / pilot.throughput).sum()
                    / 3600,
                }
            )
    pd.DataFrame(plans).to_csv(TABLES / "discovery_planning.csv", index=False)
    if rounds:
        freeze(
            TABLES / "discovery_design.json",
            {
                "master": SEED,
                "rounds": rounds,
                "steps": trial.LIMIT,
                "total": 20 * rounds * trial.LIMIT,
                "selected": trial.choice(),
                "arms": list(rules.FORMAL),
                "primary": "failure_distinct",
                "alpha": rules.ALPHA,
                "claim": "descriptive"
                if rounds == 3
                else "all_three_opponents_per_group",
                "pilot": sha256(costs),
                "source": sha256(Path(trial.__file__)),
                "report": sha256(Path(__file__)),
                "decision": sha256(Path(rules.__file__)),
                "allocation": sha256(Path(trial.allocation.__file__)),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot_steps", "formal", "design"))
    p.add_argument("rounds", type=int, nargs="?", choices=(3, 14, 20))
    args = p.parse_args()
    if args.stage == "design":
        design(args.rounds)
    else:
        report(args.stage)
