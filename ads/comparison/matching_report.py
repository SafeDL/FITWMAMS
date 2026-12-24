"""Check physical ledgers and paired roots, then aggregate at the round level."""

import argparse
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd

from ads.comparison import matching_search as study
from ads.comparison.protocol import TABLES, sha256
from ads.failure_search import trajectory_diversity as metrics
from ads.failure_search.matching import offline

LIMIT = study.trial.LIMIT
SIG = "outcome_sha256"
METRICS = (
    "failure_distinct",
    "failure_roots",
    "witnessed_distinct",
    "witnessed_roots",
    "matches_1s",
    "matches_2s",
    *(f"witnessed_cover_{r:g}m" for r in metrics.RADII_M),
)


def read(job):
    path = study.path(*job)
    receipt = json.loads((path / "receipt.json").read_text())
    assert all(sha256(path / f) == value for f, value in receipt.items())
    protocol = json.loads((path / "protocol.json").read_text())
    assert json.loads((path / "isolation.json").read_text())["design"] == sha256(
        study.DESIGN
    )
    data = pd.read_csv(
        path / "attempts.csv.gz", low_memory=False, dtype=study.IDENTITY_TYPES
    )
    events = pd.read_csv(path / "events.csv.gz")
    paid = ["background_steps", "ads_steps", "witness_steps"]
    assert len(data) > 0 and np.array_equal(data.attempt, np.arange(len(data)))
    assert data.physical_steps.sum() == events.paid.sum() == protocol["limit"] == LIMIT
    assert data[paid].sum(axis=1).eq(data.physical_steps).all()
    assert (
        events.start.eq(events.end.shift(fill_value=0)).all()
        and events.paid.eq(events.end - events.start).all()
    )
    by_run = events.groupby(["attempt", "phase"]).paid.sum().unstack(fill_value=0)
    by_run = by_run.reindex(
        index=data.attempt, columns=["background", "ads", "witness"], fill_value=0
    )
    assert np.array_equal(data[paid], by_run)
    assert not (data.Q & ~data.F).any()
    assert data.loc[data.admitted, "instance_id"].is_unique
    assert data.loc[data.F, SIG].notna().all() and data.f_at.notna().equals(data.F)
    assert data.q_at.notna().equals(data.Q)
    assert data.loc[data.F, "f_at"].eq((data.before + data.ads_steps)[data.F]).all()
    assert data.loc[data.Q, "q_at"].eq(data.loc[data.Q, "after"]).all()
    for label in ("f_at", "q_at"):
        assert data[label].dropna().le(LIMIT).all()
    eligible = data[data.eligible]
    assert eligible.violation.eq(eligible.collision | eligible.offroad).all()
    assert eligible.F.eq(eligible.violation & eligible.world_valid_prefix).all()
    return protocol, data


def summarize(job):
    group, stage, index, arm = job
    folder = study.path(*job)
    protocol, data = read(job)
    tag = {
        "group": group,
        "stage": stage,
        "run": index,
        "arm": arm,
        "stream": protocol["stream"],
        "domain": protocol["domain"],
        "planner": protocol["planner"],
    }
    shapes = {}
    for row in data[data.F].itertuples():
        trace = pd.read_pickle(folder / "traces" / f"{row.attempt:06}.pkl.gz")
        assert (
            sum(r["steps"] for r in trace["runs"]) == row.ads_steps + row.witness_steps
        )
        if row.Q:
            assert "original" in trace
        shapes[row.attempt] = trace["shape"]
    counts = metrics.counts(data, SIG, shapes, LIMIT)
    curve = []
    for steps in np.linspace(0, LIMIT, 21).astype(int):
        q = (
            data[data.Q & data.q_at.le(steps)]
            .sort_values(["q_at", "attempt"])
            .drop_duplicates(SIG)
        )
        f = data[data.F & data.f_at.le(steps)].drop_duplicates(SIG)
        row = dict(
            **tag,
            steps=steps,
            failures=len(f),
            failure_roots=f.root_id.nunique(),
            witnessed=len(q),
            witnessed_roots=q.root_id.nunique(),
        )
        cases = q.to_dict("records")
        for width in [25, 50]:
            graph = offline(cases, width)
            row[f"matches_{width // 25}s"] = len(graph.left)
            row[f"classes_{width // 25}s"] = len(graph.inverse)
        curve.append(row)
    assert (
        counts["failure_distinct"] == row["failures"]
        and counts["witnessed_distinct"] == row["witnessed"]
    )
    result = {
        **tag,
        **counts,
        **{k: v for k, v in row.items() if k.startswith(("matches_", "classes_"))},
        "proposals": len(data),
        "admitted": data.admitted.sum(),
        "executed": data.eligible.sum(),
        "background_invalid": len(
            data[data.eligible & data.world_valid_prefix.eq(False)]
        ),
        "censored": data.reason.eq("budget_censored").sum(),
        "wall_s": data.wall_s.iloc[0],
        "setup_s": data.setup_s.iloc[0],
        **data[["background_steps", "ads_steps", "witness_steps"]].sum().to_dict(),
    }
    return result, curve


def isolation(stage):
    rows = []
    for domain in {study.GROUPS[g][0] for g in study.groups(stage)}:
        reserved = study.exclusions(domain, stage)
        rounds = set()
        for index in range(study.ROUNDS[stage]):
            current = set()
            fresh = {}
            for group in study.groups(stage):
                if study.GROUPS[group][0] != domain:
                    continue
                for arm in study.ARMS[stage]:
                    job = (group, stage, index, arm)
                    _, data = read(job)
                    ids = study.identities(data[data.admitted])
                    rows.append(
                        {
                            "stage": stage,
                            "domain": domain,
                            "group": group,
                            "run": index,
                            "arm": arm,
                            "unique_identities": len(ids),
                            "prior_panel_overlap": len(ids & reserved),
                            "previous_round_overlap": len(ids & rounds),
                        }
                    )
                    assert ids.isdisjoint(reserved) and ids.isdisjoint(rounds)
                    current.update(ids)
                    if arm != "natural_gap":
                        fresh[group, arm] = data.loc[
                            data.parent.isna(), "root_id"
                        ].tolist()
            longest = max(fresh.values(), key=len)
            for key, roots in fresh.items():
                if roots != longest[: len(roots)]:
                    raise ValueError((domain, index, key, "fresh streams differ"))
            rounds.update(current)
    pd.DataFrame(rows).to_csv(TABLES / f"matching_{stage}_isolation.csv", index=False)


def compare(table, stage):
    output = []
    rules = study.trial.rules
    for group, data in table.groupby("group"):
        arms = rules.paired_arms(data, study.ARMS[stage], study.ROUNDS[stage])
        target = arms["constrained"]
        for ref, control in arms.items():
            if ref == "constrained":
                continue
            for metric in METRICS:
                stats = rules.compare_counts(target[metric], control[metric])
                output.append(
                    dict(
                        stage=stage, group=group, reference=ref, metric=metric, **stats
                    )
                )
    comparisons = pd.DataFrame(output)
    comparisons["joint_p"] = comparisons.groupby(
        ["group", "metric"]
    ).p_greater.transform("max")
    comparisons["primary_pass"] = (
        (stage == "formal")
        & comparisons.metric.eq("failure_distinct")
        & (comparisons.joint_p <= rules.ALPHA)
    )
    return comparisons


def main(stage):
    isolation(stage)
    totals = []
    curves = []
    with get_context("fork").Pool(6) as pool:
        for total, curve in pool.imap(summarize, study.jobs(stage)):
            totals.append(total)
            curves.extend(curve)
    data = pd.DataFrame(totals)
    data.to_csv(TABLES / f"matching_{stage}_totals.csv", index=False)
    pd.DataFrame(curves).to_csv(TABLES / f"matching_{stage}_curves.csv", index=False)
    paired = compare(data, stage)
    paired.to_csv(TABLES / f"matching_{stage}_paired.csv", index=False)
    print(paired[paired.metric == "failure_distinct"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=study.STAGES)
    main(parser.parse_args().stage)
