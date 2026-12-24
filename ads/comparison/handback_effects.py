"""Report the full paired denominators and the predeclared independent safety gates."""

import pandas as pd

from ads.comparison import handback_acceptance as study
from ads.comparison.protocol import TABLES, sha256

BASE, KEEP = study.models.CONTROLS
ENDPOINTS = ("violation", "collision", "offroad")


def read(group):
    weights = study.verify(group)["weights"][group]
    domain = study.models.GROUPS[group][0]
    roster = study.roster(domain)
    rows = []
    lock = sha256(study.LOCK)
    for _, arm, weight, _, _, ids, path in study.tasks(group, weights):
        seal, records = pd.read_pickle(path)
        assert seal == lock and sorted(r["instance"] for r in records) == sorted(ids)
        assert all(r["arm"] == arm and r["weight"] == weight for r in records)
        rows.extend(records)
    data = pd.DataFrame(rows).rename(columns={"instance": "instance_id"})
    assert not data.duplicated(["instance_id", "arm"]).any()
    assert len(data) == len(weights) * len(roster)
    assert data.groupby("instance_id").policy_stream.nunique().eq(1).all()
    assert data.policy_stream.nunique() == len(roster)
    assert data.violation.equals(data.collision | data.offroad)
    data = data.merge(roster, on="instance_id", validate="m:1")
    data["usable"] = data.world_valid_prefix & ~data.truncated
    data.to_csv(study.location(group) / "outcomes.csv.gz", index=False)
    return data


def contrasts(names):
    controls = [
        n for n in (BASE, KEEP, study.models.KEEP, study.models.B) if n in names
    ]
    for candidate in sorted(names):
        if candidate == BASE:
            continue
        if candidate in controls:
            yield BASE, candidate
            continue
        for ref in controls:
            yield ref, candidate
        source, arm = candidate.split("_")
        if arm == "minimal":
            for kind in ("full", "single", "fixed"):
                other = source + "_" + kind
                if other in names:
                    yield other, candidate
        if source in ("C", "D"):
            for ref in ("ABC" if source == "D" else "B"):
                other = ref + "_" + arm
                if other in names:
                    yield other, candidate


def paired(group, prior, ref, name, control, candidate):
    valid = control.usable & candidate.usable
    safe = valid & ~control.violation & ~candidate.violation
    progress = candidate.progress_m - control.progress_m
    for key in ENDPOINTS:
        effect = study.acceptance_report.paired(control[key], candidate[key], valid)
        passed = (
            prior == "tail"
            and key == "violation"
            and effect["high99"] < 0
            and effect["worst_high99"] < 0
        )
        yield dict(
            group=group,
            prior=prior,
            control=ref,
            candidate=name,
            endpoint=key,
            **effect,
            net=effect["added"] - effect["eliminated"],
            background_invalid=(
                ~control.world_valid_prefix | ~candidate.world_valid_prefix
            ).sum(),
            truncated=(control.truncated | candidate.truncated).sum(),
            pair_safe=safe.sum(),
            safe_progress_change_m=progress[safe].mean(),
            superior=passed,
        )


def compare(group, data):
    outcomes = []
    effects = []
    for prior, part in data.groupby("prior"):
        arms = {
            a: x.set_index("root_id", verify_integrity=True).sort_index()
            for a, x in part.groupby("arm")
        }
        for arm, x in arms.items():
            assert len(x) == study.N
            outcomes.append(
                dict(
                    group=group,
                    prior=prior,
                    arm=arm,
                    roots=len(x),
                    background_invalid=(~x.world_valid_prefix).sum(),
                    usable=x.usable.sum(),
                    wall_share_s=x.batch_share_s.sum(),
                    progress_m=x.progress_m.mean(),
                    **{
                        k: x[k].sum()
                        for k in (*ENDPOINTS, "steps", "truncated", "stall")
                    },
                )
            )
        for ref, name in contrasts(arms):
            effects.extend(paired(group, prior, ref, name, arms[ref], arms[name]))
    return outcomes, effects


def gates(group, effects, search):
    rows = []
    results = search[(search.group == group) & search.metric.eq("failure_distinct")]
    assert len(results) == 6
    discovery = results.primary_pass.all()
    coverage = search[(search.group == group) & search.reference.eq("full")].set_index(
        "metric"
    )
    cover = (
        coverage.loc[
            ["matches_1s", "matches_2s", "witnessed_cover_1m"], "total_difference"
        ]
        .gt(0)
        .all()
    )
    for candidate, part in effects.query(
        "prior=='tail' and endpoint=='violation'"
    ).groupby("candidate"):
        x = part.set_index("control", verify_integrity=True)

        def passes(name, x=x):
            return name in x.index and x.at[name, "superior"]

        repaired = passes(BASE) and passes(KEEP)
        online = (
            candidate == "D_minimal"
            and repaired
            and passes("B_minimal")
            and passes("C_minimal")
            and discovery
            and cover
        )
        rows.append(
            {
                "group": group,
                "candidate": candidate,
                "base": passes(BASE),
                "keep": passes(KEEP),
                "repair": repaired,
                "above_default": passes("B_minimal"),
                "above_offline": passes("C_minimal"),
                "primary_discovery": discovery,
                "coverage": cover,
                "online": online,
            }
        )
    return rows


def report():
    totals, paired_rows, decisions = [], [], []
    search = pd.read_csv(TABLES / "matching_formal_paired.csv")
    for group in study.ORDER:
        out, eff = compare(group, read(group))
        totals.extend(out)
        paired_rows.extend(eff)
        decisions.extend(gates(group, pd.DataFrame(eff), search))
    for label, rows in (
        ("safety", totals),
        ("pairs", paired_rows),
        ("decisions", decisions),
    ):
        pd.DataFrame(rows).to_csv(TABLES / f"handback_{label}.csv", index=False)
    print(
        pd.DataFrame(decisions).query("candidate=='D_minimal'").to_string(index=False)
    )


if __name__ == "__main__":
    report()
