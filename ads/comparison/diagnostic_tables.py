"""Independent accounting from paid advances and repeated candidate executions."""

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from ads.comparison.joint_tables import audit
from ads.comparison.protocol import TABLES
from ads.comparison.search_support import ROOTS
from ads.failure_search.trajectory_diversity import cover_order, distance

LEVELS = ("F", "Q", "D")
STAGES = ("background", "ads", "witness", "replay", "det", "joint")


def validate(t, limit):
    assert t.attempt.tolist() == list(range(len(t)))
    assert t.physical_steps.ge(0).all()
    assert (t[[s + "_steps" for s in STAGES]].sum(axis=1) == t.physical_steps).all()
    assert (t.physical_steps.cumsum() == t.after).all() and t.after.iloc[-1] == limit
    assert (t.before + t.physical_steps == t.after).all()
    assert (t.F <= t.eligible).all() and (t.Q <= t.F).all() and (t.D <= t.both).all()
    assert not t[t.F].empty
    assert (t.loc[t.F, "violation"] & t.loc[t.F, "world_valid_prefix"]).all()
    first = t[t.F].drop_duplicates("root_id")
    assert (t.both <= t.first_failure).all()
    # The final witness may be cut off before the replay stage starts.
    assert set(first.index) - set(t[t.first_failure].index) <= set(
        t[t.reason == "budget_censored"].index
    )
    assert set(t[t.first_failure].index) <= set(first.index)
    assert not t[t.D].root_id.duplicated().any()
    for metric, paid in zip(LEVELS, (2, 3, 6), strict=True):
        key = metric.lower() + "_at"
        if key not in t:
            assert not t[metric].any()
            t[key] = np.nan
        assert t[metric].equals(t[key].notna())
        z = t[t[metric]]
        assert (
            z[key] == z.before + z[[s + "_steps" for s in STAGES[:paid]]].sum(axis=1)
        ).all()
    assert t[t.reason == "budget_censored"].index.difference([len(t) - 1]).empty


def evidence(domain, dest, r):
    file = dest / "traces" / f"{r['attempt']:06}.pkl.gz"
    if not file.exists():
        assert not r["physical_steps"] and not r["eligible"]
        return {}, []
    trace = pd.read_pickle(file)
    counts = Counter()
    for item in trace["runs"]:
        counts[item["stage"]] += item["steps"]
    assert all(counts[s] == r[s + "_steps"] for s in STAGES)
    if r["eligible"]:
        assert len(trace["Emp"]["commands"]) == r["ads_steps"]
    if r.get("replayed"):
        assert r["ads_steps"] == r["replay_steps"]
    if r["Q"]:
        if domain == "rounD":
            assert hashlib.sha256(trace["original"]).hexdigest() == r["witness_sha256"]
        else:
            assert trace["original"] and r["reproduced"]
    if "joint" not in trace:
        assert not r["D"] and (not r["both"] or r["reason"] == "budget_censored")
        return trace, []
    rows = trace["joint"]
    assert r["both"] and r["replayed"] and r["det_violation"] and r["det_valid"]
    assert r["D"] == (r["common"] >= 0)
    result = {
        "emp": r["emp_rule"],
        "det": r["det_rule"],
        "common": r["common"],
        "attempts": len(rows),
        "steps": r["joint_steps"],
        "censored": False,
        "exhausted": rows[-1]["candidate"] == ({"rounD": 11, "exiD": 9}[domain]),
    }
    audit(
        domain,
        {"Emp": r["collision"], "Det": r["det_collision"]},
        result,
        rows,
        trace["candidates"],
    )
    return trace, rows


def replay_table(domain, dest, rows):
    ledger = []
    shapes = {}
    for r in rows:
        trace, executions = evidence(domain, dest, r)
        r["direction_missing"] = (
            any(item["safe"] for item in trace.get("original_trials", []))
            and not r["Q"]
        )
        if r["F"]:
            shapes[r["attempt"]] = trace["shape"]
        for trial in executions:
            ledger.append(
                dict(
                    root=r["root_id"],
                    instance=r["instance_id"],
                    attempt=r["attempt"],
                    completed_at=r["after"] - r["joint_steps"] + trial["cumulative"],
                    **trial,
                )
            )
    table = pd.DataFrame(ledger)
    return table, shapes


def extra_cost(dest, t, unfinished):
    partial = dest / "partial_joint_audit.csv"
    restart = dest / "restart_cost.csv"
    extra = 0
    if unfinished:
        p = pd.read_csv(partial)
        last = t.iloc[-1]
        assert last.censored_stage == "joint" and p.truncated.iloc[-1]
        assert p.instance.eq(last.instance_id).all() and p.root.eq(last.root_id).all()
        assert p.steps.sum() == unfinished == last.joint_steps
        assert (p.completed_at == last.after - unfinished + p.steps.cumsum()).all()
    else:
        assert not partial.exists()
    if restart.exists():
        r = pd.read_csv(restart).set_index("attempt", verify_integrity=True)
        assert r.equal.all() and r.repetitions.gt(0).all()
        assert r.extra_steps.eq(t.loc[r.index, "physical_steps"] * r.repetitions).all()
        extra = r.extra_steps.sum()
    return {"restart_steps": extra, "offline_audit_steps": unfinished}


def coverage(shapes, sub):
    keys = sub.attempt.to_list()
    distances = np.zeros((len(keys), len(keys)))
    for i, k in enumerate(keys):
        for j in range(i):
            distances[i, j] = distances[j, i] = distance(shapes[k], shapes[keys[j]])
    _, radii = cover_order(distances, sub.instance_id.tolist())
    return sum(v > 1 for v in radii)


def increment(t):
    for key in LEVELS:
        t["new_" + key] = False
        idx = t[t[key]].drop_duplicates("root_id").index
        t.loc[idx, "new_" + key] = True
    t["source_type"] = np.select(
        [t.operator == "shared", t.parent.isna()],
        ["initial", "fresh"],
        default="mutation",
    )
    t["repeated"] = t.F & ~t.new_F
    t["truncated"] = t.reason.eq("budget_censored") | t.get(
        "witness_limited", pd.Series(False, index=t.index)
    ).eq(True)


def outcomes(t):
    records = []
    for root, block in t[t.F].groupby("root_id", sort=False):
        first = block.iloc[0]
        qualified = block.Q.any()
        censored = block.truncated.any()
        reason = (
            "qualified"
            if qualified
            else "censored"
            if censored
            else "direction"
            if block.direction_missing.any()
            else "not_found"
        )
        if pd.isna(first.get("det_valid")):
            result = "truncated"
        elif not first.det_valid:
            result = "invalid_det"
        elif not first.both:
            result = "emp_only"
        elif pd.isna(first.get("common")):
            result = "truncated"
        elif first.D:
            result = "common"
        elif min(first.emp_rule, first.det_rule) >= 0:
            result = "separate"
        elif first.emp_rule >= 0:
            result = "only_emp_rule"
        elif first.det_rule >= 0:
            result = "only_det_rule"
        else:
            result = "neither"
        records.append(
            dict(
                root=root,
                instance=first.instance_id,
                attempt=first.attempt,
                source=first.source_type,
                operator=first.operator,
                hits=len(block),
                Q=qualified,
                Q_cases=block.Q.sum(),
                Q_status=reason,
                both=first.both,
                D=first.D,
                D_status=result,
                type_changed=first.both
                and (
                    first.collision != first.det_collision
                    or first.offroad != first.det_offroad
                ),
                **{k: block[k].min() for k in ("f_at", "q_at", "d_at")},
            )
        )
    return pd.DataFrame(records)


def summary(t, shapes, setup):
    roots = outcomes(t)
    failures = t[t.F]
    context = failures[["maneuver", "role", "collision", "offroad"]].copy()
    context["contact"] = failures[
        "collision_sector" if "collision_sector" in failures else "collision_family"
    ].fillna("unspecified")
    groups = context.value_counts(dropna=False)
    assert groups.sum() == len(failures)
    total = t.physical_steps.sum()
    duration = setup + t.wall_seconds.sum()
    valid = t.eligible & t.world_valid_prefix.eq(True)
    result = dict(
        attempts=len(t),
        zero_steps=(t.physical_steps == 0).sum(),
        admitted=t.eligible.sum(),
        valid=valid.sum(),
        exposed=t.loc[valid, "ads_steps"].sum(),
        paid=total,
        wall_s=duration,
        setup_s=setup,
        s_per_10k=duration * 10000 / total,
        calls=t[[k for k in ("ads_calls", "replay_calls", "det_calls") if k in t]]
        .sum()
        .sum(),
        predictions=t.prediction_calls.sum(),
        invalid=(t.eligible & ~valid).sum(),
        truncated=t.reason.eq("budget_censored").sum(),
        repeated=t.repeated.sum(),
        F=len(roots),
        Q=roots.Q.sum(),
        D=roots.D.sum(),
        both=roots.both.sum(),
        hits=t.F.sum(),
        qualified_cases=t.Q.sum(),
        collisions=failures.collision.sum(),
        offroad=failures.offroad.sum(),
        max_share=roots.hits.max() / len(failures),
        contexts=len(groups),
        max_context_share=groups.max() / len(failures),
        cover1m=coverage(shapes, failures),
        q_cover1m=coverage(shapes, t[t.Q]),
        d_cover1m=coverage(shapes, t[t.D]),
        **{key + "_steps": t[key + "_steps"].sum() for key in STAGES},
    )
    return result, roots, groups.rename("hits").reset_index()


def checkpoints(t):
    rows = []
    for pct in (25, 50, 75, 100):
        limit = int(t.after.iloc[-1]) * pct // 100
        row = {"percent": pct, "steps": limit}
        for key in LEVELS:
            paid = t[key.lower() + "_at"].le(limit)
            row[key] = t.loc[paid, "root_id"].nunique()
        assert row["D"] <= row["F"] and row["Q"] <= row["F"]
        rows.append(row)
    return pd.DataFrame(rows)


def support_table(t):
    result = []
    for name, x in (
        ("attempt", t),
        ("admitted", t[t.eligible]),
        ("failure", t[t.F]),
        ("first_failure", t[t.new_F]),
        ("common", t[t.D]),
    ):
        for (kind, status), part in x.groupby(
            ["planned_maneuver", "status"], dropna=False
        ):
            row = {
                "group": name,
                "denominator": len(x),
                "maneuver": kind,
                "status": status,
                "count": len(part),
                "fraction": len(part) / len(x),
                "rejected": (~part.eligible).sum(),
                "invalid": (part.eligible & part.world_valid_prefix.eq(False)).sum(),
                "infinite_ttc": np.isinf(part.time_to_contact).sum(),
            }
            for metric in (
                "speed",
                "acceleration",
                "gap",
                "time_to_contact",
                "tail_distance",
            ):
                finite = part.loc[np.isfinite(part[metric]), metric]
                for p in (5, 50, 95):
                    row[f"{metric}_p{p}"] = finite.quantile(p / 100)
            result.append(row)
    return pd.DataFrame(result)


def contribution(t):
    result = []
    for (source, op), part in t.groupby(["source_type", "operator"]):
        result.append(
            dict(
                source=source,
                operator=op,
                n=len(part),
                eligible=part.eligible.sum(),
                zero=(part.physical_steps == 0).sum(),
                steps=part.physical_steps.sum(),
                wall_s=part.wall_seconds.sum(),
                hits=part.F.sum(),
                repeat_hits=part.repeated.sum(),
                qualified_cases=part.Q.sum(),
                **{k: part["new_" + k].sum() for k in LEVELS},
            )
        )
    return pd.DataFrame(result)


def compare_diagnoses(t, ledger, executed):
    """Retain a paired audit of each new D, including missing support."""
    assert t.attempt.equals(executed.attempt)
    columns = [
        "root_id",
        "instance_id",
        "attempt",
        "source_type",
        "operator",
        "maneuver",
        "collision",
        "offroad",
        "det_collision",
        "det_offroad",
        "progress_m",
        "emp_rule",
        "det_rule",
        "common",
        "d_at",
        "physical_steps",
        "status",
    ]
    cases = t.loc[t.D, columns].rename(columns={"status": "reference_status"})
    info = executed[["attempt", "role", "status", "tail_distance", "speed", "gap"]]
    cases = cases.merge(info, on="attempt", validate="1:1")
    audit_rows = ledger.merge(
        cases[["attempt", "common"]], on="attempt", validate="m:1"
    )
    selected = audit_rows[audit_rows.candidate == audit_rows.common]
    assert len(selected) == 4 * len(cases) and selected.usable.all()
    for mode in ("Emp", "Det"):
        chosen = selected[(selected["mode"] == mode) & (selected.repeat == 2)]
        assert set(chosen.root) == set(cases.root_id)
        cases[mode + "_progress_m"] = cases.attempt.map(
            chosen.set_index("attempt", verify_integrity=True).progress_m
        )
    return cases


def report(domain, dest):
    spec, values = pd.read_pickle(dest / "progress.pkl")
    assert spec == json.loads((dest.parent / "protocol.json").read_text())
    raw = values["state"].rows if domain == "exiD" else values["rows"]
    table, shapes = replay_table(domain, dest, raw)
    t = pd.DataFrame(raw)
    if domain == "rounD":
        from ads.flow_planner.rounD.budgeted_search import WITNESS_CAP

        t["witness_limited"] = t.F & ~t.Q & (WITNESS_CAP - t.witness_steps < 298)
    limit = spec["budget"]
    validate(t, limit)
    disk = pd.read_csv(dest / "attempts.csv.gz", low_memory=False)
    for key in (
        "after",
        "physical_steps",
        "instance_id",
        "root_id",
        "operator",
        "F",
        "Q",
        "D",
    ):
        assert t[key].equals(disk[key]), key
    ref = pd.read_csv(dest / "support.csv.gz").rename(
        columns={"maneuver": "planned_maneuver"}
    )
    assert t.attempt.equals(ref.attempt)
    t = t.join(ref.drop(columns=["reference_sha256", "attempt"]))
    increment(t)
    total, roots, contexts = summary(t, shapes, values["setup"])
    for k in LEVELS:
        assert total[k] == t["new_" + k].sum()
    assert len(roots) == total["F"] and total["D"] <= total["both"]
    assert table.steps.sum() <= total["joint_steps"]
    if not total["truncated"]:
        assert table.steps.sum() == total["joint_steps"]
    total["partial_joint_steps"] = total["joint_steps"] - table.steps.sum()
    total.update(extra_cost(dest, t, total["partial_joint_steps"]))
    executed = pd.read_csv(dest / "executed_support.csv.gz")
    cases = compare_diagnoses(t, table, executed)
    total.update(
        {
            "D_inside": cases.status.eq("inside").sum(),
            "D_outside": cases.status.eq("outside").sum(),
            "D_unknown": (~cases.status.isin(["inside", "outside"])).sum(),
            "D_collisions": cases.collision.sum(),
            "D_offroad": cases.offroad.sum(),
            "D_progress_median": cases[["Emp_progress_m", "Det_progress_m"]]
            .min(axis=1)
            .median(),
            "separate": roots.D_status.isin(["separate", "common"]).sum(),
            "emp_only": roots.D_status.eq("emp_only").sum(),
            "changed_type": roots.type_changed.sum(),
            "incomplete": roots.D_status.eq("truncated").sum(),
        }
    )
    total["calls_partial"] = sum(
        (t.loc[t[key + "_calls"].isna(), key + "_steps"] + 4).floordiv(5).sum()
        for key in ("ads", "replay", "det")
    )
    table.to_csv(dest / "joint.csv.gz", index=False)
    roots.to_csv(dest / "failures.csv", index=False)
    contexts.to_csv(dest / "contexts.csv", index=False)
    support_table(t).to_csv(dest / "natural_support.csv", index=False)
    t.groupby(["operator", "reason"]).physical_steps.agg(["size", "sum"]).to_csv(
        dest / "reasons.csv"
    )
    roots.groupby(["Q_status", "D_status", "type_changed"]).size().rename(
        "roots"
    ).to_csv(dest / "cross.csv")
    print(domain, dest, total, flush=True)
    return t, total, checkpoints(t), contribution(t), cases


def overlap(domain, pair):
    shared = [t[t.operator == "shared"] for t in pair.values()]
    for frame in shared[1:]:
        keys = [
            "root_id",
            "physical_steps",
            "instance_id",
            "reference_sha256",
            "F",
            "Q",
            "D",
            "eligible",
            "reason",
        ]
        pd.testing.assert_frame_equal(shared[0][keys], frame[keys])
    baseline = pair["fresh"]
    assert not baseline.parent.notna().any()
    compared = []
    for arm, t in pair.items():
        if arm == "fresh":
            continue
        a = baseline[baseline.parent.isna()]
        b = t[t.parent.isna()]
        n = min(len(a), len(b))
        assert a.root_id.to_list()[:n] == b.root_id.to_list()[:n]
        for key in (
            "root_id",
            "reference_sha256",
            "instance_id",
            "physical_key" if domain == "rounD" else "root_sha256",
            "reference_identity" if domain == "rounD" else "exogenous_sha256",
        ):
            left, right = set(baseline[key].dropna()), set(t[key].dropna())
            compared.append(
                {
                    "arm": arm,
                    "key": key,
                    "both": len(left & right),
                    "only_fresh": len(left - right),
                    "only_arm": len(right - left),
                    "shared_attempts": len(shared[0]),
                    "common_draws": n,
                }
            )
    return pd.DataFrame(compared)


def main():
    tables = {k: [] for k in ("cost", "checkpoints", "allocation", "overlap", "cases")}
    for domain, root in ROOTS.items():
        seen = set()
        for path in sorted(root.glob("*/*/protocol.json")):
            if "preflight" in path.parts:
                continue
            expected = {"fresh", "adaptive"}
            if path.parent.parent.name == "allocation":
                expected.add("reallocated")
            if any(
                not (path.parent / arm / "executed_natural_support.csv").exists()
                for arm in expected
            ):
                print("Incomplete paired run", path.parent)
                continue
            pair = {}
            for file in sorted(path.parent.glob("*/attempts.csv.gz")):
                dest = file.parent
                t, cost, check, allocation, cases = report(domain, dest)
                labels = {
                    "domain": domain,
                    "phase": path.parent.parent.name,
                    "run": int(path.parent.name),
                    "arm": dest.name,
                }
                for key, part in (
                    ("cost", pd.DataFrame([cost])),
                    ("checkpoints", check),
                    ("allocation", allocation),
                    ("cases", cases),
                ):
                    tables[key].append(part.assign(**labels))
                pair[dest.name] = t
            if pair:
                keys = set()
                for t in pair.values():
                    for key in (
                        "root_id",
                        "instance_id",
                        "physical_key" if domain == "rounD" else "root_sha256",
                        "reference_identity"
                        if domain == "rounD"
                        else "exogenous_sha256",
                    ):
                        keys.update(t.loc[t.reason != "identity_overlap", key].dropna())
                assert not seen.intersection(keys)
                seen.update(keys)
                tables["overlap"].append(
                    overlap(domain, pair).assign(
                        domain=domain,
                        phase=path.parent.parent.name,
                        run=int(path.parent.name),
                    )
                )
    for key, parts in tables.items():
        if parts:
            result = pd.concat(parts, ignore_index=True)
            if key == "cases":
                group = ["domain", "phase", "run", "root_id"]
                assert not result.duplicated(group + ["arm"]).any()
                result["sources"] = result.groupby(group).arm.transform(
                    lambda s: " ".join(sorted(s))
                )
            result.to_csv(TABLES / f"diagnostic_{key}.csv", index=False)


if __name__ == "__main__":
    main()
