"""保留全部计费，先按原序去重，再限制观测支持范围。"""

import numpy as np
import pandas as pd

from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, save
from ads.comparison.search_diversity import checked
from ads.failure_search.submodular_coverage import RADII, SubmodularCoverage
from ads.failure_search.trajectory_diversity import coverage


def distinct(data):
    return tuple(
        data[data[key]]
        .sort_values([clock, "attempt"])
        .drop_duplicates("outcome_sha256")
        for key, clock in (("F", "f_at"), ("Q", "q_at"))
    )


def measure(f, q, shapes):
    utility = SubmodularCoverage()
    for r in q.itertuples():
        utility.add(r.root_id, (r.risk_band, r.causal_class), shapes[r.attempt])
    radii = coverage(q, shapes)
    out = {
        "F": len(f),
        "Q": len(q),
        "Q_per_F": len(q) / len(f) if len(f) else "undefined",
        "utility_Q": utility.utility(),
    }
    for key, events in (("F", f), ("Q", q)):
        n = events.root_id.value_counts()
        out[key + "_seeds"] = len(n)
        out[key + "_max_share"] = n.max() / len(events) if len(events) else "undefined"
    for radius in RADII:
        out[f"C_{radius:g}m"] = int((radii > radius).sum())
    return out


def audit(group, stage, run, method, design):
    domain, planner = frozen.GROUPS[group]
    path = frozen.ADS / domain / planner / "closed_loop"
    path /= (
        "supply/discovery/0"
        if stage == "supply"
        else f"discovery/{stage}/{run}/{method}"
    )
    signed = frozen._json(path / "receipt.json")
    spec = frozen._json(checked(path, signed, "protocol.json"))
    assert [
        spec[k]
        for k in (
            "master",
            "domain",
            "run",
            "method",
            "world",
            "shield",
            "limit",
            "frequency_hz",
        )
    ] == [frozen.SEED, domain, run, method, "M2-Final", False, 450000, 25]
    data = frozen._read(checked(path, signed, "attempts.csv.gz"), low_memory=False)
    assert data.physical_steps.sum() == 450000 and data.physical_steps.equals(
        data.background_steps + data.ads_steps + data.witness_steps
    )
    f, q = distinct(data)
    assert set(q.attempt) <= set(f.attempt) and f.outcome_sha256.notna().all()
    assert f.world_valid_prefix.all() and set(f.attempt) == set(
        data.loc[data.new_failure, "attempt"]
    )
    limits = frozen._limits(design, domain)
    frozen._check_bands(f, limits)
    shapes = {
        r.attempt: pd.read_pickle(
            checked(path, signed, f"traces/{r.attempt:06}.pkl.gz")
        )["shape"]
        for r in q.itertuples()
    }
    maximum = limits[2]
    for scope, op in [("observed", np.less_equal), ("beyond", np.greater)]:
        metrics = measure(f[op(f.risk, maximum)], q[op(q.risk, maximum)], shapes)
        yield dict(
            group=group,
            stage=stage,
            run=run,
            method=method,
            stream=spec["stream"],
            scope=scope,
            m_obs=maximum,
            physical_steps=data.physical_steps.sum(),
            beyond_steps=data.loc[data.risk > maximum, "physical_steps"].sum(),
            unscored_steps=data.loc[data.risk.isna(), "physical_steps"].sum(),
            **metrics,
        )


def main():
    design = frozen._json(frozen.QUOTA / "quota_design.json")
    first = frozen._read(frozen.OUTPUT / "discovery_alignment_run0_summary.csv")
    repeats = frozen._read(frozen.OUTPUT / "discovery_development_totals.csv")
    repeats = repeats[repeats.method.isin(first.method)]
    summary = frozen._read(frozen.OUTPUT / "discovery_exid_round_3round_summary.csv")
    keys = ["domain", "method"]
    cols = ["failure_distinct", "qualified_distinct", "physical_steps"]
    assert repeats.groupby(keys).run.nunique().eq(3).all()
    pd_ref = summary.set_index(keys, verify_integrity=True).sort_index()
    means = repeats.groupby(keys)[cols].mean()
    assert means.index.equals(pd_ref.index)
    np.testing.assert_allclose(means, pd_ref[cols], atol=1e-9, rtol=0)
    records = {}
    for r in first.itertuples():
        records[r.group, r.source_stage, 0, r.method] = (r.F, r.Q, r.stream)
    for r in repeats.itertuples():
        key = r.domain, r.stage, r.run, r.method
        if key in records:
            assert records[key] == (r.failure_distinct, r.qualified_distinct, r.stream)
        records[key] = (
            r.failure_distinct,
            r.qualified_distinct,
            r.stream,
        )
    assert len(first) == 20 and len(records) == 38
    rows = []
    for key, ref in records.items():
        a, b = audit(*key, design)
        assert (a["F"] + b["F"], a["Q"] + b["Q"], a["stream"]) == ref, key
        rows.extend([a, b])
    frame = pd.DataFrame(rows)
    obs = frame[frame.scope == "observed"].set_index(
        ["group", "stage", "run", "method"]
    )
    checks = {}
    diff = []
    for group, expected in [("exiD", [4, 17, 9]), ("rounD", [17, 52, 25])]:
        for run in range(3):
            a, b = [
                obs.loc[group, "development", run, m]
                for m in ("adaptive_default", "cem")
            ]
            assert a.stream == b.stream
            diff.append(
                dict(
                    group=group,
                    run=run,
                    **{
                        k: a[k] - b[k]
                        for k in (
                            "F",
                            "Q",
                            "utility_Q",
                            "C_0.5m",
                            "C_1m",
                            "C_2m",
                            "C_4m",
                        )
                    },
                )
            )
        checks[group + "_C_1m_delta"] = check(
            [int(r["C_1m"]) for r in diff[-3:]], expected
        )
    checks["positive_scales"] = check(
        sum(int(r[f"C_{s:g}m"] > 0) for r in diff for s in RADII), 24
    )
    for k, expected in [("Q", [242, 221]), ("C_1m", [56, 74])]:
        checks["carl_" + k] = check(
            [
                int(obs.loc[("carl", s, 0, m), k])
                for s, m in (("supply", "adaptive_default"), ("alignment", "cem"))
            ],
            expected,
        )
    save(
        frozen.OUTPUT / "support_restricted_search_audit",
        {"search": frame, "development_delta": diff},
        checks,
        coverage="全局最远优先，instance_id 破平。效用按 q_at、attempt 顺序。两支持分层共用全部预算，不能相加。",
        contrast="adaptive_default - cem",
        sources=[
            "discovery_alignment_run0_summary",
            "discovery_development_totals",
            "discovery_exid_round_3round_summary",
        ],
    )


if __name__ == "__main__":
    main()
