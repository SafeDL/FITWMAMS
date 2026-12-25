"""复核开发流的物理步、隔离与配对，汇总七种方法的发现和交还指标。"""

import argparse
import json
from collections import Counter, defaultdict
from math import fsum, log1p
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison import closed_loop_discovery as study
from ads.comparison.frozen_tables import report_table
from ads.comparison.protocol import ADS, SEED, seed, sha256
from ads.failure_search import trajectory_diversity as discovery_tables
from ads.failure_search.matching import offline
from ads.failure_search.submodular_coverage import (
    RADII,
    SubmodularCoverage,
    offline_submodular_select,
)

SIGNATURE = "outcome_sha256"
REFERENCE = "adaptive_default"
TARGET = "submodular_handback"
SAME_GATE = "adaptive_handback"
PHASES = ("background", "ads", "witness")
COSTS = [phase + "_steps" for phase in PHASES]
TAGS = ("domain", "planner", "stage", "run", "method", "stream")


def _ledger(data, events, spec):
    assert np.array_equal(data.attempt, np.arange(len(data)))
    assert events.attempt.isin(data.attempt).all() and events.phase.isin(PHASES).all()
    assert events.start.eq(events.end.shift(fill_value=0)).all()
    assert events.paid.gt(0).all() and events.paid.eq(events.end - events.start).all()
    billed = events.groupby(["attempt", "phase"]).paid.sum().unstack(fill_value=0)
    billed = billed.reindex(index=data.attempt, columns=PHASES, fill_value=0)
    assert np.array_equal(data[COSTS], billed)
    assert data[COSTS].sum(axis=1).eq(data.physical_steps).all()
    assert data.physical_steps.sum() == events.paid.sum() == spec["limit"]
    assert data.loc[data.admitted, "instance_id"].is_unique
    assert data.f_at.notna().equals(data.F) and data.q_at.notna().equals(data.Q)
    assert not (data.Q & ~data.F).any()
    eligible = data[data.eligible]
    if len(eligible):
        assert eligible.violation.eq(eligible.collision | eligible.offroad).all()
        assert eligible.F.eq(eligible.violation & eligible.world_valid_prefix).all()
        assert eligible.background_invalid.eq(
            eligible.world_valid_prefix.eq(False)
        ).all()
    failed = data[data.F].sort_values("f_at")
    if len(failed):
        fields = [
            SIGNATURE,
            "root_id",
            "t_breach",
            "first_handover_frame",
            "breach_source",
            "max_hop",
            "has_cascade",
            "max_e_soc",
            "has_social_evidence",
            "causal_class",
            "risk_band_raw",
            "risk_band",
            "Q_hb",
            "npc_npc_collision",
            "background_invalid",
        ]
        assert failed[fields].notna().all().all()
        cells = set(zip(failed.risk_band, failed.causal_class, strict=True))
        assert cells.issubset(study.counterfactual_world.CELLS)
        assert failed.f_at.eq(failed.before + failed.ads_steps).all()
        assert data.loc[data.Q, "q_at"].eq(data.loc[data.Q, "after"]).all()
    for flag, phase, at in (("F", "ads", "f_at"), ("Q", "witness", "q_at")):
        ends = (
            events[events.phase == phase]
            .set_index("attempt", verify_integrity=True)
            .end
        )
        selected = data[data[flag]]
        assert np.array_equal(selected[at], ends.loc[selected.attempt])
    # 常规先验按净距排序后才调用策略，按实际执行时刻去重。
    assert failed.new_failure.equals(~failed[SIGNATURE].duplicated())
    assert not (data.new_failure & ~data.F).any()
    if spec["method"] in study.FAST:
        assert data.Q.equals(data.Q_hb) and not (data.Q_hb & ~data.new_failure).any()
        assert data.loc[~data.new_failure, "witness_steps"].eq(0).all()
        assert data.witness_steps.le(spec["handback_cap"]).all()
    else:
        assert not data.Q_hb.any()


def _read_run(path):
    """核对单场封存清单，返回协议、逐尝试账本和隔离回执。"""
    path = Path(path)
    receipt = json.loads((path / "receipt.json").read_text())
    spec = json.loads((path / "protocol.json").read_text())
    data = pd.read_csv(
        path / "attempts.csv.gz",
        low_memory=False,
        dtype=study.matching_search.IDENTITY_TYPES,
    )
    files = {
        "protocol.json",
        "progress.pkl",
        "attempts.csv.gz",
        "events.csv.gz",
        study.AUDIT,
        *(f"traces/{i:06}.pkl.gz" for i in data.loc[data.F, "attempt"]),
    }
    if files != set(receipt) or any(sha256(path / f) != receipt[f] for f in files):
        raise ValueError(f"单场证据与封存清单不一致 {path}")
    assert spec["master"] == SEED and spec["shield"] is False
    assert spec["frequency_hz"] == 25 and spec["world"] == "M2-Final"
    assert spec["handback_cap"] == study.anchored_handback.ONLINE_HANDBACK_CAP
    assert spec["stage"] in ("development", "smoke")
    if spec["stage"] == "development":
        assert spec["limit"] == study.trial.LIMIT
    assert spec["domain"] in study.DOMAINS and spec["method"] in study.METHODS
    assert spec["planner"] == study.trial.run.GROUPS[spec["domain"]][1]
    assert spec["prior"] == (
        "natural" if spec["method"] == "natural_clearance" else "tail"
    )
    assert spec["stream"] == seed(
        "physical", spec["domain"], "closed_loop/discovery", spec["stage"], spec["run"]
    )
    assert spec["prior_stream"] == seed(spec["stream"], spec["prior"])
    audit = pd.read_csv(path / study.AUDIT)
    assert len(audit) and audit.overlap.eq(0).all() and audit.source.is_unique
    for key in ("domain", "run", "method"):
        assert audit[key].eq(spec[key]).all()
    _ledger(data, pd.read_csv(path / "events.csv.gz"), spec)
    return spec, data, audit


def _candidates(path, data, fast):
    shapes = {}
    for row in data[data.F].itertuples():
        trace = pd.read_pickle(path / "traces" / f"{row.attempt:06}.pkl.gz")
        for phase in ("ads", "witness"):
            steps = sum(r["steps"] for r in trace["runs"] if r["stage"] == phase)
            assert steps == getattr(row, phase + "_steps")
        assert len(trace["events"]) == row.handover_count
        assert row.t_breach == min(
            (e["frame"] for e in trace["events"] if e["hop"] == 1 and e["paired"]),
            default=-1,
        )
        if row.Q:
            assert "original" in trace
        if fast and row.new_failure:
            trials = trace["trials"]
            assert (
                sum(t["steps"] + t["replay_steps"] for t in trials) == row.witness_steps
            )
            assert sum(t["qualified"] for t in trials) == int(row.Q_hb)
            if row.Q_hb:
                assert trials[-1]["qualified"] and trace["winner_spec"] is not None
        shapes[row.attempt] = trace["shape"]
    accepted = data[data.Q].sort_values(["q_at", "attempt"]).drop_duplicates(SIGNATURE)
    candidates = [
        {
            "id": row.attempt,
            "root_id": row.root_id,
            "cell_g": (row.risk_band, row.causal_class),
            "shape": shapes[row.attempt],
            "outcome_sha256": row.outcome_sha256,
        }
        for row in accepted.itertuples()
    ]
    return shapes, accepted, candidates


def _totals(path, spec, data, audit):
    fast = spec["method"] in study.FAST
    shapes, accepted, candidates = _candidates(path, data, fast)
    coverage = SubmodularCoverage()
    for case in candidates:
        coverage.add(case["root_id"], case["cell_g"], case["shape"])
    info = coverage.summary()
    if spec["method"] == TARGET:
        assert np.isclose(data.marginal_gain.sum(), info["utility"])
    metrics = discovery_tables.counts(
        data.sort_values("f_at"), SIGNATURE, shapes, spec["limit"]
    )
    breaches = data.loc[data.t_breach.ge(0), "t_breach"]
    result = {
        **{key: spec[key] for key in TAGS},
        "method_name": study.METHODS[spec["method"]],
        "qualification": "快速交还双次闭环复验" if fast else "原生可避免失效复验",
        **{k.replace("witnessed_", "qualified_"): v for k, v in metrics.items()},
        "Q_hb": int(data.Q_hb.sum()),
        "handback_roots": accepted.root_id.nunique() if fast else np.nan,
        "failure_cells": len(
            data[data.new_failure].drop_duplicates(["risk_band", "causal_class"])
        ),
        "covered_cells": info["covered_cells"],
        "utility": info["utility"],
        **{
            f"matches_{w // 25}s": len(offline(accepted.to_dict("records"), w).left)
            for w in (25, 50)
        },
        "handovers": int(data.handover_count.sum()),
        "t_breach": int(breaches.min()) if len(breaches) else -1,
        "breached_cases": len(breaches),
        "breached_failures": int((data.new_failure & data.t_breach.ge(0)).sum()),
        "breached_handback": int(accepted.t_breach.ge(0).sum()) if fast else np.nan,
        "fallback_handback": int(accepted.t_breach.lt(0).sum()) if fast else np.nan,
        "proposals": len(data),
        "admitted": int(data.admitted.sum()),
        "executed": int(data.eligible.sum()),
        "background_invalid": int(data.background_invalid.sum()),
        "npc_npc_collision": int(data.npc_npc_collision.eq(True).sum())
        if data.eligible.any()
        else 0,
        "censored": int(data.reason.eq("budget_censored").sum()),
        "overlap": int(audit.overlap.sum()),
        "physical_steps": int(data.physical_steps.sum()),
        **data[COSTS].sum().to_dict(),
        "wall_s": float(data.wall_s.iloc[0]),
        "setup_s": float(data.setup_s.iloc[0]),
        "steps_per_second": spec["limit"] / float(data.wall_s.iloc[0]),
    }
    return result, candidates


def summarize(path):
    """单场冒烟或开发核验，不写入汇总目录。"""
    return _totals(Path(path), *_read_run(path))[0]


def _preview(domain, run, candidates):
    ordered = offline_submodular_select(candidates)
    utility = fsum(row["marginal_gain"] for row in ordered)
    # 一般距离下近邻关系不传递。假设全部案例在每个尺度均分离，给出与顺序无关的上界。
    counts = defaultdict(Counter)
    for row in candidates:
        counts[row["cell_g"]][row["root_id"]] += 1
    bound = len(RADII) * fsum(
        log1p(fsum(log1p(n) for n in roots.values())) for roots in counts.values()
    )
    return {
        "domain": domain,
        "run": run,
        "method": REFERENCE,
        "pool_size": len(candidates),
        "utility": utility,
        "all_separated_upper_bound": bound,
        "full_pool_ratio_lower_bound": min(1.0, utility / bound) if bound else None,
        "ranking": [
            {"attempt": row["id"], "marginal_gain": row["marginal_gain"]}
            for row in ordered
        ],
    }


def paired_summary(totals):
    rows = []
    # 只有实际执行快速门控的方法有可交还读数，其他方法的计数零值不构成对照。
    totals = totals.assign(Q_hb=totals.Q_hb.where(totals.method.isin(study.FAST)))
    numeric = totals.select_dtypes(include="number").columns.difference(
        ["run", "stream"]
    )
    for domain, group in totals.groupby("domain"):
        controls = group[group.method == REFERENCE].set_index("run").sort_index()
        if (
            list(controls.index) != list(range(study.ROUNDS))
            or not controls.stream.is_unique
        ):
            raise ValueError(f"{domain} 基准方法轮次不完整或随机流重复")
        for method, name in study.METHODS.items():
            data = group[group.method == method].set_index("run").sort_index()
            if not data.stream.equals(controls.stream):
                raise ValueError(f"{domain} {method} 配对随机流不一致")
            delta = (data[numeric] - controls[numeric]).drop(
                columns=[
                    "Q_hb",
                    "handback_roots",
                    "breached_handback",
                    "fallback_handback",
                ],
                errors="ignore",
            )
            rows.append(
                {
                    "domain": domain,
                    "method": method,
                    "method_name": name,
                    "qualification": data.qualification.iloc[0],
                    "rounds": len(data),
                    **data[numeric].mean(skipna=False).to_dict(),
                    **delta.mean(skipna=False).add_prefix("paired_delta_").to_dict(),
                }
            )
    return pd.DataFrame(rows)


def gate(summary, previews):
    domains = {}
    comparison = {}
    for domain in study.DOMAINS:
        data = summary[summary.domain == domain].set_index("method")
        candidate, base, same = (data.loc[k] for k in (TARGET, REFERENCE, SAME_GATE))
        # 将三轮均值还原成整数总数，避免恰好 95% 时浮点舍入改变判定。
        original = round(base.failure_distinct * base.rounds)
        proposed = round(candidate.failure_distinct * candidate.rounds)
        domains[domain] = {
            "retains_95pct_effective_failures": original > 0
            and 100 * proposed >= 95 * original,
            "lower_max_single_seed_share": bool(
                candidate.failure_max_share < base.failure_max_share
            ),
            "more_handback_roots": bool(candidate.handback_roots > same.handback_roots),
            "wider_1m_4m_coverage": all(
                candidate[key] > base[key]
                for key in ("failure_cover_1m", "failure_cover_4m")
            ),
        }
        comparison[domain] = {
            "submodular_handback_roots": float(candidate.handback_roots),
            "adaptive_handback_roots": float(same.handback_roots),
            "difference_vs_adaptive_handback_roots": float(
                candidate.handback_roots - same.handback_roots
            ),
            "adaptive_default_qualified_roots": float(base.qualified_roots),
            "difference_vs_default_qualified_roots": float(
                candidate.handback_roots - base.qualified_roots
            ),
        }
    checks = {
        key: all(d[key] for d in domains.values()) for key in domains[study.DOMAINS[0]]
    }
    return {
        "target": TARGET,
        "reference": REFERENCE,
        "handback_reference": SAME_GATE,
        "criteria": "两域各取三轮配对均值，全部行为去重有效失效按 1 米和 4 米分别比较轨迹覆盖数。",
        "qualification": "效用与匹配使用各方法原生复验合格池。未运行快速交还门控的方法不参与可交还种子比较。",
        "domains": domains,
        **checks,
        "passed": all(checks.values()),
        "root_comparison": comparison,
        "offline_bound": "按每轮原生复验合格全池，假设每个尺度全部轨迹分离，给出贪心顺序相对最优顺序的保守比值下界。空池不计算比值。",
        "offline_submodular_select": previews,
    }


def report(out_root=ADS, *, verify=False):
    """复算封存统计时只核对隔离回执。签发报告仍须重做完整隔离检查。"""
    output = Path(out_root) / "dataset_comparison/closed_loop"
    rows, audits, previews = [], [], []
    for domain in study.DOMAINS:
        sources = None if verify else study.reservations(domain)
        previous = set()
        protocols = []
        for run in range(study.ROUNDS):
            current, fresh = set(), {}
            for method in study.METHODS:
                path = study.folder(out_root, domain, "development", run, method)
                spec, data, recorded = _read_run(path)
                tag = {"domain": domain, "run": run, "method": method}
                assert spec["stage"] == "development" and tag.items() <= spec.items()
                protocols.append(
                    {key: spec[key] for key in ("source", "weight", "isolation")}
                )
                assert protocols[-1] == protocols[0]
                used = study.identities(data[data.admitted])
                if verify:
                    required = {"history", "native_history", "held_out_tail", "held_out_natural", "quota"}
                    if domain == "exiD":
                        required.update({"development_448", "pilot_failures"})
                    if (
                        set(recorded.source) != required
                        or not recorded.identities.eq(len(used)).all()
                    ):
                        raise ValueError(f"发现记录与隔离回执不符 {path}")
                else:
                    assert set(recorded.source) == set(sources) | {"native_history"}
                    expected = study.audit(data, sources, **tag)
                    pd.testing.assert_frame_equal(
                        recorded[recorded.source.isin(sources)].reset_index(drop=True),
                        expected,
                    )
                audits.extend(
                    [recorded, study.audit(data, {"previous_rounds": previous}, **tag)]
                )
                current.update(used)
                if spec["prior"] == "tail":
                    fresh[method] = data.loc[data.parent.isna(), "root_id"].tolist()
                row, candidates = _totals(path, spec, data, recorded)
                rows.append(row)
                if method == REFERENCE:
                    previews.append(_preview(domain, run, candidates))
            longest = max(fresh.values(), key=len)
            if any(ids != longest[: len(ids)] for ids in fresh.values()):
                raise ValueError(f"{domain} 第 {run} 轮独立先验采样序列不配对")
            previous.update(current)
    totals = pd.DataFrame(rows)
    summary = paired_summary(totals)
    audit = pd.concat(audits, ignore_index=True)
    if not audit.overlap.eq(0).all():
        raise ValueError("开发发现的隔离检查存在重叠")
    decision = gate(summary, previews)
    tables = {
        study.AUDIT: audit,
        "discovery_development_totals.csv": totals,
        "discovery_development_summary.csv": summary,
    }
    gate_path = output / "discovery_development_gate.json"
    for name, table in tables.items():
        report_table(output / name, table, verify=verify)
    if verify:
        if decision != json.loads(gate_path.read_text()):
            raise ValueError(f"开发门控复算不一致 {gate_path}")
        print("已核对开发发现统计、门控和隔离回执，未重建历史预留身份清单。")
    else:
        gate_path.write_text(
            json.dumps(decision, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=ADS)
    parser.add_argument("--verify", action="store_true", help="只读复算统计并核对已封存的隔离回执")
    print("开发候选门控通过", report(**vars(parser.parse_args()))["passed"])
