"""Consolidate fixed M2 panels and apply the preregistered fallback."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr

from ads.comparison.intervals import Clusters, interval
from ads.comparison.protocol import DOMAINS, sha256
from hierarchical_world_model.comparison import compliant_validation as val
from hierarchical_world_model.comparison.compliant_validation import (
    ARMS,
    ROOT,
    TABLES,
    folder,
)

ADS = Path("results/ads")
GROUPS = [
    ("highD", "carl"),
    ("highD", "diffusion_planner"),
    ("exiD", "carl"),
    ("rounD", "flow_planner"),
    ("inD", "vector_planner"),
]
BANDS = ["B0_tail", "B1_tail", "B2", "B3", "extrapolation", "OOS"]
# Full academic names (INVARIANTS.md item 20). Code keys stay in source columns only.
DISPLAY_NAMES = {
    "R": "Reference Trajectory Tracking (Log Replay)",
    "A": "Full Autonomous Background Traffic",
    "Route-IDM": "Route-Constrained IDM",
    "Det": "LitSim-style Deterministic Conflict-Triggered Handover",
    "Nom": "Zero-Error Nominal Paired Control",
    "Emp": "Empirical-Error Selective Handover (16-Pair Baseline)",
    "Single-Fixed": "Single-Branch Two-State Unpaired Control",
    "Paired-Emp": "Step-Wise Coupled Counterfactual Selective Handover",
    "Paired-Emp-GateOnly": "Gate-Only Paired Design Ablation",
    "Compliant-Paired-Emp": "Three-State Compliant Design Ablation",
    "Paired-Nom": "Zero-Error Two-State Paired Control",
}
DISPLAY_NAMES_ZH = {
    "R": "全程参考轨迹跟踪（实录回放）",
    "A": "全程自主背景交通",
    "Route-IDM": "沿参考路径的智能驾驶员模型调速",
    "Det": "类 LitSim 确定性冲突触发移交",
    "Nom": "零误差标称配对对照",
    "Emp": "冻结 16 对经验误差移交基线",
    "Single-Fixed": "单分支二态无配对对照",
    "Paired-Emp": "基于加权经验测度的逐步耦合反事实选择性移交",
    "Paired-Emp-GateOnly": "仅门控配对设计消融",
    "Compliant-Paired-Emp": "三态顺应微调设计消融",
    "Paired-Nom": "零误差二态配对对照",
}


def annotate_names(table, col="arm", prefix="display"):
    values = set(table[col].dropna())
    missing = values - DISPLAY_NAMES.keys()
    assert not missing, f"unmapped world names {missing}"
    at = list(table.columns).index(col) + 1
    table = table.copy()
    table.insert(at, f"{prefix}_name_en", table[col].map(DISPLAY_NAMES))
    table.insert(at + 1, f"{prefix}_name_zh", table[col].map(DISPLAY_NAMES_ZH))
    return table


def write(name, table):
    TABLES.mkdir(parents=True, exist_ok=True)
    for col in ("arm", "mode", "world"):
        if col in table:
            table = annotate_names(table, col)
            break
    for col in ("control", "mask_arm"):
        if col in table:
            table = annotate_names(table, col, col)
    table.to_csv(TABLES / f"{name}.csv", index=False)


def seed_isolation():
    quota_dir = ADS / "dataset_comparison/risk_quota"
    rows = []
    for prior in ("quota", "natural"):
        path = quota_dir / f"{prior}_pool.csv"
        lock = json.loads((quota_dir / f"{prior}_design.json").read_text())
        assert sha256(path) == lock["files"][str(path)]
        pool = pd.read_csv(path, dtype=str)
        for domain, group in pool.groupby("domain"):
            planner = dict(GROUPS)[domain]
            base = ADS / domain / planner / "mechanism"
            if domain == "highD":
                panel = pd.read_csv(ADS / "highD/safety/streams.csv").query(
                    "panel=='mechanism'"
                )
                names = [
                    "instance",
                    "root",
                    "exogenous",
                    "physical",
                    "stream",
                    "carl_stream",
                ]
            elif domain == "rounD":
                panel = pd.DataFrame(
                    json.loads((base / "mechanism/roots.json").read_text())["cases"]
                )
                names = ["instance_id", "root_id", "physical_key", "reference_identity"]
            else:
                panel = pd.DataFrame(
                    json.loads((base / "panel.json").read_text())["panels"]["tail"]
                )
                names = ["instance_id", "root_sha256", "exogenous_sha256"]
            assert (
                len(group) == group.instance_id.nunique() == 7500
                and len(panel) == panel[names[1]].nunique() == 1024
            )
            held = set(
                group[
                    ["root_id", "root_sha256", "exogenous_sha256", "instance_id"]
                ].values.ravel()
            )
            overlap = {name: len(set(panel[name]) & held) for name in names}
            history = lock["isolation"][domain]["development_search_repair_overlap"]
            assert not any(overlap.values()) and history == 0
            rows.append(
                dict(
                    domain=domain,
                    prior=prior,
                    mechanism=1024,
                    held=7500,
                    direct_overlap=sum(overlap.values()),
                    fields=" ".join(names),
                    archived_development_search_repair_overlap=history,
                    source=str(quota_dir / f"{prior}_design.json"),
                )
            )
    write("isolation", pd.DataFrame(rows))


def validation():
    data = []
    checks = []
    curves = []
    steps = []
    for d in DOMAINS:
        dest = folder(d)
        rule = val.chosen(d)
        part = pd.read_csv(dest / "validation.csv")
        assert tuple(part.arm) == ARMS
        part["alpha"] = rule.alpha_pct / 100.0
        part["delta"] = np.where(part.arm.isin(ARMS[3:5]), val.ABLATION_DELTA, 0.0)
        part.loc[part.arm == "Emp", ["alpha", "delta"]] = np.nan
        data.append(part)
        audit = pd.read_csv(dest / "enumeration.csv")
        assert tuple(audit.arm) == ARMS[1:] and (audit.audited == audit.decisions).all()
        checks.append(audit)
        curve = pd.read_csv(dest / "quantization.csv")
        curve["representatives"] = "diagnostic refit" if d == "highD" else "Train"
        curves.append(curve)
        steps.append(pd.read_csv(dest / "convergence.csv"))
    tab = pd.concat(data, ignore_index=True)
    assert tab[tab.arm == "Emp"].windows.sum() == 121
    old = pd.read_csv(ROOT / "dataset_comparison/response_factual.csv").query(
        "script==0 and mode in ['R','A','Route-IDM','Det','Emp']"
    )
    old = old[["domain", "mode", "windows", "ade", "handovers", "npc"]].rename(
        columns={"mode": "arm", "ade": "ade_m", "handovers": "neutral", "npc": "actors"}
    )
    write(
        "validation",
        pd.concat([tab.assign(panel="Val"), old.assign(panel="archived factual Test")]),
    )
    checks = pd.concat(checks)
    write("enumeration", checks)
    write("quantization", pd.concat(curves))
    steps = pd.concat(steps)
    write("convergence", steps)
    return tab, checks, steps


def consolidate(path):
    merged = path.parent / (path.name + ".csv.gz")
    if merged.exists():
        return pd.read_csv(merged, low_memory=False, float_precision="round_trip")
    parts = sorted(path.glob("[0-9]*.csv"))
    raw = pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p in parts], ignore_index=True
    )
    return raw


def compact(path, raw):
    target = path.parent / (path.name + ".csv.gz")
    if not target.exists():
        pending = target.with_suffix(".pending.gz")
        raw.to_csv(pending, index=False)
        restored = pd.read_csv(pending, low_memory=False, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            raw, restored, check_dtype=False, check_exact=True
        )
        pending.replace(target)
        for p in path.glob("[0-9]*.csv"):
            p.unlink()
        if path.name == "spatial":
            path.rmdir()


def spatial():
    rows = []
    for domain, n in (("exiD", 804), ("rounD", 1130), ("inD", 218)):
        dest = folder(domain)
        spec = json.loads((dest / "spatial_design.json").read_text())
        raw = consolidate(dest / "spatial")
        assert (
            len(raw) == 6 * n
            and raw.window.nunique() == n
            and not raw.duplicated(["arm", "window"]).any()
        )
        emp = raw[raw.arm == "Emp"]
        for arm in ARMS:
            x = raw[raw.arm == arm]
            assert len(x) == n and x.prefix.all()
            rows.append(
                dict(
                    domain=domain,
                    arm=arm,
                    proposed=spec["proposed"],
                    eligible=n,
                    excluded=spec["proposed"] - n,
                    added=x.added.sum(),
                    rate=x.added.mean(),
                    physical_steps=x.physical_steps.sum(),
                    archived=x.archived.sum(),
                    emp_archive_differences=(emp.archived != emp.added).sum(),
                )
            )
        compact(dest / "spatial", raw)
    result = pd.DataFrame(rows)
    write("spatial", result)
    return result


def mechanism():
    summaries, bands, policy, paired = [], [], [], []
    for d, p in GROUPS:
        dest = folder(d) / p
        raw = consolidate(dest)
        base = raw[raw.policy == "Base"]
        emp = base[base.arm == "Emp"].set_index("instance", verify_integrity=True)
        assert len(emp) == emp.root.nunique() == 1024 and len(base) == 6144
        assert len(raw) == (8192 if p == "diffusion_planner" else 6144)
        assert base.band.isin(BANDS).all()
        assert raw.violation.equals(raw.collision | raw.offroad)
        for arm in ARMS:
            x = (
                base[base.arm == arm]
                .set_index("instance", verify_integrity=True)
                .loc[emp.index]
            )
            assert x.root.equals(emp.root) and x.band.equals(emp.band)
            added = ~emp.collision & x.collision
            valid = emp.world_valid_prefix & x.world_valid_prefix
            known = x.target > 0
            late = (
                added & known & (x.emp_target_at >= 0) & (x.target_at > x.emp_target_at)
            )
            missed = added & known & (x.target_at < 0)
            summaries.append(
                dict(
                    domain=d,
                    planner=p,
                    arm=arm,
                    roots=len(x),
                    physical_steps=x.physical_steps.sum(),
                    violations=x.violation.sum(),
                    collisions=x.collision.sum(),
                    offroad=x.offroad.sum(),
                    invalid=(~x.world_valid_prefix).sum(),
                    valid_failures=(x.violation & x.world_valid_prefix).sum(),
                    paired_valid=valid.sum(),
                    paired_invalid=(~valid).sum(),
                    valid_emp_only=(valid & emp.violation & ~x.violation).sum(),
                    valid_arm_only=(valid & x.violation & ~emp.violation).sum(),
                    collision_added=added.sum(),
                    collision_removed=(emp.collision & ~x.collision).sum(),
                    late=late.sum(),
                    missed=missed.sum(),
                    unknown_target=(added & ~known).sum(),
                    handovers=x.handovers.sum(),
                    adjustments=x.adjustments.sum(),
                    preexisting=x.preexisting.sum(),
                    cf_triggers=x.cf_triggers.sum(),
                    checks=x.checks.sum(),
                    opportunities=x.opportunities.sum(),
                    pre_handover_divergence=x.prefix_match.eq(False).sum(),
                    emp_archive_differences=emp.archive_match.eq(False).sum(),
                    mean_s=x.batch_share_s.mean(),
                    wall_ratio=x.batch_share_s.mean() / emp.batch_share_s.mean(),
                )
            )
            if arm == ARMS[4]:
                for control in ARMS[2:4]:
                    ref = base[base.arm == control].set_index("instance").loc[x.index]
                    both = ref.world_valid_prefix & x.world_valid_prefix
                    added = x.collision & ~ref.collision
                    removed = ref.collision & ~x.collision
                    paired.append(
                        dict(
                            domain=d,
                            planner=p,
                            arm=arm,
                            control=control,
                            roots=len(x),
                            both_collision=(x.collision & ref.collision).sum(),
                            neither_collision=(~x.collision & ~ref.collision).sum(),
                            added=added.sum(),
                            removed=removed.sum(),
                            paired_invalid=(~both).sum(),
                            valid_added=(both & added).sum(),
                            valid_removed=(both & removed).sum(),
                        )
                    )
                for band in BANDS:
                    group = x[x.band == band]
                    total = group.opportunities.sum()
                    adjust = group.adjustments.sum()
                    transfer = group.handovers.sum()
                    keep = total - adjust - transfer
                    assert keep >= 0
                    bands.append(
                        dict(
                            domain=d,
                            planner=p,
                            band=band,
                            roots=len(group),
                            decisions=total,
                            tracking=keep,
                            adjustment=adjust,
                            transfer=transfer,
                            tracking_rate=keep / total if total else np.nan,
                            adjustment_rate=adjust / total if total else np.nan,
                            transfer_rate=transfer / total if total else np.nan,
                        )
                    )
        if p == "diffusion_planner":
            present_worlds = [
                arm
                for arm in (ARMS[2], ARMS[4])
                if {"Base", "conservative", "B"} <= set(raw[raw.arm == arm].policy)
            ]
            primary = present_worlds[0]
            wide = raw[raw.arm == primary].pivot(
                index=["instance", "root"], columns="policy", values="violation"
            )
            assert len(wide) == 1024 and wide.notna().all().all()
            archive = ADS / "highD/safety/mechanism/diffusion_planner/continuation"
            old = (
                pd.read_csv(archive / "paired_roots.csv")
                .set_index(["instance", "root"])
                .loc[wide.index]
            )
            for mode in ("Det", "Emp", primary):
                outcomes = (
                    wide
                    if mode == primary
                    else pd.DataFrame({k: old[f"{k}_{mode}_violation"] for k in wide})
                )
                for name in ("Base", "conservative", "B"):
                    delta = outcomes[name].astype(int) - outcomes.Base.astype(int)
                    policy.append(
                        dict(
                            world=mode,
                            policy=name,
                            roots=len(delta),
                            violations=outcomes[name].sum(),
                            added=(delta > 0).sum(),
                            removed=(delta < 0).sum(),
                            delta_pp=100 * delta.mean(),
                            source="M2" if mode == primary else "archived",
                        )
                    )
        compact(dest, raw)
    tab = pd.DataFrame(summaries)
    old = pd.read_csv(ADS / "dataset_comparison/mechanism_totals.csv").query(
        "arm=='Base' and mode in ['R','A','Route-IDM','Det','Emp']"
    )
    cols = dict(
        ads="planner",
        mode="arm",
        n="roots",
        violation="violations",
        collision="collisions",
        background_invalid="invalid",
    )
    old = old[["domain", "physical_steps", "offroad", *cols]].rename(columns=cols)
    write(
        "mechanism", pd.concat([tab.assign(panel="M2"), old.assign(panel="archived")])
    )
    write("risk_states", pd.DataFrame(bands))
    write("paired_collisions", pd.DataFrame(paired))
    write("policy_reversal", pd.DataFrame(policy))
    return tab


def triggered_realism():
    parts = [pd.read_csv(folder(d) / "local_realism.csv") for d in DOMAINS]
    table = pd.concat(parts, ignore_index=True)
    write("triggered_realism", table)
    return table


def divergence(p, q):
    """Row-wise Jensen-Shannon divergence in nats between count rows."""
    p = p / np.maximum(p.sum(-1, keepdims=True), 1)
    q = q / np.maximum(q.sum(-1, keepdims=True), 1)
    m = 0.5 * (p + q)
    return 0.5 * (rel_entr(p, m).sum(-1) + rel_entr(q, m).sum(-1))


def factual():
    """Benchmark D: held-out Test factual accuracy and 6 s marginal realism."""
    accuracy, marginal = [], []
    for d in DOMAINS:
        dest = folder(d)
        frame = pd.read_csv(dest / "factual_windows.csv.gz")
        clusters = Clusters(frame.recording, d, "m2_factual")
        base = {
            b: frame[frame["mode"] == b].set_index("window")[["ade", "fde"]]
            for b in ("Emp", "R")
        }
        for mode, x in frame.groupby("mode", sort=False):
            x = x.set_index("window", drop=False)
            for b, ref in base.items():
                x[f"ade_minus_{b.lower()}"] = x.ade - ref.ade.reindex(x.index)
            x["fde_minus_emp"] = x.fde - base["Emp"].fde.reindex(x.index)
            names = ["ade", "fde", "ade_minus_emp", "ade_minus_r", "fde_minus_emp"]
            boot = clusters.means(x.reset_index(drop=True), "recording", names)
            row = dict(
                domain=d,
                mode=mode,
                windows=len(x),
                recordings=x.recording.nunique(),
                scored=int(x.ade.count()),
                handovers=x.switches.sum(min_count=1),
                handover_rate=x.switches.sum(min_count=1) / x.npc.sum(),
                contact=int(x.contact.sum()),
                background=int(x.background.sum()),
                ego_exit=int(x.ego_exit.sum()),
                npc_exit=int(x.npc_exit.sum()),
                max_dv=x.max_dv.max(),
                max_dsteer=x.max_dsteer.max(),
                micro_steps=int(x.micro_steps.sum()),
                micro_max_dv=x.micro_max_dv.max(),
                micro_max_dsteer=x.micro_max_dsteer.max(),
                micro_offroad=int(x.micro_offroad.sum()),
            )
            for name in names:
                row[name] = x[name].mean()
                row[name + "_lo"], row[name + "_hi"] = interval(boot[name])
            accuracy.append(row)
        with np.load(dest / "factual_histograms.npz") as z:
            modes = list(z["modes"])
            assert list(z["recordings"]) == list(clusters.ids)
            for feature in z["features"]:
                counts = z["counts_" + feature].astype(float)
                real = counts[:, 0]
                for k, mode in enumerate(modes[1:], 1):
                    p, q = counts[:, k].sum(0), real.sum(0)
                    low, high = interval(
                        divergence(clusters.weights @ counts[:, k], clusters.weights @ real)
                    )
                    per = divergence(counts[:, k], real)
                    marginal.append(
                        dict(
                            domain=d,
                            mode=mode,
                            feature=str(feature),
                            jsd_nats=float(divergence(p, q)),
                            jsd_lo=low,
                            jsd_hi=high,
                            mean_rec_jsd_nats=float(np.nanmean(per[counts[:, k].sum(1) > 0])),
                            model_samples=int(p.sum()),
                            real_samples=int(q.sum()),
                        )
                    )
    marginal = pd.DataFrame(marginal)
    for ref, name in (("A", "jsd_minus_a"), ("Route-IDM", "jsd_minus_route_idm")):
        base = marginal[marginal["mode"] == ref].set_index(["domain", "feature"]).jsd_nats
        keys = pd.MultiIndex.from_frame(marginal[["domain", "feature"]])
        marginal[name] = marginal.jsd_nats.to_numpy() - base.reindex(keys).to_numpy()
    accuracy = pd.DataFrame(accuracy)
    write("factual_accuracy", accuracy)
    write("marginal_jsd", marginal)
    return accuracy, marginal


def assess(
    tab, checks, convergence, control, mechanisms, factual_acc=None, marginal_jsd=None
):
    criteria = []
    for arm in ARMS[2:5]:
        neg = control[control.arm == arm].set_index("domain")
        spatial_ok = (
            neg.at["exiD", "added"] < 18
            and neg.loc[["rounD", "inD"], "added"].sum() == 0
            and neg.emp_archive_differences.sum() == 0
        )
        for d in DOMAINS:
            t = tab[tab.domain == d].set_index("arm")
            v = t.loc[arm]
            emp = t.loc["Emp"]
            panel = mechanisms[mechanisms.domain == d]

            def column(name):
                return panel.pivot(index="planner", columns="arm", values=name)

            m, ho, late = column("collisions"), column("handovers"), column("late")
            x = panel[panel.arm == arm]
            audit = checks[(checks.domain == d) & (checks.arm == arm)]
            conv = convergence[(convergence.domain == d) & convergence.selected]
            if arm == ARMS[4]:
                fewer = (ho[arm] < ho[ARMS[2]]).all() and (m[arm] <= m[ARMS[2]]).all()
                tie = ((m[arm] < m[ARMS[3]]).any() or (late[arm] < late[ARMS[3]]).any()) and (
                    m[arm] <= m[ARMS[3]]
                ).all()
                strict = bool(fewer and tie)
            gates = dict(
                neutral=v.neutral_rate <= emp.neutral_rate + 0.01,
                ade=v.ade_m <= emp.ade_m,
                prefix=v.prefix_equal,
                continuity=v.max_switch_error_m < 0.0004,
                enumeration=audit.audited.item() > 0,
                convergence=bool(
                    conv.agreement_vs_64.item() >= 0.99 and conv.neutral_match_64.item()
                ),
                spatial=spatial_ok,
                collision=(m[arm] <= m.Emp).all(),
                missed=x.missed.sum() == 0,
                identified=x.unknown_target.sum() == 0,
                conflict_visible=(x.cf_triggers > 0).all(),
                archive=x.emp_archive_differences.sum() == 0,
                wall=v.wall_ratio <= 1.5,
            )
            if factual_acc is not None and marginal_jsd is not None:
                fa = factual_acc[factual_acc.domain == d].set_index("mode")
                mj = marginal_jsd[marginal_jsd.domain == d]
                if arm in fa.index:

                    def mean_jsd(mode):
                        return mj[mj["mode"] == mode].jsd_nats.mean()

                    exit_cap = max(
                        fa.at["Emp", "npc_exit"],
                        fa.at["R", "npc_exit"] if "R" in fa.index else fa.at["Emp", "npc_exit"],
                    )
                    gates.update(
                        factual_ade=bool(fa.at[arm, "ade"] <= fa.at["Emp", "ade"] + 1e-6),
                        factual_fde=bool(fa.at[arm, "fde"] <= fa.at["Emp", "fde"] + 1e-6),
                        factual_npc_exit=bool(fa.at[arm, "npc_exit"] <= exit_cap),
                        marginal_jsd=bool(
                            mean_jsd(arm) < mean_jsd("A")
                            and mean_jsd(arm) < mean_jsd("Route-IDM")
                        ),
                    )
            criteria.append(
                dict(
                    domain=d,
                    arm=arm,
                    **gates,
                    late=int(x.late.sum()),
                    strict_superiority=strict if arm == ARMS[4] else None,
                    passed=all(gates.values()),
                    downstream="Emp",
                )
            )
    write("decision", pd.DataFrame(criteria))


if __name__ == "__main__":
    seed_isolation()
    checked = validation()
    controls, panels = spatial(), mechanism()
    if all((folder(d) / "local_realism.csv").exists() for d in DOMAINS):
        triggered_realism()
    benchmark = (None, None)
    if all((folder(d) / "factual_windows.csv.gz").exists() for d in DOMAINS):
        benchmark = factual()
    assess(*checked, controls, panels, *benchmark)
