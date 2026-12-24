"""Independent paired effects, validity bounds, and distinct core and quota analyses."""

from collections import defaultdict

import numpy as np
import pandas as pd

from ads.comparison import acceptance as study
from ads.comparison import mixture_estimates as mixtures
from ads.comparison.acceptance_execution import ARMS
from ads.comparison.acceptance_power import paired_bounds
from ads.comparison.highD import initial_context
from ads.comparison.protocol import TABLES, seed, sha256
from ads.failure_search import trajectory_diversity as metrics


def paired(control, candidate, usable):
    if not control.index.is_unique or not all(
        control.index.equals(x.index) for x in (candidate, usable)
    ):
        raise ValueError("Unpaired independent roots")
    n = len(control)
    a = control[usable]
    b = candidate[usable]
    add = int((~a & b).sum())
    remove = int((a & ~b).sum())
    m = n - len(a)
    assert int(b.sum() - a.sum()) == add - remove
    lo, hi = paired_bounds(add, remove, len(a)) if len(a) else (np.nan, np.nan)
    return {
        "roots": n,
        "pairs": len(a),
        "missing_pairs": m,
        "before": a.sum(),
        "after": b.sum(),
        "added": add,
        "eliminated": remove,
        "difference": b.mean() - a.mean(),
        "low99": lo,
        "high99": hi,
        "best": (add - remove - m) / n,
        "worst": (add - remove + m) / n,
        "worst_high99": paired_bounds(add + m, remove, n)[1],
    }


def outcomes(group, roster):
    domain, model = study.GROUPS[group]
    spec = study.verify(group)
    dest = study.intake.folder(domain) / model
    digest = sha256(study.LOCK)
    rows = []
    shapes = {}
    expected = roster[roster.paired | roster.quota]
    for (layer, b), _ in expected.groupby(["layer", "batch"]):
        seal, records = pd.read_pickle(dest / layer / f"{b:03d}.pkl.gz")
        assert seal == digest
        for row in records:
            uid = row["instance"]
            assert row["weight"] == spec["weights"][group][row["arm"]]
            if "shape" in row:
                assert row["arm"] == "Base" and uid not in shapes
                shapes[uid] = row.pop("shape")
            rows.append(row)
    data = pd.DataFrame(rows).rename(columns={"instance": "instance_id"})
    for arm in ARMS:
        x = data[data.arm == arm]
        assert x.instance_id.is_unique
        assert set(x.instance_id) == set(
            expected.loc[expected.paired | (arm == "Base"), "instance_id"]
        )
    assert data.groupby("instance_id").policy_stream.nunique().eq(1).all()
    assert data.policy_stream.nunique() == len(expected)
    assert data.violation.equals(data.collision | data.offroad)
    fields = [
        "instance_id",
        "root_id",
        "layer",
        "prior",
        "core",
        "quota",
        "paired",
        "topology",
        "risk",
    ]
    data = data.merge(expected[fields], on="instance_id", validate="m:1")
    data["usable"] = data.world_valid_prefix & ~data.truncated
    data["extended"] = data.violation | data.end_risk
    data["failure"] = data.violation & data.usable
    data["qualified"] = data.verified.eq(True) if "verified" in data else False
    data["conflict"] = data.min_ttc.le(1.5)
    assert set(shapes) == set(
        data.query("arm=='Base' and quota and failure").instance_id
    )
    data.to_csv(dest / "outcomes.csv.gz", index=False)
    return data, shapes


def effects(data, claim, tag, tables):
    for prior, layer in data[data.paired].groupby("prior"):
        arms = {
            name: x.set_index("root_id", verify_integrity=True).sort_index()
            for name, x in layer.groupby("arm")
        }
        for name, x in arms.items():
            tables["safety"].append(
                {
                    **tag,
                    "prior": prior,
                    "arm": name,
                    "roots": len(x),
                    "invalid": (~x.world_valid_prefix).sum(),
                    "avg_progress_m": x.progress_m.mean(),
                    "median_progress_m": x.progress_m.median(),
                    "wall_share_s": x.batch_share_s.sum(),
                    **{
                        k: int(x[k].sum())
                        for k in (
                            "steps",
                            "violation",
                            "collision",
                            "offroad",
                            "stall",
                            "clear",
                            "missing",
                            "end_risk",
                            "extended",
                            "failure",
                            "truncated",
                            "conflict",
                        )
                    },
                }
            )
        candidate = arms[ARMS[-1]]
        gate = prior == "tail" and claim != "estimate"
        for arm in ARMS[:2]:
            control = arms[arm]
            valid = control.usable & candidate.usable
            safe = valid & ~control.violation & ~candidate.violation
            progress = candidate.progress_m - control.progress_m
            for k in (
                "violation",
                "collision",
                "offroad",
                "stall",
                "end_risk",
                "extended",
            ):
                observed = valid.copy()
                if k in ("end_risk", "extended"):
                    observed &= ~control.missing & ~candidate.missing
                if k == "stall":
                    observed &= safe & control.clear & candidate.clear
                row = paired(control[k], candidate[k], observed)
                passed = (
                    gate
                    and k == "violation"
                    and row["high99"] < 0
                    and row["worst_high99"] < 0
                )
                tables["pairs"].append(
                    {
                        **tag,
                        "prior": prior,
                        "control": arm,
                        "endpoint": k,
                        **row,
                        "tested": gate and k == "violation",
                        "superior": passed,
                        "progress_change_m": progress.mean(),
                        "pair_safe": safe.sum(),
                        "safe_progress_change_m": progress[safe].mean(),
                    }
                )
                if k == "violation":
                    gate = passed and claim == "both"


def enrichment(x, tag):
    rng = np.random.default_rng(seed(tag["dataset"], "enrichment"))
    draws = {}
    row = {**tag, "replicates": mixtures.DRAWS}
    for prior, part in x[x.core].groupby("prior"):
        assert len(part) == study.intake.CORE
        rates = np.zeros(mixtures.DRAWS)
        for _, s in part.groupby("topology"):
            rates += rng.binomial(len(s), s.violation.mean(), size=len(rates))
        draws[prior] = rates / len(part)
        path = study.intake.folder(tag["dataset"]) / prior
        costs = pd.read_csv(path / "cost.csv")
        costs = costs[costs.admitted.cumsum() <= study.intake.CORE]
        assert costs.admitted.sum() == study.intake.CORE
        attempts = costs.proposed.sum()
        row.update(
            {
                prior + "_violations": part.violation.sum(),
                prior + "_rate": part.violation.mean(),
                prior + "_valid_failure": part.failure.sum(),
                prior + "_invalid": (~part.usable).sum(),
                prior + "_valid_per_1000": 1000 * part.failure.sum() / attempts,
                prior + "_proposals": attempts,
                prior + "_background_steps": costs.background_steps.sum(),
                prior + "_ads_steps": part.steps.sum(),
            }
        )
    diff = draws["tail"] - draws["natural"]
    row["difference"] = row["tail_rate"] - row["natural_rate"]
    row["low95"], row["high95"], row["low99"], row["high99"] = np.quantile(
        diff, [0.025, 0.975, 0.005, 0.995]
    )
    return row


def standardize(base, tag, tables):
    folder = study.intake.folder("highD")
    cases = []
    for prior in ("natural", "tail"):
        for i in range(study.intake.CORE // study.intake.BATCH):
            batch = pd.read_pickle(folder / prior / f"{i:03d}.pkl.gz")[1]
            cases.extend(initial_context.describe(item) for item in batch)
    x = base[base.core].rename(
        columns={
            "root_id": "root",
            "prior": "panel",
            "violation": "official_collision_or_offroad",
        }
    )
    pool = x.merge(pd.DataFrame(cases), on=["instance_id", "root"], validate="1:1")
    assert len(pool) == len(cases) == 2 * study.intake.CORE
    summary = initial_context.summarize(pool.assign(ads=tag["ads"]))
    tables["standardization"].extend(summary.to_dict("records"))
    boot = np.zeros(mixtures.DRAWS)
    rng = np.random.default_rng(seed("highD", "standardization"))
    for row in summary[summary.weight > 0].itertuples():
        for name, sign in (("tail", 1), ("natural", -1)):
            n = int(getattr(row, name + "_size"))
            boot += (
                sign
                * row.weight
                * rng.binomial(n, getattr(row, name + "_mean"), size=len(boot))
                / n
            )
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "standardized": summary.contribution_pp.sum() / 100,
        "standardized_lo": lo,
        "standardized_hi": hi,
    }


def profiles(base, shapes, roster, tag, tables):
    d = tag["dataset"]
    tail = roster[roster.layer == "tail"]
    levels = study.intake.cuts(d)
    core = study.intake.banks(d, tail.head(study.intake.CORE), levels)
    bank = study.intake.banks(d, tail, levels)
    quota = pd.read_csv(study.intake.folder(d) / "tail/quota.csv")
    costs = pd.read_csv(study.intake.folder(d) / "tail/cost.csv")
    assert costs.admitted.sum() == len(tail)
    intake = {
        "proposed": costs.proposed.sum(),
        "background_steps": costs.background_steps.sum(),
        "intake_s": costs.wall_s.sum(),
    }
    target = 35 // study.intake.SITES[d]
    x = base.set_index("root_id", verify_integrity=True)
    for method, cells in core.items():
        labels = {**tag, "method": method}
        inventory, rows = mixtures.summarize(cells, x.violation, 0, labels)
        usable = {
            key: [uid for uid in roots if x.at[uid, "usable"]]
            for key, roots in cells.items()
        }
        eligible, sensitivity = mixtures.summarize(usable, x.violation, 0, labels)
        for cell, good in zip(inventory, eligible, strict=True):
            cell.update(
                valid=good["roots"],
                failures=good["violations"],
                valid_rate=good["rate"],
            )
        for row, good in zip(rows, sensitivity, strict=True):
            assert (row["population"], row["profile"]) == (
                good["population"],
                good["profile"],
            )
            row.update(
                {
                    "valid_" + k: good[k]
                    for k in (
                        "empty_cells",
                        "roots",
                        "rate",
                        "difference",
                        "low95",
                        "high95",
                        "low99",
                        "high99",
                    )
                }
            )
        tables["cells"].extend(inventory)
        tables["mixtures"].extend(r for r in rows if r["population"] == "full")
        if quota.empty:
            tables["quota"].append(
                {**labels, **intake, "delivered": False, "size": len(tail)}
            )
            continue
        y = x.violation.reindex(tail.root_id)
        # Only selected supplemental prefixes have outcomes. Nonselected roots
        # must never enter the full-cell estimator or supply synthetic labels.
        pools = {
            (site, b): roots[: target * (3, 2, 3)[b]]
            for (site, b), roots in bank[method].items()
        }
        selected = np.concatenate(list(pools.values()))
        assert y.loc[selected].notna().all()
        _, rows = mixtures.summarize(
            pools, y.loc[selected].astype(bool), target, labels
        )
        for row in rows:
            if row["population"] != "quota":
                continue
            ids = quota[
                (quota.method == method) & (quota.profile == row["profile"])
            ].root_id
            part = x.loc[ids]
            assert len(part) == 210 and np.isclose(row["rate"], part.violation.mean())
            tables["mixtures"].append(row)
            totals = {
                **labels,
                "profile": row["profile"],
                **intake,
                "delivered": True,
                "size": len(tail),
                "roots": len(part),
                "mean_risk": part.risk.mean(),
                "valid": part.usable.sum(),
                "valid_clear_conflict": (
                    part.conflict & part.usable & ~part.violation
                ).sum(),
                "ads_steps": part.steps.sum(),
                "witness_steps": part.witness_steps.sum(),
                **{
                    k: part[k].sum()
                    for k in ("violation", "conflict", "failure", "qualified")
                },
            }
            total_steps = sum(
                totals[k] for k in ("background_steps", "ads_steps", "witness_steps")
            )
            baseline = x.loc[
                quota[(quota.method == method) & (quota.profile == "3:2:1")].root_id
            ]
            gain = part.risk.sum() - baseline.risk.sum()
            replaced = len(part.index.difference(baseline.index))
            bound = replaced * (levels[method][2] - levels[method][1])
            assert gain + 1.0e-10 >= bound
            totals.update(
                steps=total_steps,
                replaced=replaced,
                observed_gain=gain / len(part),
                lower_bound=bound / len(part),
            )
            for k in ("failure", "qualified"):
                totals[k + "_per_100k"] = 1.0e5 * totals[k] / total_steps
                events = part[part[k]].assign(attempt=lambda t: t.instance_id)
                radii = metrics.coverage(events, shapes)
                for radius in metrics.RADII_M:
                    totals[f"{k}_cover_{radius:g}m"] = (radii > radius).sum()
            tables["quota"].append(totals)


def report():
    design = study.plan()
    tables = defaultdict(list)
    for group, (d, m) in study.GROUPS.items():
        tag = {"dataset": d, "ads": m}
        roster = study.inputs(d, design["n"])
        data, shapes = outcomes(group, roster)
        effects(data, design["claims"][group], tag, tables)
        base = data[data.arm == "Base"]
        row = enrichment(base, tag)
        if d == "highD":
            row.update(standardize(base, tag, tables))
        tables["enrichment"].append(row)
        profiles(base, shapes, roster, tag, tables)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(TABLES / f"acceptance_{name}.csv", index=False)


if __name__ == "__main__":
    report()
