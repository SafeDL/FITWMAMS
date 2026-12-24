"""Coverage and cost at fixed proposal counts or fixed per-round physical budgets."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.intervals import paired
from ads.comparison.protocol import ADS, TABLES, sha256

FRESH = ADS / "rounD/flow_planner/search/fresh"
FIELDS = ["root_id", "physical_key", "reference_identity"]


def knots(domain):
    dest = Path("results/normalizing_flow") / domain / "knot_comparison"
    options = json.loads((dest / "scale.json").read_text())
    assert sha256(dest / "val_rms.csv") == options["val"]
    val = pd.read_csv(dest / "val_rms.csv")
    frame = pd.read_csv(
        dest / "proposals.csv",
        dtype={"origin": str, "instance": str},
        float_precision="round_trip",
    )
    assert len(frame) == 4096 and frame.origin.nunique() == 256
    assert not frame.duplicated(["origin", "arm", "draw"]).any()
    assert frame.groupby(["origin", "arm"]).size().eq(8).all()
    assert frame.admitted.equals(frame.interaction.notna())
    for col in [
        "interaction",
        "violation",
        "verified",
        "collision",
        "offroad",
        "clean",
    ]:
        assert frame.loc[frame.admitted, col].notna().all()
        frame[col] = frame[col].eq(True)
    assert (
        frame.covered.equals(frame.radius.gt(1))
        and (frame.covered <= frame.interaction).all()
    )
    assert (frame.verified <= frame.violation).all()
    frame["effective"] = frame.violation & frame.clean
    frame["rejected"] = ~frame.admitted
    frame["proposal_steps"] = frame[["steps", "witness_steps", "admission_steps"]].sum(
        axis=1
    )
    frame["invalid"] = frame.admitted & ~frame.clean
    frame.groupby(["arm", "reason"], dropna=False).size().to_csv(
        dest / "rejections.csv"
    )
    names = [
        "admitted",
        "rejected",
        "interaction",
        "covered",
        "violation",
        "effective",
        "verified",
        "collision",
        "offroad",
        "invalid",
        "admission_steps",
        "steps",
        "witness_steps",
        "proposal_steps",
    ]
    origins = frame.groupby(["arm", "origin"])[names].sum()
    origins.to_csv(dest / "by_origin.csv")
    delta = (origins.loc["latent"] - origins.loc["physical"]) * 100 / 8
    limits = paired(delta, domain, "knots")
    pd.DataFrame(
        {"latent_minus_physical_per100": delta.mean(), "lo": limits[0], "hi": limits[1]}
    ).to_csv(dest / "contrasts.csv")
    summary = []
    for arm, q in frame.groupby("arm"):
        v = val[arm + "_m"]
        row = dict(
            domain=domain,
            arm=arm,
            origins=q.origin.nunique(),
            attempts=len(q),
            shared_baseline_steps=q.drop_duplicates("origin").baseline_steps.sum(),
            shared_origin_worker_s=q.drop_duplicates("origin").origin_seconds.sum(),
            covered_per100=100 * q.covered.mean(),
            **q[names].sum().to_dict(),
        )
        for kind, values in [("val", v), ("proposal", q.rms_m)]:
            assert np.isfinite(values).all()
            row[kind + "_rms_m"] = np.sqrt(np.mean(values**2))
            for quantile in [10, 50, 90]:
                row[f"{kind}_p{quantile}_m"] = values.quantile(quantile / 100)
        summary.append(row)
    a, b = summary
    assert a["arm"] == "latent" and b["arm"] == "physical"
    error = abs(b["proposal_rms_m"] / a["proposal_rms_m"] - 1)
    assert abs(a["val_rms_m"] - b["val_rms_m"]) < 1e-5
    table = pd.DataFrame(summary).assign(
        relative_error=error, matched=error <= options["tolerance"]
    )
    table.to_csv(dest / "summary.csv", index=False)
    print(
        table[
            [
                "domain",
                "arm",
                "proposal_rms_m",
                "matched",
                "covered_per100",
                "effective",
                "verified",
            ]
        ]
    )


def audit_round(index, previous):
    folder = FRESH / str(index)
    protocol = json.loads((folder / "experiment.json").read_text())
    for filename, digest in protocol["inputs"].items():
        assert sha256(Path(filename)) == digest, filename
    summary = pd.read_csv(folder / "round.csv").set_index("method")
    assert set(summary.index) == set(protocol["methods"]) and len(summary) == 3
    roots = pd.read_csv(folder / "admission.csv")
    selected = roots[roots.selected]
    assert len(selected) == 80 and len(roots) <= 20000
    initial = set(selected.root_id)
    charges = roots.qualification_steps.sum()
    updates = pd.read_csv(folder / "updates.csv")
    identities = {f: set() for f in FIELDS}
    for name in protocol["methods"]:
        p = folder / (name + ".csv")
        assert sha256(p) == summary.at[name, "ledger"]
        t = pd.read_csv(p)
        assert set(t.root_id[:80]) == initial
        assert list(t.operator[:80].unique()) == ["shared"]
        if name == "uniform_subset":
            common = t
        else:
            count = 92 if name == "cem" else 80
            keys = sorted((set(t) & set(common)) - {"directory"})
            # The adaptive arm assigns its own feedback credit after the common execution.
            if name == "equal_cost_adaptive":
                keys.remove("allocated_credit")
            pd.testing.assert_frame_equal(
                t[keys].head(count), common[keys].head(count), check_dtype=False
            )
        for key in FIELDS:
            ids = set(t[key].dropna())
            assert not ids & previous[key], (index, key)
            identities[key].update(ids)
        total = t[["qualification_steps", "ads_steps", "witness_steps"]].sum()
        assert (total == summary.loc[name, total.index]).all()
        assert total.sum() + charges == 450000 == summary.at[name, "physical_steps"]
        assert t.iloc[:80].result.eq("executed").all()
        executed = t[t.result == "executed"]
        q = t[t.qualified_failure]
        assert q.result.eq("executed").all() and q.witness_steps.gt(0).all()
        assert q.root_id.nunique() == summary.at[name, "roots"]
        assert q.instance_id.nunique() == summary.at[name, "deduplicated_outputs"]
        for r in q.itertuples():
            assert (
                sha256(Path(r.directory) / "verified_witness.npz") == r.witness_sha256
            )
            assert sha256(Path(r.directory) / "correction.npz") == r.targets_sha256
        fresh = t.operator.eq("independent")
        fail = t.result.ne("executed")
        for k, value in {
            "admission_attempts": len(roots),
            "admission_rejected": len(roots) - 80,
            "shared_execution_steps": total_shared(t),
            "executed": len(executed),
            "executed_fresh": t.loc[fresh & ~fail, "root_id"].nunique(),
            "initial_outputs": q.root_id.isin(initial).sum(),
            "fresh_outputs": (~q.root_id.isin(initial)).sum(),
            "rejected_steps": t.loc[fail, "qualification_steps"].sum(),
            "proposal_rejection_rate": fail.sum() / (len(t) - 80),
            "budget_censored": t.result.str.contains("censored").sum(),
            "updates": updates.updated.sum() if name == "cem" else 0,
        }.items():
            summary.at[name, k] = value
    for f in FIELDS:
        previous[f].update(identities[f])
    return summary.reset_index()


def total_shared(t):
    return (
        t.iloc[:80][["qualification_steps", "ads_steps", "witness_steps"]].sum().sum()
    )


def search():
    identities = {k: set() for k in FIELDS}
    rounds = pd.concat(
        [audit_round(i, identities) for i in range(3)], ignore_index=True
    )
    assert rounds.physical_steps.sum() == 4050000
    contrasts = []
    for i, x in rounds.groupby("round"):
        m = x.set_index("method")
        for method in ("uniform_subset", "cem"):
            names = [
                "roots",
                "deduplicated_outputs",
                "cover_1m",
                "maximum_root_fraction",
                "collisions",
                "offroad",
                "initial_roots",
                "new_roots",
                "new_attempts",
                "seconds",
            ]
            contrasts.append(
                dict(
                    round=i,
                    adaptive_minus=method,
                    **(
                        m.loc["equal_cost_adaptive", names] - m.loc[method, names]
                    ).to_dict(),
                )
            )
    rounds.to_csv(TABLES / "fresh_search.csv", index=False)
    pd.DataFrame(contrasts).to_csv(TABLES / "fresh_contrasts.csv", index=False)


if __name__ == "__main__":
    for target in sys.argv[1:] or ("highD", "rounD", "search"):
        if target == "search":
            search()
        else:
            knots(target)
