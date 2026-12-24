"""Read back frame-zero evidence and derive panel counts without selecting on success."""

import numpy as np
import pandas as pd

from ads.comparison import joint_mechanism as mechanism
from ads.comparison.mechanism_tables import PANELS, TABLES

response = mechanism.response


def audit(domain, collisions, summary, rows, traces):
    mechanism.verify(summary, rows)
    indices = list(dict.fromkeys(r["candidate"] for r in rows))
    assert indices == list(range(len(indices)))
    assert set(traces) == {(i, m) for i in indices for m in response.MODES}
    passed = {}
    for mode in response.MODES:
        first = [r for r in rows if r["mode"] == mode and r["repeat"] == 1]
        assert [r["candidate"] for r in first] == indices
        directions = response.eligible(domain, first, collisions[mode])
        assert summary[mode.lower()] == next(iter(directions), -1)
        passed[mode] = directions
    common = set(passed["Emp"]) & set(passed["Det"])
    assert summary["common"] == min(common, default=-1)
    assert bool(summary["censored"]) == (not common and not summary["exhausted"])
    origin = traces[0, "Emp"]
    for r in rows:
        i, mode = r["candidate"], r["mode"]
        assert r["direction"] == passed[mode].get(i, "")
        assert r["reproduced"] == r["safe"]
        if r["usable"]:
            assert r["safe"] and r["progress_m"] > 0 and r["steps"] == response.HORIZON
            assert not any(
                r[k]
                for k in (
                    "collision",
                    "offroad",
                    "background",
                    "stall",
                    "missing",
                    "end_risk",
                )
            )
        t = traces[i, mode]
        assert len(t["commands"]) == r["steps"] == len(t["states"]) - 1
        for key in ("states", "visible"):
            np.testing.assert_array_equal(t[key][0], origin[key][0])
    return passed


def panel(domain, model, folder):
    base = mechanism.roster(folder).set_index("instance")
    dest = folder / "joint"
    roots = pd.read_csv(dest / "roots.csv").set_index("instance", verify_integrity=True)
    pd.testing.assert_frame_equal(base, roots[base.columns], check_dtype=False)
    ledger = pd.read_csv(dest / "executions.csv.gz", keep_default_na=False)
    grouped = ledger.groupby("instance", sort=False)
    assert set(grouped.groups) == set(roots.index[roots.both])
    losses = []
    for uid, r in roots[roots.both].iterrows():
        result, rows, traces = pd.read_pickle(dest / "traces" / (uid + ".pkl.gz"))
        for key in (
            "emp",
            "det",
            "common",
            "steps",
            "attempts",
            "censored",
            "exhausted",
        ):
            assert result[key] == r[key]
        assert r.D == (r.common >= 0)
        passed = audit(
            domain,
            {m: r[m + "_collision"] for m in response.MODES},
            result,
            rows,
            traces,
        )
        evidence = grouped.get_group(uid)
        assert evidence.root.eq(r.root).all()
        for name in (
            "mode",
            "start",
            "candidate",
            "family",
            "parameters",
            "direction",
            "repeat",
            "reproduced",
            "steps",
            "cumulative",
            "safe",
            "usable",
        ):
            assert evidence[name].tolist() == [a[name] for a in rows]
        for mode in response.MODES:
            x = evidence[(evidence["mode"] == mode) & (evidence["repeat"] == 1)]
            losses.append(
                {
                    "instance": uid,
                    "root": r.root,
                    "mode": mode,
                    "attempted": len(x),
                    "safe": x.safe.sum(),
                    "usable": x.usable.sum(),
                    "qualified": len(passed[mode]),
                    "passed": " ".join(map(str, passed[mode])),
                    "collision": x.collision.sum(),
                    "offroad": x.offroad.sum(),
                    "background": x.background.sum(),
                    "end_risk": (x.safe & x.end_risk).sum(),
                    "missing": (x.safe & x.missing).sum(),
                    "stall": (x.safe & (x.stall | (x.progress_m <= 0))).sum(),
                    "direction_rejected": x.usable.sum() - len(passed[mode]),
                    "steps": evidence.loc[evidence["mode"] == mode, "steps"].sum(),
                }
            )
    x = pd.DataFrame(losses)
    assert x.steps.sum() == ledger.steps.sum() == roots.steps.sum()
    x.to_csv(dest / "screening.csv", index=False)
    valid = roots.comparable
    emp = roots.Emp_world_valid_prefix & roots.Emp_violation
    det = roots.Det_world_valid_prefix & roots.Det_violation
    separate = (roots.emp >= 0) & (roots.det >= 0)
    assert (roots.D <= separate).all() and (separate <= roots.both).all()
    counts = {
        "domain": domain,
        "ads": model,
        "n": len(roots),
        "incomparable": (~valid).sum(),
        "emp_invalid": (~roots.Emp_world_valid_prefix).sum(),
        "det_invalid": (~roots.Det_world_valid_prefix).sum(),
        "emp_f": emp.sum(),
        "det_f": det.sum(),
        "neither": (valid & ~emp & ~det).sum(),
        "emp_only": (valid & emp & ~det).sum(),
        "det_only": (valid & det & ~emp).sum(),
        "both": roots.both.sum(),
        "type_changed": (
            roots.both
            & (
                (roots.Emp_collision != roots.Det_collision)
                | (roots.Emp_offroad != roots.Det_offroad)
            )
        ).sum(),
        "both_legacy_eligible": roots.joint_eligible.sum(),
        "emp_rule": (roots.emp >= 0).sum(),
        "det_rule": (roots.det >= 0).sum(),
        "separate": separate.sum(),
        "common": roots.D.sum(),
        "different_first": (separate & (roots.emp != roots.det)).sum(),
        "no_shared": (separate & ~roots.D).sum(),
        "no_rule": (roots.both & ~separate).sum(),
        "censored": roots.censored.eq(True).sum(),
        "executions": len(ledger),
        "steps": ledger.steps.sum(),
        "worker_s": roots.elapsed_s.sum(),
    }
    assert (
        sum(
            counts[k]
            for k in ("incomparable", "neither", "emp_only", "det_only", "both")
        )
        == 1024
    )
    for k in ("emp_f", "both", "emp_rule", "separate"):
        counts["excluded_from_" + k] = counts[k] - counts["common"]
    print(
        domain, model, counts["both"], counts["separate"], counts["common"], flush=True
    )
    return counts


def main():
    rows = [panel(*key, folder) for key, folder in PANELS.items()]
    pd.DataFrame(rows).to_csv(TABLES / "joint_response.csv", index=False)


if __name__ == "__main__":
    main()
