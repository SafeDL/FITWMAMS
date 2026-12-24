"""All-root safety, matched exposure progress, and end-of-window sensitivity."""

import sys
from itertools import combinations

import numpy as np
import pandas as pd

from ads.comparison.end_risk import convert, diagnostic, leaders
from ads.comparison.protocol import TABLES
from ads.failure_search.paired_statistics import binary_summary


def high_parts(file, record):
    with np.load(file) as data:
        states = data["states"]
        pose = convert(states, True)
        size = data["size"]
        valid = np.broadcast_to(data["valid"], pose.shape[:2])
        frame = pose[[-6 if len(pose) >= 6 else 0, -1], 0]
        lower, upper = data["bounds"]
        margin = (
            np.minimum(frame[:, 1] - lower, upper - frame[:, 1])
            - (
                np.abs(np.sin(frame[:, 2])) * size[0, 0]
                + np.abs(np.cos(frame[:, 2])) * size[0, 1]
            )
            / 2
        )
        pairs = data["pairs"]
        hits = pairs[:, 0, 1:] | pairs[:, 1:, 0]
        ii = np.flatnonzero(hits.any(1))
        contacts = list(np.flatnonzero(hits[ii[0]]) + 1) if len(ii) else []
        result = diagnostic(
            pose, valid, size, contacts, record.collision, record.violation, margin
        )
        assert result["steps"] == record.steps
        front, slot, closing = leaders(pose, size, valid)
        # Preserve the original highway definition, measured along the fixed road axis.
        dx = states[:, 1:, 0] - states[:, :1, 0]
        dy = np.abs(states[:, 1:, 1] - states[:, :1, 1])
        half = (size[0] + size[1:]) / 2
        ahead = (dx > 0) & (dy < half[:, 1] + 0.5) & valid[:, 1:]
        separation = np.where(ahead, dx - half[:, 0], np.inf).min(1, initial=np.inf)
        opportunity = (separation[-50:] > 30).mean()
        result.update(
            legacy_opportunity=opportunity,
            avoidable_stop=bool(
                not record.violation
                and result["low"]
                and opportunity >= 0.8
                and states[-1, 0, 0] - states[-51, 0, 0] < 2
            ),
        )
        controls = data["controls"]
        result.update(
            braking_s=(controls[:, 0] < 0).sum() * 0.04,
            hard_braking_s=(controls[:, 0] < -3).sum() * 0.04,
        )
        return result, (front, slot, closing, controls)


def high(folder):
    table = pd.read_csv(folder / "evaluation.csv")
    rows = []
    decisions = []
    events = []
    for key, g in table.groupby("instance"):
        cases = {}
        for r in g.itertuples():
            out, trace = high_parts(folder / "traces" / f"{key}_{r.arm}.npz", r)
            rows.append(
                dict(**r._asdict(), **{k: v for k, v in out.items() if k != "steps"})
            )
            cases[r.arm] = trace
        gap, front, closing, command = cases["Base"]
        for i in range(0, len(command), 5):
            label = (
                "free" if not front[i] else "closing" if closing[i] > 0 else "opening"
            )
            row = {
                "instance": key,
                "panel": r.panel,
                "step": i,
                "context": label,
                "leader": front[i],
                "gap": gap[i],
                "closing": closing[i],
                "braking": command[i, 0] < 0,
                "acceleration": command[i, 0],
                "gap_after": gap[min(len(gap) - 1, i + 5)],
            }
            for arm in ["B", "bias"]:
                a = cases[arm][-1]
                row[arm] = a[i, 0] if i < len(a) else None
                row[arm + "_gap_after"] = (
                    cases[arm][0][i + 5] if i + 5 <= len(a) else None
                )
            decisions.append(row)
        for arm in ["B", "bias"]:
            other, _, _, a = cases[arm]
            n = min(len(a), len(command))
            diff = np.flatnonzero((a[:n] != command[:n]).any(1))
            i = int(diff[0]) if len(diff) else None
            events.append(
                {
                    "instance": key,
                    "panel": r.panel,
                    "arm": arm,
                    "common": n,
                    "first": i,
                    "front": front[i] if i is not None else None,
                    "gap": gap[i] if i is not None else None,
                    "closing": closing[i] if i is not None else None,
                    "base_min_gap": gap[: n + 1].min(),
                    "after_min_gap": other[: n + 1].min(),
                }
            )
    pd.DataFrame(events).to_csv(folder / "first_difference.csv", index=False)
    choices = pd.DataFrame(decisions)
    choices.to_csv(folder / "decisions.csv.gz", index=False)
    choices["gap_band"] = pd.cut(choices.gap, [-np.inf, 2, 10, 30, np.inf])
    choices.groupby(["panel", "context", "braking", "gap_band"], observed=True).agg(
        decisions=("instance", "size"),
        roots=("instance", "nunique"),
        base=("acceleration", "mean"),
        B=("B", "mean"),
        bias=("bias", "mean"),
    ).to_csv(folder / "decision_groups.csv")
    data = pd.DataFrame(rows)
    data.to_csv(folder / "outcomes.csv.gz", index=False)
    return data


def difference_stats(z, prefix):
    return {
        prefix + k: v
        for k, v in {
            "n": len(z),
            "mean": z.mean(),
            "median": z.median(),
            "p10": z.quantile(0.1),
            "decreased": (z < 0).mean(),
        }.items()
    }


def progress(a, b, mask):
    x = a.progress_m[mask]
    y = b.progress_m[mask]
    ok = x > 5
    return dict(
        excluded=len(a) - len(x),
        **difference_stats(y - x, "meters_"),
        **difference_stats((y - x)[~ok], "nearzero_"),
        **difference_stats(100 * (y - x)[ok] / x[ok], "pct_"),
        aggregate_pct=100 * ((y[ok].sum() / x[ok].sum()) - 1) if ok.any() else None,
    )


def compare(data, arms, folder):
    pairs = []
    cost = []
    risks = []
    changes = []
    assert not data.duplicated(["instance", "arm"]).any()
    data["terminal"] = np.select(
        [
            data.collision & data.offroad,
            data.collision,
            data.offroad,
            data.legal_exit,
            data.truncated,
        ],
        ["both", "collision", "offroad", "legal_exit", "truncated"],
        "complete",
    )
    data["seconds_observed"] = data.steps * 0.04
    data["extended"] = data.violation | data.end_risk
    assert data.violation.equals(data.collision | data.offroad)
    assert set(data.arm) == set(arms)
    stats = {
        "roots": ("instance", "size"),
        "violations": ("violation", "sum"),
        "collisions": ("collision", "sum"),
        "offroad": ("offroad", "sum"),
        "low_speed": ("low", "sum"),
        "clear_opportunities": ("clear", "sum"),
        "stall": ("stall", "sum"),
        "observed_s": ("seconds_observed", "mean"),
        "progress_m": ("progress_m", "mean"),
        "end_risk": ("end_risk", "sum"),
        "missing": ("missing", "sum"),
        "extended": ("extended", "sum"),
        "rear_contact_visible": ("rear_contact_visible", "sum"),
        "rear_contact_brake": ("rear_contact_brake", "sum"),
    }
    for name, agg in [
        ("avoidable_stop", "sum"),
        ("seconds", "sum"),
        ("decisions", "sum"),
        ("braking_s", "mean"),
        ("hard_braking_s", "mean"),
    ]:
        if name in data:
            stats[name] = (name, agg)
    data.groupby(["panel", "arm"]).agg(**stats).to_csv(folder / "arm_summary.csv")
    for group in ["terminal", "context", "sector"]:
        data.groupby(["panel", "arm", group]).agg(
            roots=("instance", "size"),
            seconds=("seconds_observed", "mean"),
            progress=("progress_m", "mean"),
            low=("low", "sum"),
            clear=("clear", "sum"),
            stall=("stall", "sum"),
            end_risk=("end_risk", "sum"),
            missing=("missing", "sum"),
        ).to_csv(folder / f"{group}.csv")
    for panel, group in data.groupby("panel"):
        by = {
            arm: group[group.arm == arm].set_index("instance").sort_index()
            for arm in arms
        }
        base = by["Base"]
        for a in by.values():
            assert a.index.equals(base.index) and a.stream.equals(base.stream)
        allsafe = np.logical_and.reduce(
            [
                (~x.violation & ~x.truncated & (x.steps == base.steps)).to_numpy()
                for x in by.values()
            ]
        )
        for before, after in combinations(arms, 2):
            a, b = by[before], by[after]
            key = {"panel": panel, "before": before, "after": after}
            safe = ~a.violation & ~b.violation
            common_clear = a.clear & b.clear & safe
            row = dict(
                **key,
                n=len(a),
                both_safe=safe.sum(),
                both_fail=(a.violation & b.violation).sum(),
                collision_to_exit=(
                    a.collision & ~a.offroad & b.offroad & ~b.collision
                ).sum(),
                exit_to_collision=(
                    ~a.collision & a.offroad & ~b.offroad & b.collision
                ).sum(),
                clear_pairs=common_clear.sum(),
                clear_before_stalls=a.stall[common_clear].sum(),
                clear_after_stalls=b.stall[common_clear].sum(),
            )
            endpoints = ["violation", "collision", "offroad", "extended", "stall"]
            if "avoidable_stop" in data:
                endpoints.append("avoidable_stop")
            for outcome in endpoints:
                s = binary_summary(a[outcome], b[outcome])
                row.update(
                    {
                        outcome + "_" + k: s[k]
                        for k in ("added", "repaired", "before", "after")
                    }
                )
                for col, v in zip(
                    ["delta", "lower", "upper"],
                    [s["difference_after_minus_before"], *s["confidence_interval"]],
                    strict=True,
                ):
                    row[outcome + "_" + col] = 100 * v

            def lo(x):
                return x.extended & ~x.missing

            def hi(x):
                return x.extended | x.missing

            row.update(
                worst_pp=100 * (hi(b).mean() - lo(a).mean()),
                best_pp=100 * (lo(b).mean() - hi(a).mean()),
            )
            row["component_increase"] = (
                row["collision_delta"] > 0 or row["offroad_delta"] > 0
            )
            row["safety_pause"] = row["component_increase"] or (
                panel == "natural" and row["violation_delta"] > 0
            )
            pairs.append(row)
            for label, mask in [
                ("both", safe & (a.steps == b.steps) & ~a.truncated & ~b.truncated),
                ("all", allsafe),
            ]:
                cost.append(dict(**key, intersection=label, **progress(a, b, mask)))
            for label, mask in [
                ("removed", a.violation & ~b.violation),
                ("added", b.violation & ~a.violation),
                ("both_safe", safe),
            ]:
                for x, arm in [(a, before), (b, after)]:
                    risks.append(
                        dict(
                            **key,
                            arm=arm,
                            subset=label,
                            n=mask.sum(),
                            risk=x.end_risk[mask].sum(),
                            missing=x.missing[mask].sum(),
                        )
                    )
            for i in a.index[(a.collision != b.collision) | (a.offroad != b.offroad)]:
                changes.append(
                    dict(
                        **key,
                        instance=i,
                        original=a.at[i, "terminal"],
                        new=b.at[i, "terminal"],
                        sector=b.at[i, "sector"],
                    )
                )
    for name, records in [
        ("pairs", pairs),
        ("progress", cost),
        ("risk", risks),
        ("changes", changes),
    ]:
        pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False)
    if "Full" in arms:
        frame = pd.DataFrame(pairs)
        family = []
        for order, reference in enumerate(["Raw-Tail-BC", "Action-Only"], 1):
            row = frame.query(
                "panel=='tail' and before==@reference and after=='Full'"
            ).iloc[0]
            formal = (
                order == 1
            )  # The frozen development decision did not power a second test.
            family.append(
                {
                    "order": order,
                    "reference": reference,
                    "formal": formal,
                    "delta_pp": row.violation_delta,
                    "lower": row.violation_lower,
                    "upper": row.violation_upper,
                    "superior": (row.violation_upper < 0 if formal else None),
                }
            )
        pd.DataFrame(family).to_csv(folder / "family.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "highD":
        dest = TABLES.parent / "highD/safety/bias"
        compare(high(dest), ["Base", "bias", "B"], dest)
    else:
        dest = TABLES.parent / "exiD/carl/imitation/independent"
        compare(
            pd.read_csv(dest / "outcomes.csv.gz"),
            ["Base", "Natural-Keep-Only", "Raw-Tail-BC", "Action-Only", "Full"],
            dest,
        )
