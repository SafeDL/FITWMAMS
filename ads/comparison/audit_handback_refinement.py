"""从封存尝试逐例核对粗网格、精炼、撤除和全程教师互补性。"""

import pandas as pd

from ads.common.handback import COUNTS, MODES, Intervention, withdraw
from ads.comparison import submission_audit as frozen
from ads.comparison.audit_safety_transitions import check, save


def complement(finite, full):
    assert finite.index.equals(full.index) and finite.index.is_unique
    return {
        "both": int((finite & full).sum()),
        "finite_only": int((finite & ~full).sum()),
        "full_only": int((~finite & full).sum()),
        "neither": int((~finite & ~full).sum()),
        "full_failed": int((~full).sum()),
        "discordant": int((finite != full).sum()),
    }


def audit_one(path, choice):
    attempts = frozen._read(path / "attempts.csv.gz")
    records = {
        Intervention(r.start, r.count, r.mode, r.strength): r
        for r in attempts.itertuples()
    }
    assert len(records) == len(attempts)
    ok = [r for r in records.values() if r.qualified and r.count > 0]
    coarse = min(r.count for r in ok if r.phase == "coarse" and r.count in COUNTS)
    best = min(
        ok, key=lambda r: (r.count, r.energy, r.start, MODES.index(r.mode), r.strength)
    )
    assert all(
        getattr(choice, k) == getattr(best, k)
        for k in ("count", "start", "mode", "strength", "digest")
    )
    frozen._check(choice.energy, best.energy)
    spec = Intervention(best.start, best.count, best.mode, best.strength)
    row = {
        "instance_id": choice.instance_id,
        "coarse": coarse,
        "refined": best.count,
        "phase": best.phase,
        "saved": coarse - best.count,
        "shortened": coarse > best.count,
        "strength": best.strength,
    }
    tests = dict(withdraw(spec))
    for name in ("first", "last", "amplitude"):
        passed = False
        if name in tests:
            passed = records[tests[name]].qualified
            assert passed == getattr(choice, "safe_without_" + name)
        elif name == "amplitude":
            assert best.strength == 0.25 and pd.isna(choice.safe_without_amplitude)
        row[name + "_tested"] = name in tests
        row[name + "_passed"] = passed
    return row


def main():
    cases, flags = [], []
    design = frozen._json(frozen.QUOTA / "quota_design.json")
    for group, (domain, planner) in frozen.GROUPS.items():
        root = frozen.ADS / domain / planner / "closed_loop"
        audit = frozen._handback(group, root, frozen._limits(design, domain))
        path = root / "supply"
        choices = frozen._read(path / "choices.csv.gz")
        pairs = choices.pivot(index="instance_id", columns="arm", values="found")
        assert len(pairs) == audit["qualified_pool"]
        flags.append(pairs.assign(group=group))
        for choice in choices[choices.arm.eq("minimal") & choices.found].itertuples():
            cases.append(
                dict(
                    group=group,
                    **audit_one(path / "cases" / choice.instance_id, choice),
                )
            )
    frame = pd.DataFrame(cases)
    table = pd.concat(flags).set_index("group", append=True)
    comp = []
    for group in [*frozen.GROUPS, "pooled"]:
        part = table if group == "pooled" else table.xs(group, level="group")
        comp.append(
            dict(group=group, Q=len(part), **complement(part.minimal, part.full))
        )
    stats = []
    for group in [*frozen.GROUPS, "pooled"]:
        s = frame if group == "pooled" else frame[frame.group == group]
        stats.append(
            dict(
                group=group,
                H=len(s),
                shortened_pct=100 * s.shortened.mean(),
                untested_min_strength=s.strength.eq(0.25).sum(),
                **{
                    k: s[k].sum()
                    for k in s
                    if k in ("coarse", "refined", "saved", "shortened")
                    or k.endswith(("_passed", "_tested"))
                },
            )
        )
    r, c = stats[-1], comp[-1]
    checks = {
        "H": check(len(frame), 4424),
        "Q": check(len(table), 4869),
        "shortened": check(int(r["shortened"]), 1201),
        "percent": check(round(float(r["shortened_pct"]), 2), 27.15),
        "per_group": check(
            [int(v["shortened"]) for v in stats[:-1]], [132, 524, 148, 264, 133]
        ),
        "saved": check(int(r["saved"]), 1699),
        "minimum_untested": check(int(r["untested_min_strength"]), 176),
        "complement": check(
            [c[k] for k in ("both", "finite_only", "full_only", "neither")],
            [3916, 508, 242, 203],
        ),
        "full_failed": check(c["full_failed"], 711),
        "discordant": check(c["discordant"], 750),
        "rounD_full_only": check(comp[3]["full_only"], 161),
        "inD_failed_rescued": check(
            [comp[4]["full_failed"], comp[4]["finite_only"]], [505, 321]
        ),
    }
    for name, n in [("first", 2067), ("last", 2067), ("amplitude", 4248)]:
        checks[name] = check(
            [int(r[name + "_tested"]), int(r[name + "_passed"])], [n, 0]
        )
    save(
        frozen.OUTPUT / "handback_refinement_audit",
        {"cases": frame, "refinement": stats, "complement": comp},
        checks,
        groups=list(frozen.GROUPS),
        source="supply/choices.csv.gz + cases/*/attempts.csv.gz",
        rule="粗网格取 phase=coarse 的最短非零通过解。撤除按最终解查全尝试表，含复用记录。passed 仅在 tested 为真时计入。",
    )


if __name__ == "__main__":
    main()
