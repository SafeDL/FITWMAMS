"""Pre-specified development screen and paired independent-round estimates."""

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

from ads.comparison.protocol import TABLES

OUTPUTS = ("failure_distinct", "witnessed_distinct", "witnessed_cover_1m")
DOMAINS = ("exiD", "rounD")
SCREEN = ("adaptive", "fresh", "half", "fitted")
FORMAL = ("full", "natural_gap", "fresh", "highest_risk")
ALPHA = 0.05 / 5


def compare_counts(candidate, reference):
    a, b = np.asarray(candidate), np.asarray(reference)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or len(a) == 0
        or any(x.dtype.kind not in "iu" or (x < 0).any() for x in (a, b))
    ):
        raise ValueError("Expected paired nonnegative integer counts")
    delta = a.astype(np.int64) - b.astype(np.int64)
    wins = int((delta > 0).sum())
    bound = binomtest(wins, len(delta)).proportion_ci(0.95, method="exact")
    return {
        "rounds": len(delta),
        "wins": wins,
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "p_greater": float(binom.sf(wins - 1, len(delta), 0.5)),
        "win_low": bound.low,
        "win_high": bound.high,
        "median_difference": float(np.median(delta)),
        "total_difference": int(delta.sum()),
        "candidate_total": int(a.sum()),
        "reference_total": int(b.sum()),
    }


def paired_arms(table, arms, rounds):
    if set(table.arm) != set(arms) or not table.budget.eq(450000).all():
        raise ValueError("Arm set or billed steps differ")
    grouped = {}
    for arm in arms:
        x = (
            table[table.arm.eq(arm)]
            .set_index("run", verify_integrity=True)
            .sort_index()
        )
        if x.index.tolist() != list(range(rounds)) or x.stream.nunique() != rounds:
            raise ValueError("Missing or repeated campaign")
        grouped[arm] = x
    if any(not x.stream.equals(grouped[arms[0]].stream) for x in grouped.values()):
        raise ValueError("Paired arms must use the same round identifiers")
    return grouped


def screen(table):
    if set(table.domain) != set(DOMAINS) or not table.stage.eq("screen").all():
        raise ValueError("Use the two complete screening domains only")
    output = []
    for domain in DOMAINS:
        data = paired_arms(table[table.domain.eq(domain)], SCREEN, 3)
        for arm in ("half", "fitted"):
            for ref in ("fresh", "adaptive", "half"):
                if arm == ref:
                    continue
                a, b = data[arm], data[ref]
                if (a.admitted <= 0).any() or (b.admitted <= 0).any():
                    raise ValueError("Empty arm cannot pass the screen")
                # Require a favorable median and total. Noninferiority tolerance is zero.
                for metric in (*OUTPUTS, "failure_roots", "valid_fraction"):
                    if metric == "valid_fraction":
                        x, y = 1 - a.invalid / a.admitted, 1 - b.invalid / b.admitted
                    else:
                        x, y = a[metric], b[metric]
                    delta = x - y
                    strict = (
                        ref == "fresh"
                        and metric in OUTPUTS
                        or ref == "adaptive"
                        and metric == "failure_roots"
                        or ref == "half"
                        and metric == "failure_distinct"
                    )
                    required = ref != "fresh" or metric in OUTPUTS
                    passed = (
                        (delta.median() > 0 and delta.sum() > 0)
                        if strict
                        else (delta.median() >= 0 and delta.sum() >= 0)
                    )
                    output.append(
                        {
                            "domain": domain,
                            "candidate": arm,
                            "reference": ref,
                            "metric": metric,
                            "strict": strict,
                            "required": required,
                            "median": delta.median(),
                            "sum": delta.sum(),
                            **{f"delta_{i}": d for i, d in delta.items()},
                            "passes": passed,
                        }
                    )
    result = pd.DataFrame(output)
    eligible = result[result.required].groupby("candidate").passes.all()
    choice = next((key for key in ("fitted", "half") if eligible[key]), "adaptive")
    return choice, result


def formal_counts(table, rounds):
    """One row per independent paired round, retaining ties and zero denominators."""
    if rounds not in (3, 14, 20):
        raise ValueError("Unexpected registered round count")
    data = paired_arms(table, FORMAL, rounds)
    rows, totals = [], []
    a = data["full"].failure_distinct
    for ref in FORMAL[1:]:
        b = data[ref].failure_distinct
        totals.append({"reference": ref, **compare_counts(a, b)})
        for i in a.index:
            rows.append(
                {
                    "reference": ref,
                    "run": i,
                    "full": a[i],
                    "comparator": b[i],
                    "difference": a[i] - b[i],
                    "relative": (a[i] - b[i]) / b[i] if b[i] else np.nan,
                }
            )
    joint = max(row["p_greater"] for row in totals)
    return pd.DataFrame(rows), pd.DataFrame(totals).assign(
        joint_p=joint, passes=rounds >= 14 and joint <= ALPHA
    )


if __name__ == "__main__":
    costs = pd.read_csv(TABLES / "discovery_cost.csv")
    choice, result = screen(costs[costs.stage.eq("screen")])
    result.assign(selected=choice).to_csv(
        TABLES / "discovery_selection.csv", index=False
    )
    print(choice)
