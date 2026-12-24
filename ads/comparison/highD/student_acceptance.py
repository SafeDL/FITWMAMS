"""Check the independent safety endpoints without reopening model selection."""

import numpy as np
import pandas as pd

from ads.common.instances import file_hash
from ads.comparison.highD.brake_trial import BATCH, RATE, STEPS
from ads.comparison.highD.braking import FIT, SEED
from ads.comparison.highD.early_evaluation import IDENTITY, progress_summary, validate
from ads.comparison.highD.student_panel import ALPHA, DEST, OUT, PLAN, SEAL, checked
from ads.diffusion_planner.repair_cohorts import read, verify
from ads.failure_search.paired_statistics import binary_summary

RESULT = OUT / "outcomes.csv"
RECEIPT = OUT / "execution.json"
PAIRS = (("base", "A"), ("base", "B"), ("base", "C"), ("A", "C"), ("B", "C"))
METRICS = ("violation", "collision", "offroad")


def verify_updates(weights):
    coefficients = {"A": 0.0, "B": 1.0, "C": 1.0}
    initial = verify(read(FIT / "conservative_training.json")["candidate"])
    logs = pd.read_csv(DEST / "training.csv")
    preflight = pd.read_csv(DEST / "preflight.csv")
    anchors = pd.read_csv(DEST / "replays.csv").query("accepted").reset_index(drop=True)
    if (
        not anchors.root.is_unique
        or not anchors.root.equals(preflight.root)
        or (preflight.request_gradient > 0).sum() < BATCH
        or not anchors.replays.eq(2).all()
        or not anchors.aligned.eq(True).all()
        or not anchors.progress_m.gt(0).all()
        or not anchors.frame.gt(0).all()
        or set(logs.arm) != set(coefficients)
        or weights.coefficient.to_dict() != coefficients
        or not weights.source.eq(file_hash(initial)).all()
        or not weights.rate.eq(RATE).all()
        or not weights.optimizer.eq("Adam").all()
        or not weights.steps.eq(STEPS).all()
        or not weights.batch.eq(BATCH).all()
        or not weights.seed.eq(SEED).all()
    ):
        raise ValueError("Student replay, preflight or matched update settings differ")
    rng = np.random.default_rng(SEED)
    schedule = np.concatenate(
        [rng.choice(len(anchors), BATCH, replace=False) for _ in range(STEPS)]
    )
    for arm, group in logs.groupby("arm"):
        np.testing.assert_array_equal(
            group.step, np.repeat(np.arange(1, STEPS + 1), BATCH)
        )
        np.testing.assert_array_equal(group.position, np.tile(np.arange(BATCH), STEPS))
        np.testing.assert_array_equal(group.anchor, schedule)
        np.testing.assert_array_equal(group.root, anchors.iloc[schedule].root)
        np.testing.assert_allclose(
            group.base, anchors.iloc[schedule].executed, atol=1e-5
        )
        if (
            arm == "A"
            and not group[["keep", "update_norm", "prediction_gradient"]]
            .eq(0)
            .all()
            .all()
        ):
            raise ValueError("Zero-weight update drift")


def decision(rows):
    result = []
    for arm in "BC":
        subset = rows[(rows.before_arm == "base") & (rows.after_arm == arm)]
        table = subset.set_index(["panel", "metric"], verify_integrity=True)
        if set(table.index) != {(p, k) for p in ("tail", "natural") for k in METRICS}:
            raise ValueError("Both independent panels and all safety metrics required")
        tail = table.loc[("tail", "violation")]
        if tail.alpha != ALPHA or subset.primary.sum() != 1 or not tail.primary:
            raise ValueError("Wrong primary family")
        flags = {
            "tail_superior": tail.high_pp < 0,
            "natural_count": table.loc[("natural", "violation"), "delta_pp"] <= 0,
            "collision_count": table.xs("collision", level="metric").delta_pp.max()
            <= 0,
            "offroad_count": table.xs("offroad", level="metric").delta_pp.max() <= 0,
        }
        result.append({"arm": arm, **flags, "safety_passed": all(flags.values())})
    return pd.DataFrame(result)


def summary(outcomes):
    rows = []
    outcomes = outcomes.assign(violation=outcomes.collision | outcomes.offroad)
    if not np.isfinite(outcomes.progress_m).all():
        raise ValueError("Missing progress")
    for panel, group in outcomes.groupby("panel"):
        arms = {
            arm: table.set_index(IDENTITY, verify_integrity=True).sort_index()
            for arm, table in group.groupby("arm")
        }
        for first, second in PAIRS:
            a, c = arms[first], arms[second]
            if not a.index.equals(c.index):
                raise ValueError(
                    "Mismatched exogenous draw, instance, root or policy randomness"
                )
            progress = progress_summary(a, c)
            for metric in METRICS:
                primary = (
                    panel == "tail"
                    and first == "base"
                    and second in {"B", "C"}
                    and metric == "violation"
                )
                alpha = ALPHA if primary else 0.05
                result = binary_summary(a[metric], c[metric], alpha=alpha)
                low, high = result["confidence_interval"]
                p = result["mcnemar_exact_two_sided_p"]
                rows.append(
                    {
                        "panel": panel,
                        "before_arm": first,
                        "after_arm": second,
                        "metric": metric,
                        "primary": primary,
                        "alpha": alpha,
                        "pairs": len(a),
                        "before": result["before"],
                        "after": result["after"],
                        "removed": result["repaired"],
                        "added": result["added"],
                        "delta_pp": 100 * result["difference_after_minus_before"],
                        "low_pp": 100 * low,
                        "high_pp": 100 * high,
                        "p": p,
                        "primary_adjusted_p": min(1, 2 * p) if primary else None,
                        **progress,
                        "added_flag_only": int(
                            (
                                ~a.collision & c.collision & c.contact.eq("flag_only")
                            ).sum()
                        )
                        if metric == "collision"
                        else None,
                        "removed_flag_only": int(
                            (
                                a.collision & ~c.collision & a.contact.eq("flag_only")
                            ).sum()
                        )
                        if metric == "collision"
                        else None,
                    }
                )
    return pd.DataFrame(rows)


def main():
    table = checked()
    verify_updates(
        pd.read_csv(OUT.parent / "weights.csv").set_index("arm", verify_integrity=True)
    )
    receipt = read(RECEIPT)
    if (
        file_hash(RECEIPT)
        != "eee4a09b0e8c08d78fe8c686d5f22a21afc8087336df750505ba62055286dbf5"
        or receipt["seal"] != file_hash(SEAL)
        or receipt["arms"] != read(PLAN)["arms"]
    ):
        raise ValueError("Different independent execution protocol")
    outcomes = pd.read_csv(RESULT)
    validate(outcomes, table, receipt["arms"])
    rows = summary(outcomes)
    status = decision(rows)
    status["protocol_sha256"] = file_hash(PLAN)
    status["outcomes_sha256"] = file_hash(RESULT)
    pd.testing.assert_frame_equal(
        rows,
        pd.read_csv(OUT / "paired.csv", float_precision="round_trip"),
        check_exact=True,
    )
    # The archived deployment decision belongs to the original protocol.
    evidence = status.drop(columns="safety_passed")
    pd.testing.assert_frame_equal(
        evidence, pd.read_csv(OUT / "decision.csv")[evidence.columns], check_exact=True
    )
    print(rows.query("metric == 'violation'").to_string(index=False))
    print(
        status.drop(columns=["protocol_sha256", "outcomes_sha256"]).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
