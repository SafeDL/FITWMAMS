"""Manuscript tables with explicit boundaries between mechanism and application panels."""

import pandas as pd

from ads.comparison.protocol import TABLES


def joint_response():
    joint = pd.read_csv(TABLES / "joint_response.csv")
    original = pd.read_csv(TABLES / "mechanism_totals.csv").query(
        "mode=='Emp' and arm=='Base'"
    )
    admissions = pd.read_csv(TABLES / "generated_denominators.csv").query(
        "batch=='mechanism'"
    )
    source = pd.read_csv(TABLES / "source_denominators.csv")
    costs = pd.read_csv(TABLES / "four_domain_equal_budget.csv").query(
        "arm=='adaptive'"
    )
    results = []
    for r in joint.itertuples():
        d, a = r.domain, r.ads
        proposal = admissions[admissions.domain == d].iloc[0]
        population = source[source.domain == d].iloc[0]
        evidence = original.query("domain==@d and ads==@a").iloc[0]
        search = costs.query("dataset==@d and ads==@a")
        response = TABLES.parents[1] / "hierarchical_world_model" / d / "response"
        if d == "rounD":
            response = response / "exit_replay"
        fact = (
            pd.read_csv(response / "factual.csv")
            .query("mode=='Emp' and script==0")
            .iloc[0]
        )
        assert (
            r.n == proposal.roots == evidence.n == 1024
            and search.budget_unit.nunique() == 1
        )
        results.append(
            {
                "domain": d,
                "ads": a,
                "source": population.source,
                "source_tail": population["tail"],
                "retained": population.tail_retained,
                "factual_n": fact.windows,
                "emp_ade_m": fact.ade,
                "mechanism_attempts": proposal.attempts,
                "admitted": r.n,
                "emp_F": r.emp_f,
                "det_F": r.det_f,
                "incomparable": r.incomparable,
                "emp_only": r.emp_only,
                "det_only": r.det_only,
                "legacy_emp_eligible": evidence.eligible,
                "legacy_emp_Q": evidence.verified,
                "common_failure": r.both,
                "emp_rule": r.emp_rule,
                "separate": r.separate,
                "D": r.common,
                "different_first": r.different_first,
                "undetermined": r.no_rule + r.no_shared,
                "diagnosis_steps": r.steps,
                "adaptive_history_unit": search.budget_unit.iloc[0],
                "adaptive_history_min": search.matched_budget.min(),
                "adaptive_history_max": search.matched_budget.max(),
            }
        )
    return pd.DataFrame(results)


# Fix the policy once for both priors, as in the independent study design.
CANDIDATES = {
    ("highD", "carl"): ("Official", "carl_adaptive_matched_tail"),
    ("highD", "diffusion_planner"): ("base", "B"),
    ("exiD", "carl"): ("Base", "Pure-Weight Tail-Repaired"),
    ("rounD", "flow_planner"): ("Official", "Tail-Repaired"),
    ("inD", "vector_planner"): ("Base", "Pure-Weight Tail-Repaired"),
}
METRICS = ("violation", "collision", "offroad")


def application():
    frozen = pd.read_csv(TABLES / "safety_table.csv")
    frozen = frozen.loc[
        frozen.deployment.eq("pure_weight") & frozen.scope.eq("independent_generated")
    ].set_index(
        ["dataset", "ads", "candidate", "panel", "reference"], verify_integrity=True
    )

    student = pd.read_csv(TABLES / "braking_safety.csv")
    student = (
        student.loc[student.scope.eq("independent") & student.subset.eq("conservative")]
        .set_index(
            ["after_arm", "panel", "before_arm", "metric"], verify_integrity=True
        )
        .sort_index()
    )

    rows = []
    for (dataset, ads), (base, policy) in CANDIDATES.items():
        for prior in ("tail", "natural"):
            panel = prior + "_generated"
            row = {
                "dataset": dataset,
                "ads": ads,
                "panel": panel,
                "candidate": policy,
                "deployment": "pure_weight",
                "reference": base,
            }
            if (dataset, ads) == ("highD", "diffusion_planner"):
                group = student.loc[(policy, prior, base)]
                if (
                    set(group.index) != set(METRICS)
                    or not group.accepted_vs_base.eq(True).all()
                ):
                    raise ValueError("Incomplete or unaccepted student comparison")
                v = group.loc["violation"]
                row.update(
                    source="braking_safety.csv",
                    subset=v.subset,
                    n=v.pairs,
                    common_safe=v.common_safe,
                    progress_delta_m=v.progress_delta_m,
                )
                if not group.pairs.eq(3072).all():
                    raise ValueError("Student evaluation must use its own test sets")
                for metric in METRICS:
                    m = group.loc[metric]
                    for field in (
                        "before",
                        "after",
                        "removed",
                        "added",
                        "delta_pp",
                        "low_pp",
                        "high_pp",
                        "p",
                        "alpha",
                    ):
                        row[f"{metric}_{field}"] = m[field]
            else:
                key = (dataset, ads, policy, panel)
                ref = frozen.loc[(*key, base)]
                if ref.n != 5000:
                    raise ValueError(f"Unexpected test size for {key}")
                row.update(
                    source="safety_table.csv",
                    subset=ref.training_subset,
                    n=int(ref.n),
                    common_safe=int(ref.common_safe),
                    progress_delta_m=ref.progress_change_m,
                )
                for metric in METRICS:
                    src = "collision_or_offroad" if metric == "violation" else metric
                    for dest, field in (
                        ("before", "before"),
                        ("after", "after"),
                        ("removed", "eliminated"),
                        ("added", "added"),
                        ("delta_pp", "difference_pp"),
                        ("low_pp", "ci95_low_pp"),
                        ("high_pp", "ci95_high_pp"),
                        ("p", "mcnemar_exact_two_sided_p"),
                    ):
                        row[f"{metric}_{dest}"] = ref[f"{src}_{field}"]
                    row[f"{metric}_alpha"] = 0.05

                if dataset != "highD":
                    keep = frozen.loc[(*key, "Natural-Keep-Only")]
                    if (
                        keep.n != ref.n
                        or keep.collision_or_offroad_after != row["violation_after"]
                        or keep.collision_after != row["collision_after"]
                        or keep.offroad_after != row["offroad_after"]
                    ):
                        raise ValueError(f"Unmatched retention comparison for {key}")
                    row.update(
                        keep_before=keep.collision_or_offroad_before,
                        keep_removed=keep.collision_or_offroad_eliminated,
                        keep_added=keep.collision_or_offroad_added,
                        keep_collision_before=keep.collision_before,
                        keep_offroad_before=keep.offroad_before,
                        vs_keep_delta_pp=keep.collision_or_offroad_difference_pp,
                        vs_keep_low95_pp=keep.collision_or_offroad_ci95_low_pp,
                        vs_keep_high95_pp=keep.collision_or_offroad_ci95_high_pp,
                    )
            rows.append(row)
    data = pd.DataFrame(rows)
    for metric in METRICS:
        values = data.filter(regex=f"^{metric}_")
        values.columns = values.columns.str.removeprefix(metric + "_")
        delta = values.added - values.removed
        if (
            values.isna().any().any()
            or not (values.after - values.before).eq(delta).all()
            or not (values.low_pp <= values.delta_pp).all()
            or not (values.delta_pp <= values.high_pp).all()
            or not (100 * delta / data.n - values.delta_pp).abs().lt(1e-7).all()
        ):
            raise ValueError(f"Inconsistent paired {metric} results")
    keep = data[data.dataset.ne("highD")]
    if (
        not (keep.keep_before - keep.keep_removed + keep.keep_added)
        .eq(keep.violation_after)
        .all()
    ):
        raise ValueError("Retention comparison has inconsistent paired counts")
    if (
        not (data.n - data.violation_before - data.violation_added)
        .eq(data.common_safe)
        .all()
    ):
        raise ValueError("Common-safe denominator mismatch")
    return data


if __name__ == "__main__":
    application().to_csv(
        TABLES / "application.csv", index=False, na_rep="NA", float_format="%.10g"
    )
    joint_response().to_csv(TABLES / "joint_summary.csv", index=False, na_rep="NA")
