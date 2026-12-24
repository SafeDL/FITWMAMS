"""Paired development yield and stress regression. No independent outcomes are used."""

import numpy as np
import pandas as pd

from ads.comparison.highD.challenge_evidence import paired_effect
from ads.comparison.highD.challenge_repair import DEPLOYMENTS, FOLDER
from ads.comparison.route_challenge import (
    ADS,
    BLOCK,
    CURVED,
    disjoint,
    frozen_selection,
)
from ads.comparison.route_execution import ARMS, cutoff_panels
from ads.failure_search.control_margin import ACTIONS
from process_dataset.comparison.refit_evt import challenge_levels

OUTPUT = ADS / "dataset_comparison"


def checked(path, ids):
    data = pd.read_csv(path).set_index("instance", verify_integrity=True)
    if (
        set(data.index) != set(ids)
        or data.policy.isna().any()
        or data.policy.nunique() != 1
        or not data.violation.eq(data.collision | data.offroad).all()
        or not np.isfinite(data.progress_m).all()
    ):
        raise ValueError(f"Changed roster, model or results in {path}")
    return data


def curved_outcomes(domain):
    folder = ADS / domain / "challenge"
    pool = pd.read_csv(folder / "selection.csv", float_precision="round_trip")
    disjoint(domain, pool)
    selected, previous = cutoff_panels(domain, pool)
    ids = set(selected.instance) | set(previous.instance)
    base = checked(folder / "execution.csv", ids)
    if domain in {"exiD", "inD"} and (
        base.verified & ~(base.reproduced & base.violation & base.clean)
    ).any():
        raise ValueError("Invalid verified failure")
    after = checked(folder / "repaired.csv", ids)
    keep = checked(folder / "keep.csv", ids)
    return pool, previous, base, after, keep


def curved(domain):
    pool, _, base, after, keep = curved_outcomes(domain)
    output = {}
    for arm in ARMS:
        chosen = pool[pool[arm]].sort_values("block")
        rows = chosen.join(base, on="instance", validate="one_to_one").set_index(
            "block", verify_integrity=True
        )
        if arm != "reserve":
            rows["fallback"] = False
        output[arm] = rows
    active = pool.loc[pool[list(ARMS)].any(axis=1), "instance"]
    return output, after.loc[active], keep.loc[active]


def straight(model):
    panel = pd.read_csv(FOLDER / "selection.csv")
    base = checked(FOLDER / f"{model}.csv", panel.instance.unique())
    evidence = pd.read_csv(FOLDER / f"{model}_checks.csv")
    responses = pd.read_csv(FOLDER / "response_checks.csv").groupby("instance").steps.sum()
    output = {}
    for arm in ARMS:
        group = panel[panel.arm.eq(arm)].sort_values("block")
        rows = group.join(base, on="instance", validate="one_to_one").set_index(
            "block", verify_integrity=True
        )
        details = evidence[evidence.arm.eq(arm)]
        failures = rows[rows.violation].instance
        if set(failures) != set(details.instance) or not failures.isin(responses.index).all():
            raise ValueError("Missing highD failure checks")
        rows["verified"] = rows.instance.isin(details[details.strict].instance)
        rows["witness_steps"] = rows.instance.map(responses).where(rows.violation, 0)
        output[arm] = rows
    chosen = output["reserve"].set_index("instance")
    after = checked(FOLDER / f"{model}_deployment.csv", chosen.index)
    if not chosen.policy_stream_id.equals(after.loc[chosen.index].policy_stream_id):
        raise ValueError("Random streams differ between highD stress arms")
    return output, after, None


def observed_losses(before, after):
    """Report observed losses on the development panel. Absence of losses cannot establish noninferiority."""
    metrics = (
        "verified",
        "verified_collisions",
        "verified_offroad",
        "verified_per_10k_execution_steps",
        "net_removed",
    )
    return "|".join(key for key in metrics if after[key] < before[key])


def screening_regression(domain):
    """Isolate the operational impact of changing z100 with exactly the same admitted candidates."""
    pool, previous, base, repaired, keep = curved_outcomes(domain)
    levels = challenge_levels(domain)
    np.testing.assert_array_equal(pool.risk_cutoff, pool.site.map(levels).fillna(levels[-1]))
    previous = previous.set_index("block", verify_integrity=True)
    current = pool[pool.reserve].set_index("block", verify_integrity=True).sort_index()
    if not previous.index.equals(current.index):
        raise ValueError("Missing paired block")
    rows = []
    for label, selected in [("previous", previous), ("selected", current)]:
        target = base.loc[selected.instance]
        after = repaired.loc[selected.instance]
        steps = target.physics_steps.sum() + target.witness_steps.sum()
        rows.append(
            dict(
                dataset=domain,
                cutoff=label,
                blocks=len(selected),
                changed=(previous.instance != current.instance).sum(),
                fallback=selected.fallback.sum(),
                base=target.violation.sum(),
                verified=target.verified.sum(),
                verified_collisions=(target.verified & target.collision).sum(),
                verified_offroad=(target.verified & target.offroad).sum(),
                execution_steps=steps,
                verified_per_10k_execution_steps=10000 * target.verified.sum() / steps,
                keep=keep.loc[selected.instance].violation.sum(),
                repaired=after.violation.sum(),
                removed=(target.violation & ~after.violation).sum(),
                added=(~target.violation & after.violation).sum(),
                net_removed=target.violation.sum() - after.violation.sum(),
            )
        )
    rows[1].update(
        paired_effect(
            base.loc[previous.instance].verified.to_numpy(), base.loc[current.instance].verified.to_numpy()
        )
    )
    rows[1]["observed_losses"] = observed_losses(*rows)
    return rows


def collect(domain, model):
    straight_road = domain == "highD"
    groups, after, keep = straight(model) if straight_road else curved(domain)
    summary, contrasts = [], []
    chosen = groups["reserve"]
    for arm, rows in groups.items():
        if (
            not rows.index.equals(pd.RangeIndex(len(chosen)))
            or not rows.root.is_unique
            or not rows.exogenous.is_unique
            or (rows.verified & ~rows.violation).any()
        ):
            raise ValueError("Each arm needs one new root per block")
        # Only exiD and inD expose replayed successes before the direction checks.
        replayed = rows.get("reproduced")
        steps = int(rows.physics_steps.sum() + rows.witness_steps.sum())
        summary.append(
            dict(
                dataset=domain,
                ads=model,
                arm=arm,
                blocks=len(rows),
                block_size=32 if straight_road else BLOCK,
                fallback=rows.fallback.sum(),
                collision=rows.collision.sum(),
                offroad=rows.offroad.sum(),
                violations=rows.violation.sum(),
                verified=rows.verified.sum(),
                base_steps=rows.physics_steps.sum(),
                response_steps=int(rows.witness_steps.sum()),
                verified_per_10k_execution_steps=10000 * rows.verified.sum() / steps,
                reproduced=None if replayed is None else replayed.sum(),
                collision_reproduced=None if replayed is None else (replayed & rows.collision).sum(),
                collision_verified=(rows.verified & rows.collision).sum(),
                violation_pct=100 * rows.violation.mean(),
                verified_pct=100 * rows.verified.mean(),
            )
        )
        if arm != "reserve":
            keys = ["violation", "verified"]
            if replayed is not None:
                keys.append("reproduced")
            for key in keys:
                contrasts.append(
                    dict(
                        dataset=domain,
                        ads=model,
                        comparator=arm,
                        endpoint=key,
                        **paired_effect(rows[key].to_numpy(), chosen[key].to_numpy()),
                    )
                )
    before = chosen.set_index("instance")
    after = after.loc[before.index]
    safe = ~(before.violation | after.violation)
    effect = paired_effect(before.violation.to_numpy(), after.violation.to_numpy())
    stress = dict(
        dataset=domain,
        ads=model,
        policy=DEPLOYMENTS[model] if straight_road else "pure_weight",
        pairs=len(before),
        base=before.violation.sum(),
        keep=None if keep is None else keep.loc[before.index].violation.sum(),
        repaired=after.violation.sum(),
        removed=effect.pop("lost"),
        added=effect.pop("gained"),
        base_collisions=before.collision.sum(),
        repaired_collisions=after.collision.sum(),
        base_offroad=before.offroad.sum(),
        repaired_offroad=after.offroad.sum(),
        base_stalled=before.stalled.sum() if straight_road else None,
        repaired_stalled=after.stalled.sum() if straight_road else None,
        both_safe=safe.sum(),
        progress_delta_m=(after.progress_m - before.progress_m)[safe].mean(),
        **effect,
    )
    return summary, contrasts, stress


def fallback_reasons(pool):
    """Classify blocks by the furthest selection requirement that any proposal reached."""
    tail = pool.risk > pool.risk_cutoff
    exposed = tail & (pool.lost_margin > 0)
    unblocked = exposed & (pool.blocked < len(ACTIONS))
    supported = exposed & (pool.free > 0)
    if (supported & ~unblocked).any():
        raise ValueError("A free action cannot also be blocked")
    counts = [int(flag.groupby(pool.block).any().sum()) for flag in (tail, exposed, unblocked, supported)]
    return dict(
        no_tail=pool.block.nunique() - counts[0],
        no_contact=counts[0] - counts[1],
        all_blocked=counts[1] - counts[2],
        incomplete_path=counts[2] - counts[3],
    )


def screening_costs(summary, cutoffs):
    """Sensitivity if uniform pays for one admission and the selector pays for the whole block."""
    table = pd.DataFrame(summary)
    for (domain, model), group in table.groupby(["dataset", "ads"], sort=False):
        arms = group.set_index("arm", verify_integrity=True)
        u, m = arms.loc["uniform"], arms.loc["reserve"]
        n, k = int(m.blocks), int(m.block_size)
        if u.blocks != n or u.block_size != k:
            raise ValueError("Unmatched screening budgets")
        uniform_steps = u.base_steps + u.response_steps
        choices = [("selected", m.verified, m.base_steps + m.response_steps, m.fallback)]
        for row in cutoffs:
            if row["dataset"] == domain and row["cutoff"] == "previous":
                choices.append(("previous", row["verified"], row["execution_steps"], row["fallback"]))
        for label, verified, steps, fallback in choices:
            reasons = {}
            if domain in CURVED:
                pool = pd.read_csv(ADS / domain / "challenge/selection.csv", float_precision="round_trip")
                if label == "previous":
                    pool["risk_cutoff"] = frozen_selection(domain, pool).risk_cutoff.iloc[0]
                reasons = fallback_reasons(pool)
                if (
                    sum(reasons.values()) != fallback
                    or not pool.groupby("block").size().eq(k).all()
                    or len(pool) != n * k
                ):
                    raise ValueError("Fallback or block accounting changed")
            # Compare v_m / (t_m + nkc) against v_u / (t_u + nc), in physical steps only.
            intercept = verified * uniform_steps - u.verified * steps
            slope = n * (k * u.verified - verified)
            yield dict(
                dataset=domain,
                ads=model,
                cutoff=label,
                blocks=n,
                block_size=k,
                uniform_verified=u.verified,
                margin_verified=verified,
                uniform_execution_steps=uniform_steps,
                margin_execution_steps=steps,
                break_even_admission_steps=intercept / slope if slope and intercept / slope >= 0 else None,
                uniform_per_10k_if_149=10000 * u.verified / (uniform_steps + n * 149),
                margin_per_10k_if_149=10000 * verified / (steps + n * k * 149),
                fallback=fallback,
                **reasons,
            )


def main():
    summary, contrasts, safety = [], [], []
    for domain, model in [*(("highD", k) for k in DEPLOYMENTS), *CURVED.items()]:
        rows, results, stress = collect(domain, model)
        summary.extend(rows)
        contrasts.extend(results)
        safety.append(stress)
    cutoffs = [r for d in ("exiD", "inD") for r in screening_regression(d)]
    for key, values in [
        ("challenge", summary),
        ("challenge_contrasts", contrasts),
        ("challenge_repair", safety),
        ("challenge_cutoff", cutoffs),
        ("challenge_cost", list(screening_costs(summary, cutoffs))),
    ]:
        table = pd.DataFrame(values)
        table.to_csv(OUTPUT / f"{key}.csv", index=False)
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
