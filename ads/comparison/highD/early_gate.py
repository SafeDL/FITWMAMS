"""Freeze the development decision and exact fixed-sequence power plan."""

from pathlib import Path

import pandas as pd

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.independent_power import exact_paired_power
from ads.common.instances import file_hash
from ads.comparison.highD.early_evaluation import compare, publish, run
from ads.comparison.highD.early_fit import PREFLIGHT, TRAIN, WEIGHTS, verify
from ads.comparison.highD.early_stream import DEST, PLAN, checked
from ads.diffusion_planner.repair_cohorts import read

GATE = DEST / "gate.csv"
POWER = DEST / "power.csv"
DECISION = DEST / "decision.json"


def choose(power, eligible, target):
    primary = power[power.reference == "base"].set_index("target_pairs")
    secondary = power[power.reference == "D"].set_index("target_pairs")
    allowed = primary.index[primary.power.ge(target)]
    if not eligible["base"] or allowed.empty:
        return None, False
    if eligible.get("D"):
        joint = primary.power + secondary.power - 1
        if (joint >= target).any():
            return int(joint[joint >= target].index.min()), True
    return int(allowed.min()), False


def plan(outcomes, gates, settings):
    tail = outcomes[outcomes.panel == "tail"].copy()
    tail["violation"] = tail.collision | tail.offroad
    values = tail.pivot(index="instance", columns="arm", values="violation")
    passed = {}
    for arm in ["B", "D"]:
        if arm not in values:
            continue
        rows = gates[
            (gates.before_arm == "base")
            & (gates.after_arm == arm)
            & (gates.metric == "violation")
        ]
        if (
            set(rows.panel) != {"tail", "natural"}
            or len(rows) != 2
            or rows.gate.isna().any()
        ):
            raise ValueError("Missing development safeguards")
        passed[arm] = bool(rows.gate.all())
    rows = []
    eligible = {}
    for reference in settings["order"]:
        if reference not in values:
            continue
        threshold = settings["minimum_pp"][reference]
        for n in settings["candidates"]:
            effect = exact_paired_power(
                values[reference],
                values.B,
                n,
                alpha=settings["alpha"],
                shrinkage=settings["shrinkage"],
            )
            meaningful = 100 * effect["discounted_reduction"] >= threshold
            eligible[reference] = (
                passed["B"]
                and (reference == "base" or passed["D"])
                and bool(meaningful)
            )
            rows.append(
                dict(
                    reference=reference,
                    candidate="B",
                    minimum_pp=threshold,
                    meaningful=meaningful,
                    eligible=eligible[reference],
                    **effect,
                )
            )
    table = pd.DataFrame(rows)
    n, secondary = choose(table, eligible, settings["target"])
    if "D" in eligible:
        bounds = table.groupby("target_pairs").power.sum() - 1
        table["joint_lower_bound"] = table.target_pairs.map(bounds.clip(lower=0))
    table["selected"] = table.target_pairs.eq(n)
    if not passed["B"]:
        reason = "B_failed_development"
    elif not eligible["base"]:
        reason = "primary_below_minimum"
    elif n is None:
        reason = "primary_underpowered"
    else:
        reason = "joint" if secondary else "primary_only"
    return table, {
        "development": passed,
        "eligible": eligible,
        "pairs_per_panel": n,
        "secondary": secondary,
        "reason": reason,
        "final_arms": ["base", "B"] + (["D"] if passed.get("D") else []) if n else [],
    }


def development():
    paths = verify()
    inputs = {
        p.name: file_hash(p)
        for p in [
            PLAN,
            WEIGHTS,
            TRAIN,
            PREFLIGHT,
            DEST / "fit.json",
            DEST / "costs.csv",
            Path(__file__),
        ]
    }
    atomic_json(DEST / "development.json", inputs)
    if "B" not in paths:
        atomic_json(
            DECISION,
            {"reason": "B_infeasible", "pairs_per_panel": None, "final_arms": []},
        )
        return read(DECISION)
    panel = checked().query("panel != 'training'")
    outcomes = run(DEST, panel, paths, "development")
    pairs = [("base", arm) for arm in paths if arm != "base"] + [("A", "B")]
    if "D" in paths:
        pairs.append(("D", "B"))
    gates = compare(outcomes, pairs)
    power, result = plan(outcomes, gates, read(PLAN)["power"])
    publish(GATE, gates)
    publish(POWER, power)
    result["inputs"] = {
        p.name: file_hash(p)
        for p in [
            GATE,
            POWER,
            DEST / "outcomes.csv",
            DEST / "execution.json",
            DEST / "development.json",
        ]
    }
    atomic_json(DECISION, result)
    print(gates.query("metric=='violation'").to_string(index=False))
    return result


if __name__ == "__main__":
    with locked(DEST / "evaluation.lock"):
        print(development())
