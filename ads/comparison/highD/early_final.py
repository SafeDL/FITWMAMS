"""One fresh panel pair only after development and power eligibility, fixed order."""

from pathlib import Path

import pandas as pd

from ads.common.cross_domain_admission import atomic_json, locked
from ads.common.instances import file_hash
from ads.comparison.highD.early_evaluation import METRICS, compare, publish, run
from ads.comparison.highD.early_fit import verify
from ads.comparison.highD.early_gate import DECISION, development
from ads.comparison.highD.early_isolation import archived
from ads.comparison.highD.early_stream import (
    DEST,
    FINAL,
    PANELS,
    PLAN,
    draw,
    exclusions,
)
from ads.diffusion_planner.repair_cohorts import read


def decision(table, secondary):
    def primary(reference):
        block = table[(table.after_arm == "B") & (table.before_arm == reference)]
        if (
            set(zip(block.panel, block.metric, strict=True))
            != {(p, k) for p in PANELS for k in METRICS}
            or len(block) != 6
            or not block.alpha.eq(0.05).all()
        ):
            raise ValueError("Incomplete two-sided paired comparison")
        return (
            block.query("metric == 'violation' and panel == 'tail'").high_pp.item() < 0
        )

    success = primary("base")
    b = table[(table.before_arm == "base") & (table.after_arm == "B")]
    guards = {
        "natural_count": b.query(
            "panel == 'natural' and metric == 'violation'"
        ).delta_pp.item()
        <= 0,
        "collision": b[b.metric == "collision"].delta_pp.max() <= 0,
        "offroad": b[b.metric == "offroad"].delta_pp.max() <= 0,
    }
    accepted = success and all(guards.values())
    opened = accepted and secondary
    return pd.DataFrame(
        [
            dict(
                tail_superior=success,
                **guards,
                accepted=accepted,
                secondary_planned=secondary,
                secondary_open=opened,
                B_superior_to_D=primary("D") if opened else None,
            )
        ]
    )


def main():
    if not DECISION.is_file():
        raise ValueError("Run development first")
    with locked(DEST / "evaluation.lock"):
        result = development()
    n = result["pairs_per_panel"]
    if not n:
        print("Stopped before independent generation:", result["reason"])
        return
    paths = verify()
    paths = {k: paths[k] for k in result["final_arms"]}
    known = archived()
    protocol = FINAL / "protocol.json"
    spec = {
        "design": file_hash(PLAN),
        "decision": file_hash(DECISION),
        "purpose": "final_test",
        "excluded": exclusions(known),
        "pairs_per_panel": n,
        "arms": {k: file_hash(p) for k, p in paths.items()},
        "secondary": result["secondary"],
        "rules": read(PLAN)["power"],
        "guards": read(PLAN)["development"],
        "shield": False,
        "runner": file_hash(Path(__file__)),
        "outcomes_at_freeze": 0,
    }
    atomic_json(protocol, spec)
    panel = draw(FINAL, dict.fromkeys(PANELS, n), known, protocol, final=True)
    outcomes = run(FINAL, panel, paths, "final_test")
    if read(protocol) != spec or read(FINAL / "seal.json")["panel"] != file_hash(
        FINAL / "panel.csv"
    ):
        raise ValueError("Final binding changed")
    pairs = [("base", "B")]
    if "D" in paths:
        pairs.extend([("base", "D"), ("D", "B")])
    table = compare(outcomes, pairs)
    status = decision(table, result["secondary"])
    status["protocol_sha256"] = file_hash(protocol)
    status["outcomes_sha256"] = file_hash(FINAL / "outcomes.csv")
    publish(FINAL / "paired.csv", table)
    publish(FINAL / "decision.csv", status)
    print(table.query("metric=='violation'").to_string(index=False))
    print(status.to_string(index=False))


if __name__ == "__main__":
    with locked(DEST / "final.lock"):
        main()
