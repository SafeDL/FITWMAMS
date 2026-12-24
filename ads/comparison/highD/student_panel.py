"""Read-only identity checks for the original 3,072-pair B study."""

import pandas as pd

from ads.common.independent_power import choose_sample_size
from ads.common.instances import file_hash, json_hash
from ads.comparison.highD.student_gate import checkpoints
from ads.comparison.highD.student_stream import DEST, KEYS, exclusions, validate
from ads.diffusion_planner.repair_cohorts import historical_usage, read

OUT = DEST / "independent"
PANELS = ("tail", "natural")
SHARD = 512
ALPHA = 0.05 / 2
PLAN = OUT / "protocol.json"
SEAL = OUT / "seal.json"
PANEL = OUT / "panel.csv"


def power():
    gates = pd.read_csv(DEST / "gate.csv").query(
        "before_arm == 'base' and metric == 'violation'"
    )
    if (
        set(gates[gates.gate.eq(True)].after_arm) != {"B", "C"}
        or len(gates[gates.gate.eq(True)]) != 4
    ):
        raise ValueError("Both active losses must pass both development gates")
    roster = pd.read_csv(DEST / "streams.csv")
    validate(roster)
    tables = pd.concat(
        [pd.read_csv(DEST / f"{k}.csv") for k in ("controls", "students")]
    )
    tables["violation"] = tables.collision | tables.offroad
    tail = tables.pivot(index="instance", columns="arm", values="violation").loc[
        roster.query("panel == 'tail'").instance
    ]
    endpoints = {arm: (tail.base, tail[arm]) for arm in "BC"}
    # Each endpoint's miss probability <= 7.5%, so both succeed with probability >= 85%.
    result = choose_sample_size(
        endpoints, range(SHARD, 8193, SHARD), required=1 - 0.15 / 2, alpha=ALPHA
    )
    if result["selected_pairs_per_layer"] is None:
        raise ValueError("Insufficient joint power")
    return result


def excluded():
    known = exclusions()
    known.update(pd.read_csv(DEST / "streams.csv")[KEYS].values.ravel())
    used, _ = historical_usage()
    known.update(used)
    known.discard(None)
    return known


def verify_panel(table, known, n):
    if (
        table.groupby("panel").size().to_dict() != dict.fromkeys(PANELS, n)
        or not table[KEYS + ["stream"]].nunique().eq(len(table)).all()
        or known.intersection(table[KEYS].values.ravel())
        or not table.groupby("panel").assets.nunique().eq(1).all()
        or table.groupby("prior").size().ne(SHARD).any()
        or table.duplicated(["prior", "draw"]).any()
    ):
        raise ValueError(
            "Invalid independent panel, overlapping identities or mixed world settings"
        )


def checked():
    known = excluded()
    plan = read(PLAN)
    if (
        file_hash(PLAN)
        != "89014713b7463347d09d28fa107daf65db7d7bcb451cccfe928685529204f150"
        or plan["exclusion_count"] != len(known)
        or plan["excluded_sha256"] != json_hash(sorted(known))
        or any(file_hash(DEST / (k + ".csv")) != v for k, v in plan["inputs"].items())
        or any(file_hash(p) != plan["arms"][arm] for arm, p in checkpoints().items())
        or plan["power"] != power()
        or read(SEAL)
        != {
            "protocol": file_hash(PLAN),
            "panel": file_hash(PANEL),
            "executed_before_seal": 0,
        }
    ):
        raise ValueError("Frozen experiment changed")
    table = pd.read_csv(PANEL)
    verify_panel(table, known, plan["power"]["selected_pairs_per_layer"])
    return table
