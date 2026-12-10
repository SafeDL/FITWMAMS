"""Read and check the reserved development inputs without depending on retired ADS runs."""

import json
from collections import Counter

import pandas as pd

from ads.common.cross_domain_admission import content_digest
from ads.common.cross_domain_materials import identities, load_panel
from ads.common.native_policy_evaluation import ARMS
from ads.common.new_ads_cases import freeze
from ads.carl.exiD.highway_base import ROOT, WORLD
from process_dataset.shared.recording_split import sha256

PANEL = ROOT / "repair/development_cohort.json"


def entries(observations):
    expected = json.loads(PANEL.read_bytes())["identities"]
    for layer in ("tail", "natural"):
        batch = list(
            load_panel(
                observations,
                WORLD / "qualification/repair_development_qualification",
                layer,
            )
        )
        if (
            identities(batch) != [r for r in expected if r["source"] == layer]
            or len(batch) != 448
        ):
            raise ValueError(f"Changed development allocation for {layer}")
        yield from batch


def result_table(output, arm, protocol):
    enrolled = pd.DataFrame(json.loads(PANEL.read_bytes())["identities"]).set_index(
        "instance_id", verify_integrity=True
    )
    report = json.loads((output / "paired_results.json").read_bytes())
    path = output / (arm + ".csv")
    df = (
        pd.read_csv(path, float_precision="round_trip")
        .set_index("instance_id", verify_integrity=True)
        .sort_index()
    )
    keys = ["source", "root_sha256", "exogenous_sha256"]
    if (
        sha256(path) != report["tables"][arm]
        or Counter(df.source) != {"tail": 448, "natural": 448}
        or protocol["arm"] != arm
        or protocol["purpose"] != "development"
        or sha256(PANEL) != protocol["input_receipt"]
        or set(df.protocol) != {content_digest(protocol)}
        or not df[keys].equals(enrolled.sort_index()[keys])
        or not df.violation.eq(df.collision | df.offroad).all()
        or df.official_fallbacks.any()
    ):
        raise ValueError(f"Invalid development table, roster or deployment for {arm}")
    return df


def interaction_tables(output, tables):
    columns = [
        "source",
        "reference_maneuver",
        "reference_change_frame",
        "target_lane_context",
    ]
    reference = tables[ARMS[0]][columns]
    if any(not reference.equals(table[columns]) for table in tables.values()):
        raise ValueError(
            "Reference maneuvers or receiving-lane visibility changed between arms"
        )
    reference.to_csv(output / "reference_maneuvers.csv")
    summary = []
    for (layer, label, context), group in reference.groupby(
        ["source", "reference_maneuver", "target_lane_context"]
    ):
        for arm in ARMS[:2]:
            before, after = (tables[a].loc[group.index] for a in (arm, ARMS[2]))
            row = {
                "layer": layer,
                "reference_maneuver": label,
                "target_lane_context": context,
                "reference": arm,
                "n": len(group),
            }
            for endpoint in ("violation", "collision", "offroad"):
                a, b = before[endpoint], after[endpoint]
                row.update(
                    {
                        endpoint + "_removed": int((a & ~b).sum()),
                        endpoint + "_added": int((~a & b).sum()),
                        endpoint + "_both": int((a & b).sum()),
                        endpoint + "_neither": int((~a & ~b).sum()),
                    }
                )
            summary.append(row)
    pd.DataFrame(summary).to_csv(
        output / "interaction_by_target_context.csv", index=False
    )
    freeze(
        output / "reference_maneuver_receipt.json",
        {
            "counts": reference.reference_maneuver.value_counts().to_dict(),
            "paired_sha256": sha256(output / "paired_results.json"),
            "maneuvers_sha256": sha256(output / "reference_maneuvers.csv"),
            "strata_sha256": sha256(output / "interaction_by_target_context.csv"),
        },
    )
