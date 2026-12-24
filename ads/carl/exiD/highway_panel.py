"""Read and check the reserved development inputs without depending on retired ADS runs."""

import json
from collections import Counter

import pandas as pd

from ads.carl.exiD.highway_base import ROOT, WORLD
from ads.common.cross_domain_admission import content_digest
from ads.common.cross_domain_materials import identities, load_panel
from ads.common.native_policy_evaluation import ARMS, DEVELOPMENT_COUNT
from ads.common.new_ads_cases import freeze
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
            or len(batch) != DEVELOPMENT_COUNT["exiD"]
        ):
            raise ValueError(f"Changed development allocation for {layer}")
        yield from batch


def execution_digest(report, protocol):
    # The sealed rows predate the manifest relocation in a64e327. Only this
    # report used the two original input receipts from ed744a0.
    if sha256(report) == "4ba188e884d9f57de54696d56713e3fc71cf35d294855f449d03665cbe4c7bde":
        if (
            protocol["input_receipt"] != "e358b41eb9ff2ae85d3497914edd04af30f083d745f0a9d0f41a69300cdc82e7"
            or protocol["world_sha256"] != "9ba8addcb1c91cdb1392be62b09496dbbf69943699348d2570610bf5967039d9"
            or sha256(WORLD / "world_assets/frozen.json") != protocol["world_sha256"]
        ):
            raise ValueError("Changed exiD development inputs")
        protocol = dict(
            protocol,
            input_receipt="a5c447fbd70e81f5761abffdfe799ef640562bc9c63d719ecae4b0ece652c4e0",
            world_sha256="49904a0561ebd22ecce55da316851f9bf1fd2a8fb420c2f6367cf2855ebcb5d0",
        )
    return content_digest(protocol)


def result_table(output, arm, protocol):
    enrolled = pd.DataFrame(json.loads(PANEL.read_bytes())["identities"]).set_index(
        "instance_id", verify_integrity=True
    )
    receipt = output / "paired_results.json"
    report = json.loads(receipt.read_bytes())
    path = output / (arm + ".csv")
    df = (
        pd.read_csv(path, float_precision="round_trip")
        .set_index("instance_id", verify_integrity=True)
        .sort_index()
    )
    keys = ["source", "root_sha256", "exogenous_sha256"]
    counts = dict.fromkeys(("tail", "natural"), DEVELOPMENT_COUNT["exiD"])
    if (
        sha256(path) != report["tables"][arm]
        or Counter(df.source) != counts
        or report["counts"] != counts
        or protocol["arm"] != arm
        or protocol["purpose"] != "development"
        or sha256(PANEL) != protocol["input_receipt"]
        or set(df.protocol) != {execution_digest(receipt, protocol)}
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
