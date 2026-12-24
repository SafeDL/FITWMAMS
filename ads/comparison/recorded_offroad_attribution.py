"""Join all recorded independent off-road outcomes to the frozen map audit."""

import argparse

import pandas as pd

from ads.comparison.frozen_safety import LANELET_RUNS, lanelet_evidence, verify_hash
from tools.artifact_paths import read_artifact_json
from tools.dataset_paths import ads_directory, world_directory


def attribution(domain):
    _, tables, _ = lanelet_evidence(domain)
    gate = world_directory(domain) / "world_evaluation/log_replay_gate"
    report = read_artifact_json(gate / "report.json")
    for name in ("ego_corridor.csv", "raw_annotation_check.csv"):
        verify_hash(gate / name, report["evidence_sha256"][name])
    corridor = pd.read_csv(gate / "ego_corridor.csv")
    raw = pd.read_csv(gate / "raw_annotation_check.csv")
    tagged = ("emergency_lane",)
    columns = [f"max_outside_overlap_{tag}_m2" for tag in tagged]
    checked = corridor[["window_id", "remaining_offroad_frames"]].merge(
        raw[["window_id", "raw_footprint_offroad_frames", "max_center_outside_m", *columns]],
        on="window_id", validate="one_to_one")
    if len(checked) != report["windows"]:
        raise ValueError(f"{domain} map-audit membership differs from its receipt")
    outputs = []
    for arm, table in tables.items():
        recorded = table.loc[table.source.eq("recorded")].copy()
        recorded["window_id"] = recorded[["recording_id", "ego_id", "frame"]].astype(int).astype(str).agg(":".join, axis=1)
        fields = ["window_id", "instance_id", "recording_id", "offroad", "collision", "first_offroad_frame"]
        joined = recorded[fields].merge(checked, on="window_id", how="left", validate="one_to_one", indicator=True)
        if not joined._merge.eq("both").all():
            raise ValueError(f"{domain} frozen recording and map rosters do not match")
        tagged_area = joined[columns].gt(0).any(axis=1)
        body_overlap = joined.raw_footprint_offroad_frames.gt(0) & joined.max_center_outside_m.le(.25)
        joined["human_map_context"] = "human_center_beyond_corridor"
        joined.loc[joined.raw_footprint_offroad_frames.eq(0), "human_map_context"] = "human_footprint_within_corridor"
        joined.loc[tagged_area | body_overlap, "human_map_context"] = "human_boundary_or_tagged_overlap"
        outputs.append(joined.drop(columns="_merge").assign(arm=arm, source="recorded"))
    outcomes = pd.concat(outputs, ignore_index=True)
    groups = ["arm", "source", "human_map_context"]
    counts = outcomes.groupby(groups).agg(windows=("offroad", "size"), offroad_cases=("offroad", "sum")).reset_index()
    generated = [
        dict(arm=arm, source=cohort, human_map_context="no_paired_human_reference",
             windows=len(group), offroad_cases=group.offroad.sum())
        for arm, table in tables.items() for cohort, group in table[table.source.ne("recorded")].groupby("source")
    ]
    return outcomes.loc[outcomes.offroad], pd.concat([counts, pd.DataFrame(generated)], ignore_index=True)


def audit(domain):
    examples, summary = attribution(domain)
    output = ads_directory(domain, LANELET_RUNS[domain][0]) / "independent"
    examples.to_csv(output / "offroad_recorded_map_context.csv", index=False)
    summary.to_csv(output / "offroad_map_context_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=("exiD",))
    args = parser.parse_args()
    audit(args.dataset or "exiD")
