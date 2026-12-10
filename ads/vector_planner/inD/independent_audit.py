"""Read-only corridor and terminal off-road audit for frozen inD policies."""
from argparse import ArgumentParser
from contextlib import ExitStack

import numpy as np
import pandas as pd
import shapely
import torch

from ads.common.new_ads_admission import world_assets
from ads.vector_planner.inD.world import rollout
from ads.comparison.corridor_audit import Monitor, row_for
from ads.vector_planner.inD import conditional, data, independent, independent_report, repair
from process_dataset.shared.geometry import corners
from process_dataset.shared.recording_split import SEED, sha256


def geometry(world, expected):
    at = int(world.first_offroad_frame[0])
    if at != expected.first_offroad_frame:
        raise ValueError(f"Off-road frame differs from the independent row: {expected.name}")
    if at < 0:
        return dict(first_offroad_frame=at, center_outside_m=0., footprint_outside_m2=0., footprint_class="none")
    state = world.trace[at, 0, :3]
    pavement = world.scene.graph.drivable
    shape = shapely.Polygon(corners(state, world.size[0]))
    distance = float(pavement.distance(shapely.Point(*state[:2])))
    return dict(first_offroad_frame=at, center_outside_m=distance, footprint_outside_m2=float(shape.difference(pavement).area),
                footprint_class="boundary_footprint" if distance <= .25 else "center_departure")


def recorded_map_context(tables):
    gate = data.WORLD / "world_evaluation/log_replay_gate"
    receipt = data.read(gate / "report.json")
    frames = {}
    for name in ("ego_corridor.csv", "raw_annotation_check.csv"):
        path = gate / name
        if sha256(path) != receipt["evidence_sha256"][name]:
            raise ValueError(f"Recorded map evidence changed: {name}")
        frames[name] = pd.read_csv(path)
    raw = frames["raw_annotation_check.csv"]
    columns = [name for name in raw if name.startswith("max_outside_overlap_")]
    context = raw[["window_id", "raw_footprint_offroad_frames", "max_center_outside_m", *columns]].merge(
        frames["ego_corridor.csv"][["window_id", "remaining_offroad_frames"]], on="window_id", validate="one_to_one")
    outputs = []
    for arm, table in tables.items():
        rows = table.loc[table.source.eq("recorded")].reset_index()
        rows["window_id"] = rows[["recording_id", "ego_id", "frame"]].astype(int).astype(str).agg(":".join, axis=1)
        joined = rows[["instance_id", "window_id", "recording_id", "offroad", "collision", "first_offroad_frame"]].merge(
            context, on="window_id", validate="one_to_one")
        if len(joined) != len(rows) or len(rows) != receipt["windows"]:
            raise ValueError("Recorded test and frozen map audit do not cover the same windows")
        tagged = joined[columns].gt(0.).any(axis=1)
        offroad = joined.raw_footprint_offroad_frames.gt(0)
        joined["human_map_context"] = np.select(
            [~offroad, tagged | joined.max_center_outside_m.le(.25)],
            ["human_footprint_within_corridor", "human_boundary_or_tagged_overlap"],
            default="human_center_beyond_corridor",
        )
        outputs.append(joined.assign(arm=arm))
    evidence = pd.concat(outputs, ignore_index=True)
    summary = evidence.groupby(["arm", "human_map_context"]).agg(
        windows=("offroad", "size"), offroad_cases=("offroad", "sum"), collision_cases=("collision", "sum"))
    return evidence, summary


def run(device):
    root = independent.ROOT
    step, cohorts = independent.open_seal()
    tables, _ = independent_report.load_tables(SEED, step, cohorts)
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policies = {arm: conditional.load_policy(device, independent.approved_checkpoint(SEED, step, arm))
                for arm in repair.ARMS}
    saved = root / "completion.json"
    digest = sha256(saved)
    rows = []
    rng = np.random.default_rng(SEED)
    with (ExitStack() as stack, np.load(root / "references.npz", allow_pickle=False) as references):
        monitor = Monitor(stack, "inD")
        for kind, roster in cohorts.items():
            # Use complete execution batches so the tracker and numerical batch order
            # match the independent runs exactly.
            starts = np.arange(0, len(roster), independent.BATCH)
            picked = sorted(rng.choice(starts[:-1], size=2, replace=False))
            positions = {row["instance_id"]: k for k, row in enumerate(roster)}
            base, _, corrected = (table.loc[table.source.eq(kind)] for table in tables.values())
            for candidates in (base.offroad & ~corrected.offroad, ~base.offroad & corrected.offroad):
                if candidates.any():
                    chosen = str(rng.choice(candidates.index[candidates]))
                    picked.append((positions[chosen] // independent.BATCH) * independent.BATCH)
            for start in sorted(set(picked)):
                block = roster[start:start + independent.BATCH]
                refs = references[kind][start:start + len(block)] if kind in independent.panels.KINDS else [None] * len(block)
                entries = [independent.entry(obs, kind, row, ref) for row, ref in zip(block, refs, strict=True)]
                for arm, policy in policies.items():
                    worlds = rollout(entries, assets, policy, mode=independent.MODE)
                    for (meta, *_), world in zip(entries, worlds, strict=True):
                        expected = tables[arm].loc[meta["instance_id"]]
                        row = row_for(monitor, world, meta, arm, expected)
                        rows.append({**row, **geometry(world, expected)})
    if sha256(saved) != digest:
        raise ValueError("Independent receipt changed during the read-only audit")
    table = pd.DataFrame(rows)
    table.to_csv(root / "corridor_audit_windows.csv", index=False)
    counts = {
        key: (key, "sum") for key in ("frames", "changed_frames", "corridor_actor_calls", "corridor_actor_changes",
                                      "tracking_actor_calls", "tracking_actor_changes", "npc_actor_frames",
                                      "footprint_outside_m2")
    }
    status = table.assign(changed_instances=table.changed_frames.gt(0),
                          offroad=table.first_offroad_frame.ge(0))
    summary = status.groupby(["arm", "cohort"]).agg(n=("instance_id", "size"),
                                                     changed_instances=("changed_instances", "sum"),
                                                     offroad=("offroad", "sum"), **counts)
    summary["changed_frame_fraction"] = summary.changed_frames / summary.frames
    summary["corridor_changed_npc_actor_frame_fraction"] = summary.corridor_actor_changes / summary.npc_actor_frames
    summary.to_csv(root / "corridor_audit_summary.csv")
    recorded, map_summary = recorded_map_context(tables)
    recorded.to_csv(root / "offroad_recorded_map_context.csv", index=False)
    map_summary.to_csv(root / "offroad_map_context_summary.csv")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.device)
