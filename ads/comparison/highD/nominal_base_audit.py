"""Diagnose the highD DP Base policy on the frozen mechanism panel.

Run with python -m ads.comparison.highD.nominal_base_audit in tread.
Nom covers the entire panel. Replays of Det and Emp cover their violation
union only. Retain the backend crash flag even without final box overlap.
Step indices start at zero. Vehicle slot zero is ego and -1 means absent.
"""

from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.comparison.highD import traffic_modes
from hierarchical_world_model.src.error_trajectories import ErrorTrajectoryBank
from tools.artifact_paths import relocated_source_digest

MODEL = "diffusion_planner"
FOLDER = traffic_modes.OUT / MODEL
OUTPUT = FOLDER / "nominal_base_audit.csv"


class Nominal(traffic_modes.Factory):
    """Same observation, prediction and takeover rules, with zero pose errors."""

    def __call__(self, event):
        world = super().__call__(event)
        controller = world.controller
        controller.error_bank = ErrorTrajectoryBank.nominal(
            controller.error_bank.samples.shape[-2]
        )
        return world


def jobs():
    spec = traffic_modes.read(FOLDER / "execution.json")
    assert relocated_source_digest(Path(traffic_modes.__file__), spec["source"]) == traffic_modes.sha256(Path(traffic_modes.__file__))
    assert spec["seal"] == traffic_modes.sha256(traffic_modes.DEST / "seal.json")
    weight = traffic_modes.paths(MODEL)["official"]
    assert traffic_modes.sha256(weight) == spec["deployments"]["official"]
    source = traffic_modes.DEST / "streams.csv"
    seal = traffic_modes.read(traffic_modes.DEST / "seal.json")
    assert traffic_modes.sha256(source) == seal["streams"]
    streams = pd.read_csv(source).query("panel == 'mechanism'")
    original = pd.read_csv(FOLDER / "outcomes.csv.gz").query("arm == 'Base'")
    valid = original.pivot(
        index="instance", columns="mode", values="world_valid_prefix"
    )
    assert valid[["Det", "Emp"]].all().all()
    base = original.pivot(index="instance", columns="mode", values="violation")
    assert len(streams) == len(base) == streams.instance.nunique() == 1024
    records = streams.join(base[["Det", "Emp"]], on="instance", validate="1:1")
    assert records[["Det", "Emp"]].notna().all().all()
    selected = records[records.Det | records.Emp]
    for cases, modes in ((selected, ("Det", "Emp")), (records, ("Nom",))):
        for start in range(0, len(cases), 16):
            batch = cases.iloc[start : start + 16].to_dict("records")
            for mode in modes:
                yield mode, spec["det_m"], batch


def load_case(record):
    path = traffic_modes.CACHE / (record["instance"] + ".npz")
    assert traffic_modes.sha256(path) == record["file_sha256"]
    item = traffic_modes.s.GeneratedInstance.load(path)
    assert item.instance_hash == record["instance"]
    assert traffic_modes.physical(item) == record["physical"]
    return item


def describe(episode, mode):
    diagnostics = episode.environment.physics_diagnostics
    states = np.asarray(episode.environment.physics_states)
    assert np.isfinite(states).all()
    collision = bool(episode.info["collision"])
    offroad = bool(episode.info["offroad"])
    assert len(diagnostics) == 149 or collision or offroad
    invalid = any(
        step["collision_pairs"][1:, 1:].any() or step["offroad"][1:].any()
        for step in diagnostics
    )
    last = diagnostics[-1]
    pairs = np.flatnonzero(last["collision_pairs"][0, 1:]) + 1
    crashed = np.flatnonzero(last["crashed"][1:]) + 1
    entered = np.stack([step["takeover_started"].reshape(-1) for step in diagnostics])
    events = np.argwhere(entered)
    first, slot = events[0] if len(events) else (-1, -1)
    reason = (
        diagnostics[first]["takeover_reason"].reshape(-1)[slot] if first >= 0 else -1
    )
    row = {
        "instance": episode.instance.instance_hash,
        "mode": mode,
        "policy_stream": episode.context.identity,
        "collision": collision,
        "offroad": offroad,
        "violation": collision or offroad,
        "world_valid_prefix": not invalid,
        "steps": len(diagnostics),
        "progress_m": episode.info["progress_m"],
        "overlapping_npcs": len(pairs),
        "unique_overlap_slot": int(pairs[0]) if len(pairs) == 1 else -1,
        "crashed_npcs": len(crashed),
        "unique_crashed_slot": int(crashed[0]) if len(crashed) == 1 else -1,
        "first_handover_step": first,
        "first_npc_slot": slot + 1 if first >= 0 else -1,
        "first_reason": reason,
        "handovers": len(events),
    }
    return row, states, entered


def replay(job):
    mode, threshold, batch = job
    factory = (Nominal if mode == "Nom" else traffic_modes.Factory)(mode, threshold)
    agent = traffic_modes.policy(MODEL, "official")
    items = [load_case(record) for record in batch]
    episodes = traffic_modes.evaluate(items, MODEL, agent, factory)
    return [describe(ep, mode) for ep in episodes]


def contact_diagnostics(states, entered, slot, horizon):
    """Use the same Det-flagged NPC in each branch, stopping before the terminal step."""
    speed = np.linalg.norm(states[:horizon, :, 2:4], axis=-1)
    accel = np.diff(speed, axis=0) / 0.04
    steps = np.flatnonzero(entered[:, slot - 1])
    dx = states[:horizon, slot, 0] - states[:horizon, 0, 0]
    dy = states[:horizon, slot, 1] - states[:horizon, 0, 1]
    return {
        "det_npc_slot": slot,
        "det_npc_handover_step": steps[0] if len(steps) else -1,
        "common_steps": horizon,
        "det_npc_dx0_m": dx[0],
        "det_npc_dy0_m": dy[0],
        "det_npc_dx_last_pre_m": dx[-1],
        "det_npc_dy_last_pre_m": dy[-1],
        "det_npc_min_accel_mps2": accel[:, slot].min(),
        "det_npc_steps_le_neg799": int((accel[:, slot] <= -7.99).sum()),
        "ego_min_accel_mps2": accel[:, 0].min(),
        "ego_speed_change_mps": speed[-1, 0] - speed[0, 0],
        "det_npc_speed_change_mps": speed[-1, slot] - speed[0, slot],
    }


def assemble(data):
    original = pd.read_csv(FOLDER / "outcomes.csv.gz").query("arm == 'Base'")
    base = original.set_index(["instance", "mode"])
    rows = []
    for instance in sorted(original.instance.unique()):
        det, emp = (base.loc[(instance, mode)] for mode in ("Det", "Emp"))
        modes = ("Det", "Emp", "Nom") if det.violation or emp.violation else ("Nom",)
        slot, horizon = -1, 0
        if det.violation and not emp.violation:
            case = data[instance, "Det"][0]
            slot = case["unique_crashed_slot"]
            horizon = min(data[instance, m][0]["steps"] for m in modes)
        for mode in modes:
            row, states, entered = data[instance, mode]
            assert row["policy_stream"] == det.stream == emp.stream
            if mode != "Nom":
                old = base.loc[(instance, mode)]
                for key in ("collision", "offroad", "world_valid_prefix"):
                    assert row[key] == old[key]
                assert row["steps"] == old.physical_steps
                assert abs(row["progress_m"] - old.progress_m) < 0.001
            row.update(base_det=det.violation, base_emp=emp.violation)
            if slot > 0 and horizon > 1:
                row.update(contact_diagnostics(states, entered, slot, horizon))
            rows.append(row)
    assert len(rows) == len(data)
    return pd.DataFrame(rows)


def run():
    torch.set_num_threads(1)
    batches = list(jobs())
    data = {}
    with get_context("fork").Pool(10) as pool:
        for index, batch in enumerate(pool.imap_unordered(replay, batches), 1):
            for result in batch:
                row = result[0]
                key = row["instance"], row["mode"]
                assert key not in data
                data[key] = result
            if index % 10 == 0:
                print(index, len(batches), flush=True)
    table = assemble(data)
    if OUTPUT.exists():
        pd.testing.assert_frame_equal(
            pd.read_csv(OUTPUT), table, check_dtype=False, atol=1e-5
        )
    else:
        table.to_csv(OUTPUT, mode="x", index=False, float_format="%.10g")
    print(
        table.groupby(["base_det", "base_emp", "mode"]).violation.agg(["size", "sum"])
    )


if __name__ == "__main__":
    run()
