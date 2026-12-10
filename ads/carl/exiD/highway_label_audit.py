"""Check selected repair labels against the actual replayed CaRL commands and wheel angles."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ads.common.control import carl_action_commands
from ads.common.new_ads_admission import physical_command, world_assets
from ads.common.new_ads_cases import freeze
from ads.carl.exiD.highway_base import ROOT, WORLD
from hierarchical_world_model.exid_ind.curved_world import DT
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import sha256


def audit():
    folder = ROOT / "repair"
    source = folder / "materials.json"
    material = json.loads(source.read_text())
    selected = {r["instance_id"]: r for r in material["cases"]}
    anchors = [r for r in material["anchors"] if r["bucket"] in ("yield", "clear")]
    assets = world_assets(Observations("exiD", WORLD))
    rows = []
    for a in anchors:
        item = selected[a["instance_id"]]
        name = a["bucket"]
        casefile = Path(item["material"]) / "case.json"
        entry = json.loads(casefile.read_text())
        trace_file = casefile.with_name("traces.npz")
        start = a["frame"]
        if (
            sha256(casefile) != item["case_sha256"]
            or sha256(trace_file) != item["trace_sha256"]
            or sha256(Path(a["file"])) != a["sha256"]
        ):
            raise ValueError(f"Changed case evidence for {a['instance_id']}")
        controls = {d["frame"]: d for d in entry["actions"][name]}
        with (
            np.load(trace_file, allow_pickle=False) as traces,
            np.load(a["file"], allow_pickle=False) as data,
        ):
            actual = traces[name + "_commands"]
            raw = traces[name + "_trace"]
            np.testing.assert_array_equal(
                actual[start : start + 5, 0], data["executed_commands"]
            )
            at = [start, start + int(data["hold"])]
            targets = np.asarray([controls[f]["action"] for f in at], dtype=np.float32)
            np.testing.assert_array_equal(targets, data["target"])
            mock = SimpleNamespace(trace=raw)
            for f in range(start, start + 5):
                mock.frame = f
                speed, accel, steer = raw[f, 0, 3:]
                if f in controls:
                    record = controls[f]
                    acceleration, rate = carl_action_commands(
                        record["action"],
                        steering=steer,
                        speed=speed,
                        acceleration=accel,
                    )
                    np.testing.assert_allclose(
                        [acceleration, rate],
                        [record["acceleration"], record["rate"]],
                        rtol=0,
                        atol=1e-11,
                    )
                    target = SimpleNamespace(acceleration=acceleration, rate=rate)
                next_accel, next_steer = physical_command(mock, target)
                applied = [
                    np.clip(
                        next_accel,
                        max(-assets.control.brake_limit, -speed / DT),
                        min(
                            assets.control.accel_limit,
                            max(0.0, (assets.speed_limit - speed) / DT),
                        ),
                    ),
                    np.clip(
                        next_steer,
                        -assets.control.steering_limit,
                        assets.control.steering_limit,
                    ),
                ]
                np.testing.assert_allclose(applied, actual[f, 0], rtol=0, atol=1e-11)
            rows.append(
                {
                    "instance_id": a["instance_id"],
                    "kind": item["witness_kind"],
                    "direction": name,
                    "start": start,
                    "contact": bool(item["collision"]),
                    "contact_sector": item["collision_sector"],
                    "preference": a.get("preference", 0),
                    "maximum_abs_normalized_steer": float(abs(targets[:, 1]).max()),
                    "saturated_decisions": int((abs(targets[:, 1]) >= 1 - 1e-6).sum()),
                    "native_decisions": len(at),
                    "physics_ticks": 5,
                    "maximum_abs_applied_wheel_angle_rad": float(
                        abs(actual[start : start + 5, 0, 1]).max()
                    ),
                    "maximum_abs_realized_wheel_angle_rad": float(
                        abs(raw[start + 1 : start + 6, 0, 5]).max()
                    ),
                }
            )
    table = pd.DataFrame(rows)
    if len(table) != material[
        "directional_instances"
    ] or table.instance_id.nunique() != len(selected):
        raise ValueError("Incomplete selected-direction enumeration")
    directory = folder / "materials"
    table.to_csv(directory / "executed_action_audit.csv", index=False)
    freeze(
        directory / "executed_action_audit.json",
        {
            "material_sha256": sha256(source),
            "csv_sha256": sha256(directory / "executed_action_audit.csv"),
            "cases": len(selected),
            "directions": len(table),
            "native_decisions": int(table.native_decisions.sum()),
            "saturated_decisions": int(table.saturated_decisions.sum()),
            "physics_steps_verified": int(table.physics_ticks.sum()),
            "verified": "Compared both native actions and all five filtered, bounded commands against verified direction traces.",
        },
    )


if __name__ == "__main__":
    audit()
