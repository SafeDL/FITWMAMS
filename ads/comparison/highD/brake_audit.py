"""Check cold-start forecasts, visible actors and braking in the frozen Val panel."""

import json
from itertools import islice

import numpy as np
import pandas as pd
import torch

from ads.comparison.highD.continuation_modes import OUT
from ads.comparison.protocol import sha256
from hierarchical_world_model.comparison import working_points as wp
from hierarchical_world_model.src.error_trajectories import (
    GROUPS,
    MODEL_PATH,
    STEPS,
    ErrorTrajectoryBank,
)
from hierarchical_world_model.src.motion import motion_forecast


def predictions(log, visible, bank):
    times = torch.arange(1, STEPS + 1) * 0.04
    for f in (0, 25, 50, 75, 100):
        history = torch.tensor(log[None, max(0, f - 5) : f + 1], dtype=torch.float32)
        valid = torch.tensor(visible[None, max(0, f - 5) : f + 1], dtype=torch.bool)
        pos, _ = motion_forecast(
            history[:, -1], None, None, times, history=history, history_valid=valid
        )
        ego = log[f, 0]
        braking = f > 0 and (ego[2] - log[f - 1, 0, 2]) / 0.04 < -0.5
        lateral = abs(ego[3]) > 0.15
        group = int(braking) + 2 * int(lateral) if f else 4 + int(lateral)
        error = log[f + 1 : f + 1 + STEPS, 0, 0] - pos[0, :, 0, 0].numpy()
        for side in range(2):
            correction = bank[group, side, :, :, 0]
            yield {
                "frame": f,
                "group": GROUPS[group],
                "side": side,
                "observed_dx_error": error[-1],
                "nominal_mae": np.abs(error).mean(),
                "corrected_mae": np.abs(error - correction.mean(0)).mean(),
                "in_range": correction[:, -1].min()
                <= error[-1]
                <= correction[:, -1].max(),
            }


def main():
    torch.set_num_threads(1)
    root = wp.folder("highD")

    def read(name):
        return json.loads((root.parent / "bridge" / (name + ".json")).read_text())

    for name in ("calibration", "npc_calibration"):
        spec = read(name)
        assert spec["fit_split"] == "train" and not spec["test_used"]
    assert spec["selection_split"] == "val"
    assert read("verification")["error_bank_sha256"] == sha256(MODEL_PATH)
    bank = ErrorTrajectoryBank.load(MODEL_PATH).samples.numpy()
    items = list(islice((r for r in wp.high_inputs("val") if r["stim"]), 64))
    panel = pd.read_csv(root / "calibration_windows.csv")
    assert list(panel.window.unique()) == [r["window"] for r in items]
    _, aa, rr, *_ = wp.bridge._DATA
    omitted = pd.read_csv(
        "results/evt/highD/natural_segments.csv",
        usecols=["segment_id", "num_untracked_candidates"],
    ).set_index("segment_id")
    records = []
    for item in items:
        r = rr[item["index"]]
        log = aa["agent_states"][r, 24:174]
        visible = aa["agent_valid"][r, 24:174]
        assert visible[:, 0].all()
        for obs in predictions(log, visible, bank):
            records.append(
                dict(window=item["window"], recording=item["recording_id"], **obs)
            )
    pred = pd.DataFrame(records)
    pred.to_csv(OUT / "val_forecast.csv", index=False)
    print(
        pred.groupby(["group", "side"]).agg(
            {
                "in_range": ["count", "mean"],
                "nominal_mae": "mean",
                "corrected_mae": "mean",
            }
        )
    )
    grid = pd.read_csv(root / "thresholds.csv")
    det = grid.loc[grid.selected, "threshold"].item()
    rows = []
    for mode in ("Det", "Nom", "Emp"):
        neutral, stimulated = (
            wp.high_run(items, mode, active, det) for active in (False, True)
        )
        for item, base, change in zip(items, neutral, stimulated, strict=True):
            idx = rr[item["index"]]
            slots = item["slots"]
            valid = aa["agent_valid"][idx, 24:174]
            for field in ("full_state", "active", "action", "owned"):
                n = 25 + int(field in ("full_state", "active"))
                np.testing.assert_array_equal(
                    getattr(base, field)[:n], getattr(change, field)[:n]
                )
            for active, tr in enumerate((base, change)):
                end = wp.b.first(tr.contact)
                end = 149 if end is None else end
                dv = np.diff(tr.states[: end + 1, 1:, 3], axis=0)
                ade = np.linalg.norm(
                    tr.states[: end + 1, 1:, :2]
                    - aa["agent_states"][idx, 24 : 25 + end][:, slots[1:], :2],
                    axis=-1,
                )
                support = valid[: end + 1, slots[1:]]
                rows.append(
                    {
                        "mode": mode,
                        "window": item["window"],
                        "recording": item["recording_id"],
                        "script": active,
                        "maneuver": item["stim"][0],
                        "context": item["stim"][1],
                        "omitted": omitted.at[
                            item["window"], "num_untracked_candidates"
                        ],
                        "late": (valid.any(0) & ~valid[0]).sum(),
                        "lost": (valid[0] & ~valid.all(0)).sum(),
                        "npc": len(slots) - 1,
                        "steps": end,
                        "observed": support.sum(),
                        "ade": np.nan if active else ade[support].mean(),
                        "switched": tr.owned[:end].any(0).sum(),
                        "limit_steps": (dv <= -0.3196).sum(),
                        "jump": ((dv < -0.3204) | (dv > 0.1604)).sum(),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "val_control.csv", index=False)
    print(
        result.groupby(["mode", "script"])
        .agg(
            {
                "npc": "sum",
                "switched": "sum",
                "limit_steps": "sum",
                "jump": "sum",
                "ade": "mean",
                "late": "sum",
                "lost": "sum",
                "omitted": "sum",
            }
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
