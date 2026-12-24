"""Separate retained natural pairs, proposal rejection and within-root changes after handover."""

from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.highD.continuation_modes import OUT, audit, modes
from ads.comparison.highD.initial_context import OUT as EVALUATION
from process_dataset.shared.contact_time import distance, ttc
from process_dataset.shared.safety_envelope_risk import oriented_pair_intrusion


def source():
    root = Path("results/evt/highD")
    tail = pd.read_csv(root / "event_bank/events.csv").query("evt_tail")
    naturals = (
        pd.read_csv(root / "natural_segments.csv")
        .set_index("segment_id", verify_integrity=True)
        .loc[tail.event_id]
        .copy()
    )
    naturals["peak_present"] = [
        r.peak_neighbor_id == getattr(r, r.peak_slot_name + "_id")
        for r in naturals.itertuples()
    ]
    assert len(naturals) == 2964
    naturals.groupby(["recording_id", "peak_slot_name"]).agg(
        tail=("peak_neighbor_id", "size"),
        tracked=("peak_present", "sum"),
        higher_omitted=("untracked_risk_exceeds_tracked_peak", "sum"),
    ).to_csv(EVALUATION / "peak_pairs.csv")
    print(naturals[["peak_present", "untracked_risk_exceeds_tracked_peak"]].sum())
    rejects = pd.read_csv(EVALUATION / "context_rejections.csv.gz")
    x = (
        rejects.groupby(["ads", "panel", "reasons"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    actual = x.groupby(["ads", "panel"]).n.sum()
    initial = pd.read_csv(EVALUATION / "probe_intake.csv").set_index(["ads", "panel"])
    assert (actual == (initial.attempted - initial.accepted).sort_index()).all()
    x.to_csv(EVALUATION / "proposal_losses.csv", index=False)


def pair(states, dims, slot):
    two = states[:, [0, slot]].astype(float)
    angle = np.arctan2(two[:, :, 3], two[:, :, 2])
    pose = np.concatenate([two[:, :, :2], angle[:, :, None], two[:, :, 2:4]], axis=2)
    a, b = pose[:, 0], pose[:, 1]
    size = dims[0], dims[slot]
    return {
        "gap": distance(a, b, *size),
        "ttc": ttc(a, b, *size),
        "intrusion": oriented_pair_intrusion(a, size[0], b, size[1]),
    }


def changes():
    streams = (
        pd.read_csv(modes.DEST / "streams.csv")
        .query("panel=='mechanism'")
        .set_index("instance", drop=False)
    )
    rows = []
    for file in sorted((OUT / "traces").glob("Base_Emp_*.pkl.gz")):
        groups = [
            sorted(
                pd.read_pickle(file.with_name(file.name.replace("Emp", m))),
                key=lambda e: e[0]["instance"],
            )
            for m in ("Emp", "Nom", "Det")
        ]
        for block in zip(*groups, strict=True):
            uid = block[0][0]["instance"]
            assert all(r["instance"] == uid for r, _, _ in block)
            event = audit.load_case(streams.loc[uid].to_dict()).event
            n = min(r["steps"] - int(r["violation"]) for r, _, _ in block)
            hit = np.stack([s["takeover_started"][:n] for _, _, s in block])
            for j in np.flatnonzero(hit.any((0, 1))):
                start = np.flatnonzero(hit[:, :, j].any(0))[0]
                stop = min(start + 25, n)
                for k, (r, state, _) in enumerate(block):
                    data = pair(
                        state[start : stop + 1], event.vehicle_dimensions, j + 1
                    )
                    tt = data["ttc"]
                    handover = np.flatnonzero(hit[k, :, j])
                    rows.append(
                        {
                            "instance": uid,
                            "mode": r["mode"],
                            "slot": j + 1,
                            "start": start,
                            "end": stop,
                            "handover": handover[0] if len(handover) else -1,
                            "frames": stop - start,
                            "violation": r["violation"],
                            "gap": data["gap"][0],
                            "min_gap": data["gap"][1:].min(),
                            "gap_change": data["gap"][-1] - data["gap"][0],
                            "ttc": tt[0],
                            "min_ttc": tt[1:].min(),
                            "risk": data["intrusion"][0],
                            "peak_risk": data["intrusion"][1:].max(),
                            "risk_change": data["intrusion"][-1] - data["intrusion"][0],
                        }
                    )
    df = pd.DataFrame(rows)
    assert not df.duplicated(["instance", "slot", "mode"]).any()
    df.to_csv(OUT / "paired_handover.csv.gz", index=False)
    print(
        df.groupby("mode").agg(
            {
                "instance": "nunique",
                "frames": "mean",
                "gap_change": "mean",
                "risk_change": "mean",
                "peak_risk": "mean",
            }
        )
    )


if __name__ == "__main__":
    source()
    changes()
