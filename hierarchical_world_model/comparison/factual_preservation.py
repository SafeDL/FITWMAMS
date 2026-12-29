"""Pair the frozen highD factual windows and regenerate one separate five-car example."""

import json

import numpy as np
import pandas as pd

from process_dataset.shared.interaction_retention import straight_intrusion
from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.safety_envelope_risk import (
    smoothmax_axis,
    trajectory_safety_envelope_risk_trace,
)
from tools.artifact_paths import PROJECT_ROOT
from tools.evt import GPDTailModel

WORLD = PROJECT_ROOT / "results/hierarchical_world_model/highD"
EVT = PROJECT_ROOT / "results/evt/highD"
CACHE = PROJECT_ROOT / "natural_dataset/highD/prepared/sequence_cache"
INTEGRATED = WORLD / "handover_deepening/integrated"
REPLAY = INTEGRATED / "factual_replay.csv"
MODES = ("recorded", "tracking", "autonomous", "neutral")
SLOTS = (0, 1, 2, 5, 6)
TIMES = np.arange(150) / 25
BASELINES = {
    "tracking": "全程参考轨迹跟踪（实录回放）",
    "autonomous": "全程自主背景交通",
}


def paired_windows():
    """Preserve the original equal-window ADE weighting, including all handovers."""
    ours = pd.read_csv(INTEGRATED / "factual.csv.gz").set_index(
        "window", verify_integrity=True
    )
    baseline = pd.read_csv(WORLD / "conformal_handover/factual_windows.csv.gz")
    result = ours[["recording", "switches", "ade"]].rename(columns={"ade": "neutral"})
    assert len(result) == 9841 and result.recording.nunique() == 9
    for key, method in BASELINES.items():
        rows = baseline[baseline.method == method].set_index(
            "window", verify_integrity=True
        )
        assert rows.index.sort_values().equals(ours.index.sort_values())
        columns = ["recording", "valid", "available", "npc"]
        pd.testing.assert_frame_equal(ours[columns], rows.loc[ours.index, columns])
        result[key] = rows.ade
    natural = pd.read_csv(
        EVT / "natural_segments.csv",
        usecols=[
            "segment_id",
            "recording_id",
            "event_risk",
            "peak_instant_offset",
            "num_slots_present_at_anchor",
        ],
    )
    natural["cache_index"] = natural.index
    aligned = natural.set_index("segment_id", verify_integrity=True).loc[ours.index]
    np.testing.assert_array_equal(aligned.recording_id, ours.recording)
    result = result.join(aligned.drop(columns="recording_id"), validate="one_to_one")
    assert np.isfinite(result.to_numpy()).all()
    model = GPDTailModel.from_dict(json.loads((EVT / "evt_model.json").read_text()))
    result["tail"] = result.event_risk > model.u
    return result


def cache(name):
    return np.load(CACHE / f"{name}.npy", mmap_mode="r")


def example(windows):
    """Most compact observed five-car tail scene with the ego bracketed in its lane."""
    candidates = windows[windows["tail"] & windows.num_slots_present_at_anchor.eq(4)]
    states, visible, size = map(
        cache, ("agent_states", "agent_valid", "vehicle_dimensions")
    )
    identities = cache("sequence_id")
    spans = {}
    for key, idx in candidates.cache_index.items():
        assert identities[idx] == key
        active = visible[idx, 24:174]
        slots = np.flatnonzero(active[0])
        if not {1, 2}.issubset(slots) or not active[:, slots].all():
            continue
        x = states[idx, 24:174, :, 0][:, slots]
        half = size[idx, slots, 0] / 2
        spans[key] = ((x + half).max(axis=1) - (x - half).min(axis=1)).max()
    key = min(spans, key=lambda k: (spans[k], k))
    idx = windows.at[key, "cache_index"]
    np.testing.assert_array_equal(np.flatnonzero(visible[idx, 24]), SLOTS)
    return key, size[idx, list(SLOTS)]


def risk(state, size):
    """Use the straight-road SEI convention on simulated or recorded trajectories."""
    yaw, speed = state[:, :, 2], state[:, :, 3]
    pose = np.dstack((state[:, :, :3], speed * np.cos(yaw), speed * np.sin(yaw)))
    pair = [
        straight_intrusion(pose[:, 0], pose[:, j], size[0], size[j])
        for j in range(1, len(size))
    ]
    instant = smoothmax_axis(pair, OPTIONS.pair_smooth_beta, axis=0)
    score = trajectory_safety_envelope_risk_trace(
        instant, options=OPTIONS, dt_seconds=0.04
    )
    return instant, score


def rebuild():
    """Only the example uses a supplementary zero-latent reference, never the cohort."""
    import torch

    from hierarchical_world_model.comparison.interaction_evidence import straight_case

    torch.set_num_threads(1)
    windows = paired_windows()
    key, size = example(windows)
    states, transfers, contacts, lengths, _ = straight_case(key, interventions=False)
    np.testing.assert_array_equal(lengths, size)
    assert not any(map(len, contacts.values())) and (transfers["neutral"] < 0).all()
    frames = []
    for mode, state in states.items():
        assert mode in MODES
        times = pd.DataFrame(
            {
                "window": key,
                "mode": mode,
                "time_s": TIMES,
                "reference": "observed"
                if mode == "recorded"
                else "supplemental_zero_latent",
            }
        )
        for j, slot in enumerate(SLOTS):
            for i, name in enumerate(("x_m", "y_m", "yaw_rad", "speed_mps")):
                times[f"slot{slot}_{name}"] = state[:, j, i]
        frames.append(times)
    table = pd.concat(frames, ignore_index=True)
    measure(windows, table)
    table.to_csv(REPLAY, index=False)
    print(REPLAY)


def measure(windows, table):
    key, size = example(windows)
    assert table.window.eq(key).all() and len(table) == len(MODES) * len(TIMES)
    fields = [
        f"slot{s}_{v}" for s in SLOTS for v in ("x_m", "y_m", "yaw_rad", "speed_mps")
    ]
    states, metrics = {}, {}
    for mode in MODES:
        group = table[table["mode"] == mode]
        np.testing.assert_allclose(group.time_s, TIMES)
        ref = "observed" if mode == "recorded" else "supplemental_zero_latent"
        assert group.reference.eq(ref).all()
        state = (
            group[fields].to_numpy(dtype=np.float32).reshape(len(TIMES), len(SLOTS), 4)
        )
        assert np.isfinite(state).all()
        states[mode] = state
        observed = states["recorded"]
        np.testing.assert_allclose(state[0, :, :2], observed[0, :, :2], atol=1e-5)
        # Raw position errors include both horizontal axes. Never recenter on the moving ego.
        error = np.linalg.norm(state[:, 1:, :2] - observed[:, 1:, :2], axis=2).mean(
            axis=1
        )
        instant, score = risk(state, size)
        metrics[mode] = pd.DataFrame(
            {"error_m": error, "instant": instant, "score": score}
        )
    for mode in ("neutral", "autonomous"):
        np.testing.assert_array_equal(states[mode][:, 0], states["tracking"][:, 0])
    np.testing.assert_array_equal(states["neutral"], states["tracking"])
    peak = int(windows.at[key, "peak_instant_offset"])
    assert metrics["recorded"].instant.idxmax() == peak
    np.testing.assert_allclose(
        metrics["recorded"].score.iloc[-1], windows.at[key, "event_risk"], atol=1e-6
    )
    idx = windows.at[key, "cache_index"]
    lanes = cache("map_polylines")[idx, :, 0][:, [1, 4]]
    # Only the ego carriageway is shown. Map y increases toward the median.
    lanes = lanes[(lanes[:, 1] > 0) & (lanes[:, 0] < 2)]
    assert len(lanes) == 3
    return states, metrics, size, lanes[lanes[:, 0].argsort()], peak


if __name__ == "__main__":
    rebuild()
