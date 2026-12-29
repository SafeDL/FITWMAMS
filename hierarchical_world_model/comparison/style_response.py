"""Reconstruct the forced highD cohort with one additional fixed-IDM control."""

import numpy as np
import pandas as pd

from hierarchical_world_model.comparison.deepening_figures import RESULTS

ROOT = RESULTS / "highD"
SOURCE = ROOT / "handover_deepening/seam_smooth"
ARCHIVE = SOURCE / "benchmark_a_windows.csv"
ROSTER = ROOT / "style_takeover/forced_switch_roster_test.csv"
REPLAY = SOURCE / "style_response.npz"
MODELS = ("fixed", "population", "individual")
GROUPS = ("recorded", *MODELS)


def rebuild():
    import torch

    from hierarchical_world_model.comparison.interaction_evidence import (
        continuation_cases,
    )

    torch.set_num_threads(1)
    roster, arrays = continuation_cases()
    arrays["window"] = roster.window.to_numpy(dtype=str)
    np.savez_compressed(REPLAY, **arrays)
    print(REPLAY)


def measure():
    roster = pd.read_csv(ROSTER).set_index("window", verify_integrity=True)
    archive = pd.read_csv(ARCHIVE)
    with np.load(REPLAY, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["window"], roster.index)
        assert len(roster) == 500 and roster.frame.eq(50).all()
        states = {k: saved[k] for k in GROUPS}
        gaps = pd.DataFrame(
            {k: saved[f"{k}_headway"] for k in GROUPS}, index=roster.index
        )
    speed = pd.DataFrame(
        {k: v[:, 1:, 3].mean(1) for k, v in states.items()}, index=roster.index
    )
    error = {}
    for k in MODELS:
        np.testing.assert_array_equal(states[k][:, 0], states["population"][:, 0])
        delta = states[k][:, :, :2] - states["recorded"][:, :, :2]
        error[k] = np.linalg.norm(delta, axis=-1)
    for name, prefix in [("individual", "B4-Full"), ("population", "既有规则基座")]:
        ref = (
            archive[archive.variant.str.startswith(prefix)]
            .set_index("window", verify_integrity=True)
            .loc[roster.index]
        )
        for observed, expected in [
            (error[name][:, 1:].mean(1), ref.ade_4s),
            (speed[name], ref.speed),
            (speed["recorded"], ref.human_speed),
            (gaps[name], ref.headway),
            (gaps["recorded"], ref.human_headway),
        ]:
            np.testing.assert_allclose(observed, expected, equal_nan=True, atol=1e-4)
        if name == "individual":
            social = ref[["e_soc", "abs_mu_change", "sigma", "prior_sigma"]]
            none = social[social.e_soc.eq(0)]
            assert len(none) == 45 and none.abs_mu_change.eq(0).all()
            np.testing.assert_array_equal(none.sigma, none.prior_sigma)
    lateral = pd.DataFrame(
        {k: v[:, -1, 1] - v[:, 0, 1] for k, v in states.items()}, index=roster.index
    )
    np.testing.assert_array_equal(
        lateral.recorded.abs().gt(2.5), roster.kind.eq("change")
    )
    return states, speed, gaps.dropna(), error, lateral, social


if __name__ == "__main__":
    rebuild()
