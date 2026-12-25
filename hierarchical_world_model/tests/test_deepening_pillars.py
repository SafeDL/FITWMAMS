"""Contracts for four-pillar metrics (JSD, WOSAC NLL, rank correlation)."""

import numpy as np
import pytest

from hierarchical_world_model.comparison import deepening_pillars as pillars


def test_highway_forced_handover_matches_frozen_features():
    domain = "highD"
    roster = pillars.dc.benchmark_roster(domain, pillars.dc.recording_split(domain))
    jobs = next(iter(pillars.dc.benchmark_batches(domain, roster)))
    actual = pillars._forced_features_worker((domain, jobs, "final"))
    assert actual.shape == (len(jobs) * 100, len(pillars.FEATURE_NAMES))
    with np.load(pillars.folder(domain) / "bench_a_final_features.npz") as frozen:
        np.testing.assert_allclose(actual, frozen["features"][:len(actual)], rtol=1e-6, atol=1e-6)


def test_distribution_metrics_identity_and_divergence():
    rng = np.random.default_rng(20260926)
    ref = np.column_stack(
        (
            rng.normal(12.0, 2.0, 2000),
            rng.normal(0.0, 1.0, 2000),
            rng.normal(0.0, 3.0, 2000),
            rng.uniform(0.5, 4.0, 2000),
            rng.uniform(0.0, 1.0, 2000),
        )
    )
    same = pillars.distribution_metrics(ref, ref)
    assert same["mean_jsd_5d"] == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(same["wosac_nll_5d"]) and same["wosac_nll_5d"] > 0

    shifted = ref.copy()
    shifted[:, 0] += 10.0
    diff = pillars.distribution_metrics(ref, shifted)
    assert 0.0 < diff["jsd_speed"] <= 1.0
    assert diff["mean_jsd_5d"] > same["mean_jsd_5d"]
    assert diff["wosac_nll_5d"] > same["wosac_nll_5d"]


def test_rank_metrics_exact():
    kt, sr = pillars.rank_metrics([1, 2, 3, 4], [10, 20, 30, 40])
    assert kt == pytest.approx(1.0) and sr == pytest.approx(1.0)
    kt_rev, sr_rev = pillars.rank_metrics([1, 2, 3, 4], [40, 30, 20, 10])
    assert kt_rev == pytest.approx(-1.0) and sr_rev == pytest.approx(-1.0)
    kt_eq, sr_eq = pillars.rank_metrics([0.2, 0.2, 0.2], [0.2, 0.2, 0.2])
    assert kt_eq == pytest.approx(1.0) and sr_eq == pytest.approx(1.0)


def test_ego_stimulus_cmd_bounds():
    assert pillars._ego_stimulus_cmd("highD", None, 39, 40, "brake", -3.0) is None
    assert pillars._ego_stimulus_cmd("highD", None, 70, 40, "brake", -3.0) is None
    a, d = pillars._ego_stimulus_cmd("highD", None, 45, 40, "brake", -3.0)
    assert a == pytest.approx(-3.0) and d == 0.0
    # Cosine lateral pulse integrates to ~0 velocity net over full 30-tick ramp
    accs = [pillars._ego_stimulus_cmd("highD", None, 40 + k, 40, "lateral_cutin", 1.2, 1.0)[1] for k in range(30)]
    assert abs(np.sum(accs)) < 1e-6


def test_consolidate_pillar4_merges_shards_and_rejects_duplicates(tmp_path, monkeypatch):
    import pandas as pd

    modes = (pillars.MODE_REPLAY, pillars.MODE_AUTO, pillars.MODE_LITSIM, pillars.MODE_FINAL)
    out_dir = tmp_path / "out"
    dom_dirs = {d: tmp_path / d for d in ("highD", "exiD", "rounD", "inD")}
    for p in dom_dirs.values():
        p.mkdir(parents=True)
    monkeypatch.setattr(pillars, "folder", lambda d: dom_dirs[d])
    monkeypatch.setattr(pillars, "OUT", out_dir)

    def make_rows(domain, group, planner, ckpts):
        return [
            dict(
                domain=domain,
                group=group,
                planner=planner,
                checkpoint=ck,
                world_mode=mode,
                scenarios=8,
                violation_rate=0.1 * (ci + 1),
                collision_rate=0.05 * (ci + 1),
                offroad_rate=0.0,
                collisions=ci,
                offroad=0,
                violations=ci,
                mean_progress_m=10.0,
                npc_npc_collisions=0,
                background_invalid=0,
                handovers=1,
                elapsed_s=189.41713979502677,
                protocol_scope=pillars.SCOPE,
            )
            for ci, (ck, _) in enumerate(ckpts)
            for mode in modes
        ]

    specs = (
        ("highD", "diffusion_planner", "Diffusion Planner", pillars.HIGHD_DP_CHECKPOINTS),
        ("exiD", "exiD", "CaRL", pillars.EXID_CHECKPOINTS),
        ("rounD", "rounD", "Flow-Planner", pillars.ROUND_CHECKPOINTS),
        ("inD", "inD", "VectorPlanner", pillars.IND_CHECKPOINTS),
    )
    for dom, grp, pl, ckpts in specs:
        mid = len(ckpts) // 2
        pd.DataFrame(make_rows(dom, grp, pl, ckpts[:mid])).to_csv(dom_dirs[dom] / f"{grp}_pillar4_shard_0.csv", index=False)
        pd.DataFrame(make_rows(dom, grp, pl, ckpts[mid:])).to_csv(dom_dirs[dom] / f"{grp}_pillar4_shard_1.csv", index=False)

    pillars.consolidate_pillar4()
    outcomes = pd.read_csv(out_dir / "pillar4_planner_outcomes.csv")
    assert len(outcomes) == 19 * 4
    rk = pd.read_csv(out_dir / "pillar4_ranking_consistency.csv")
    assert len(rk) == 4 * 6
    assert (rk["kendall_tau_violation"] == 1.0).all()

    output = out_dir / "pillar4_planner_outcomes.csv"
    original = output.read_bytes()
    assert b"189.41713979502677" in original
    for directory in dom_dirs.values():
        for shard in directory.glob("*_pillar4_shard_*.csv"):
            shard.unlink()
    pillars.consolidate_pillar4()
    assert output.read_bytes() == original

    merged = dom_dirs["rounD"] / "rounD_pillar4.csv"
    saved = merged.read_text()
    merged.write_text(saved.replace("Official", "unknown", 1))
    with pytest.raises(ValueError, match="rounD"):
        pillars.consolidate_pillar4()
    merged.write_text(saved)

    # Duplicate shard row must raise ValueError
    dup = pd.read_csv(merged)
    pd.concat([dup, dup.iloc[:1]]).to_csv(dom_dirs["rounD"] / "rounD_pillar4_shard_dup.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate Pillar 4"):
        pillars.consolidate_pillar4()
