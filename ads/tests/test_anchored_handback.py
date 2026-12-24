from dataclasses import replace
from itertools import islice

import numpy as np
import pandas as pd
import pytest
import torch

from ads.carl.exiD import handback as native
from ads.common import handback_lqr
from ads.common.anchored_handback import (
    ONLINE_HANDBACK_CAP,
    SUPERVISIONS,
    AnchoredStudy,
    online_handback_gate,
    starts_at,
)
from ads.common.counterfactual_world import extract_causal_signals, integrated_world
from ads.common.handback import HORIZON, Intervention, Result
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_handback as pilot
from ads.comparison.physical_budget import Meter

FRAMES = tuple(range(0, HORIZON, 5))


@pytest.mark.parametrize("cap", (0, 1, 297, 298, 399, 2400, 6000))
def test_gate_bills_actual_steps_with_hard_cap(cap):
    steps = []

    def fail(spec):
        steps.append(101)
        return Result(101, "collision", 70, 1.0, "failed")

    gate = online_handback_gate(FRAMES, 105, fail, t_breach=64, cap=cap)
    assert gate.steps_spent == sum(steps) <= min(cap, ONLINE_HANDBACK_CAP)
    assert len(gate.trials) == len(steps)
    assert not gate.qualified_hb and gate.winner_record is None
    assert all(t["replay_steps"] == 0 for t in gate.trials)
    assert not steps if cap < 298 else steps


def test_breach_starts_and_fallback_respect_native_clock():
    assert starts_at(FRAMES, 110, 81) == (16, 14, 12)
    assert starts_at(FRAMES, 110, -1) == (19, 15)
    assert starts_at(FRAMES, 110, None) == (19, 14, 8)
    assert starts_at(FRAMES, 3, -1) == (0,)
    assert starts_at(FRAMES, 100, 100) == (19, 17, 15)
    assert starts_at(native.FRAMES, 66, 55) == (22, 20, 18)

    def fail(spec):
        return Result(103, "offroad", -1, 0.0, "same")

    fallback = online_handback_gate(FRAMES, 110, fail)
    assert fallback.anchor_mode == "fallback_offset"
    assert [(t["count"], t["start"], t["mode"]) for t in fallback.trials] == [
        (k, i, m)
        for k in (1, 2, 4)
        for i in (19, 15)
        for m in ("brake", "yield", "clear")
    ]


def test_stop_at_first_verified_return_and_reject_false_returns():
    invalid = [
        Result(149, "background", 85, 1, "background"),
        Result(149, "safe", -1, 1, "no_return"),
        Result(149, "safe", 149, 1, "at_terminal"),
    ]
    winner = Result(149, "safe", 75, 1, "returned")
    results = iter([*invalid, winner, winner])
    gate = online_handback_gate(FRAMES, 110, lambda _: next(results), t_breach=81)
    assert gate.qualified_hb and gate.anchor_mode == "breach"
    assert gate.steps_spent == 5 * 149
    assert gate.winner_spec == Intervention(14, 1, "brake")
    assert gate.winner_record is winner
    assert gate.trials[-1]["replay_steps"] == 149
    assert gate.steps_spent == sum(t["steps"] + t["replay_steps"] for t in gate.trials)


@pytest.mark.parametrize(
    "change",
    (
        {"steps": 148},
        {"energy": 2},
        {"digest": "different"},
        {"returned": 91},
        {"reason": "offroad"},
    ),
)
def test_gate_rejects_nonidentical_replays(change):
    first = Result(149, "safe", 90, 1.0, "locked")
    results = iter((first, replace(first, **change)))
    with pytest.raises(ValueError, match="复验不一致"):
        online_handback_gate(FRAMES, 110, lambda _: next(results), t_breach=85)


def test_local_refinement_rechecks_without_safe_full_teacher():
    def run(spec):
        ok = spec.mode == "yield" and spec.count in (3, 4, 8)
        returned = -1 if spec.full else FRAMES[spec.start + spec.count]
        return Result(
            149 if ok else 132,
            "safe" if ok else "collision",
            returned,
            spec.strength**2 * spec.count,
            "same",
        )

    study = AnchoredStudy(FRAMES, 132, run, anchor_frame=80).run()
    assert study.starts == (16, 14, 12)
    assert study.reason("full_teacher") == "no_full_teacher"
    assert study.reason("fixed_k1") == "post_handback_relapse"
    assert study.winners["fixed_k4"][1].count == 4
    assert study.winners["minimal_k_star"][1] == Intervention(11, 3, "yield", 0.25)
    assert study.audit == {"first": False, "last": False}
    assert study.cost == 132 + sum(
        r["steps"] + r["replay_steps"] for r in study.records.values()
    )
    censored = AnchoredStudy(FRAMES, 132, run, cap=132 + 297).run()
    assert censored.cost == 132 and not censored.records
    assert censored.reason("minimal_k_star") == "budget_censored"


def test_tracks_keep_entire_support_and_intersection():
    rows = []
    for i, label in enumerate(SUPERVISIONS):
        for j in range(i + 2):
            for key in ("one", "two"):
                rows.append(
                    {
                        "root_id": j,
                        "instance_id": f"{j}_{key}",
                        "supervision": label,
                        "found": True,
                        "mode_selection": "anchored",
                        "Q_hb": True,
                    }
                )
    rows.append(dict(rows[0], root_id=100, instance_id="not_verified", Q_hb=False))
    rows.append(
        dict(rows[0], root_id=101, instance_id="control", mode_selection="unanchored")
    )
    roster = pilot.select_tracks(pd.DataFrame(rows))
    assert not roster.duplicated(["model", "root_id"]).any()
    assert roster.model.nunique() == 9
    for i, label in enumerate(SUPERVISIONS):
        pool = roster[roster.model == "full_coverage_" + label]
        assert set(pool.root_id) == set(range(i + 2))
        shared = roster[roster.model == "common_support_" + label]
        assert set(shared.root_id) == {0, 1}
    normal = roster[roster.model == "full_coverage_minimal_k_star"]
    seam = roster[roster.model == "full_coverage_minimal_k_star_seam"]
    assert seam.instance_id.tolist() == normal.instance_id.tolist()


def test_seam_term_keeps_post_return_draw(monkeypatch):
    calls = []

    def loss(net, pool, samples, assets):
        calls.append(samples)
        return 2.0

    monkeypatch.setattr(pilot.training, "loss", loss)
    pool = [({"actor": np.zeros((9, 2))}, 4), ({"actor": np.zeros((6, 2))}, 1)]
    samples = [(0, 2, 7), (1, 0, 4)]
    value = pilot.correction_loss(None, pool, samples, None, seam=True)
    assert value == 2.0 + 2.0 * pilot.SEAM_WEIGHT
    assert calls == [samples, [(0, 4, -1), (1, 1, -1)]]


def test_real_exid_bitwise_replay_with_physical_meter():
    search = pilot.search
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        obs = search.Observations("exiD", search.WORLD)
        assets = search.world_assets(obs)
        student = search.CaRLLanelet("cpu", checkpoint=search.frozen_weights())
        item = next(islice(pilot.route_challenge.entries("exiD"), 1, 2))
        meter = Meter(3 * HORIZON)
        with integrated_world("exiD"), meter.monitor(native.CurvedWorld):
            meter.stage = "ads"
            trial = native.Experiment(item, assets, student)
            world = trial.base
            signals = extract_causal_signals(
                "exiD",
                {},
                world,
                terminal_frame=world.frame,
                collision=world.first_contact_frame[0] >= 0,
                offroad=world.offroad[0],
            )
            assert 0 <= signals["t_breach"] < world.frame
            start = starts_at(native.FRAMES, world.frame, signals["t_breach"])[0]
            meter.stage = "witness"
            spec = Intervention(start, 1, "brake")
            first, repeat = trial.execute(spec), trial.execute(spec)
        assert meter.paid["ads"] == world.frame
        assert meter.paid["witness"] == first.steps + repeat.steps
        assert replace(first, trace=None) == replace(repeat, trace=None)
        assert first.returned == native.FRAMES[start + 1]
        for key, values in first.trace.items():
            assert values.tobytes() == repeat.trace[key].tobytes()
    finally:
        torch.set_num_threads(threads)


def test_pilot_breakdown_counts_only_valid_pairs_and_uncensored_diagnostics():
    model = "full_coverage_minimal_k_star"
    rows = []
    for name in ("Base", "full_coverage_fixed_k1", model):
        for i in range(4):
            collision = i in (0, 1) and name != model
            offroad = i == 2 and name == model
            rows.append(
                {
                    "model": name,
                    "instance_id": i,
                    "diagnostic_steps": 100 if name == "Base" else 0,
                    "diagnostic_count": 2 if name == "Base" and i < 2 else 0,
                    "diagnostic_censored": i == 1,
                    "world_valid_prefix": i != 1 or name != model,
                    "physical_steps": 149,
                    "progress_m": 35 if name == model else 31,
                    "violation": collision or offroad,
                    "collision": collision,
                    "offroad": offroad,
                }
            )
    roster = pd.DataFrame([{"model": model, "root_id": "training"}])
    row = pilot.summarize(pd.DataFrame(rows), roster).set_index("model").loc[model]
    assert row.background_invalid == 1 and row.valid_pairs == 3
    assert (
        row.multistep_interaction_collisions
        == row.multistep_safe_while_single_collides
        == 1
    )
    assert row.common_safe == 1 and row.progress_delta_m == 4
    assert row.collision_net == -1 and row.offroad_net == 1 and row.violation_net == 0


def test_anchor_yield_is_per_unique_seed_and_cost_includes_unsolved_cases():
    choices = pd.DataFrame(
        {
            "mode_selection": ["anchored"] * 3,
            "supervision": ["minimal_k_star"] * 3,
            "physical_steps": [2500, 2500, 5000],
            "root_id": ["same", "same", "other"],
            "found": [True, True, False],
            "failure_reason": ["qualified", "qualified", "post_handback_relapse"],
            "collision": [True, True, False],
            "offroad": [False, False, True],
        }
    )
    result = pilot.ablation(choices).set_index("failure")
    assert result.loc["all", "physical_steps"] == 10000
    assert result.loc["all", "roots_per_10000_steps"] == 1
    assert result.loc["offroad", "post_handback_relapse"] == 1


@pytest.mark.parametrize("collision_frame", [None, 48])
def test_ring_replay_stops_on_collision_or_final_physical_step(
    monkeypatch, collision_frame
):
    class World:
        frame = 0
        assets = None

        def step(self, action, *, external):
            assert action == (0, 0) and external and self.frame < HORIZON
            self.frame += 1
            return self.frame != collision_frame

    meta = {
        "policy_mode": "development",
        "policy_seed": pilot.SEED,
        "policy_random_id": "ring",
    }
    monkeypatch.setattr(handback_lqr.Experiment, "world", lambda self: World())
    replay = discovery.RingReplay((meta, None, None), None, World())
    meter = Meter(HORIZON)
    meter.stage = "witness"
    with meter.monitor(World):
        world = replay.world()
        active = True
        while active:
            active = world.step((0, 0), external=True)
    assert world.frame == meter.paid["witness"] == (collision_frame or HORIZON)
