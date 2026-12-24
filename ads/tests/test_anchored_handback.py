from dataclasses import replace
from itertools import islice

import pytest
import torch

from ads.carl.exiD import handback as native
from ads.carl.exiD import highway_search
from ads.common import handback_lqr
from ads.common.anchored_handback import (
    ONLINE_HANDBACK_CAP,
    AnchoredStudy,
    online_handback_gate,
    starts_at,
)
from ads.common.counterfactual_world import extract_causal_signals, integrated_world
from ads.common.handback import HORIZON, Intervention, Result
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import route_challenge
from ads.comparison.physical_budget import Meter
from ads.comparison.protocol import SEED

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


def test_real_exid_bitwise_replay_with_physical_meter():
    search = highway_search
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        obs = search.Observations("exiD", search.WORLD)
        assets = search.world_assets(obs)
        student = search.CaRLLanelet("cpu", checkpoint=search.frozen_weights())
        item = next(islice(route_challenge.entries("exiD"), 1, 2))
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
        "policy_seed": SEED,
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
