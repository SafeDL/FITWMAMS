"""核验冻结物理回放、前缀因果信号与风险分层。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ads.common.counterfactual_world import (
    CAUSAL_CLASSES,
    CELLS,
    RISK_BANDS,
    classify_risk_band,
    extract_causal_signals,
    flow_decoder_graph,
    integrated_world,
)
from ads.comparison.protocol import SEED
from ads.comparison.quota_scale import scales
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import style_benchmark_b as bench
from hierarchical_world_model.comparison import style_evaluation


@pytest.fixture
def panel_runtime(monkeypatch):
    panel = bench.mech.panel
    for key in ("domain", "planner", "assets", "threshold", "streams"):
        monkeypatch.setattr(panel, key, getattr(panel, key, None), raising=False)
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        try:
            yield panel
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("group", ["carl", "diffusion_planner", "exiD", "rounD", "inD"])
def test_frozen_integrated_scenarios(panel_runtime, group):
    panel = panel_runtime
    domain, _ = panel.GROUPS[group]
    cases, _ = bench.mech.source.inputs(group, include_outcomes=False)
    folder = fin.folder(domain)
    data = pd.read_csv(folder / f"{group}_scenarios.csv.gz")
    events = pd.read_csv(folder / f"{group}_events.csv.gz")
    planner = panel.joint.traffic.policy("Base") if domain == "rounD" else None
    with flow_decoder_graph(domain, planner), integrated_world(domain):
        for condition in ("cf_hop1 > 0 and collision", "triggers_hop2 > 0"):
            expected = data.query(condition).iloc[0]
            key = expected.instance
            item = bench.mech.source.load(domain, cases[key], expected.root)
            if domain == "highD":
                with style_evaluation.fixed_inference_batch(panel.joint.high.s):
                    (out,) = bench.mech.straight([item], "Base")
            else:
                (out,) = bench.mech.curved([item])
            result, trace, controller, _ = out
            assert result["instance"] == key
            for field in (
                "collision",
                "offroad",
                "world_valid_prefix",
                "physical_steps",
            ):
                assert result[field] == expected[field]
            assert len(trace["commands"]) == expected.physical_steps
            if domain == "rounD":
                assert controller.mode == "selective"
            signals = extract_causal_signals(
                domain,
                trace,
                controller,
                terminal_frame=result["physical_steps"],
                collision=result["collision"],
                offroad=result["offroad"],
            )
            assert signals["handover_count"] == expected.handovers
            assert signals["cf_triggers"] == expected.cf_triggers
            assert signals["npc_npc_collision"] == expected.npc_npc_collision
            paired = events[
                (events.instance == key) & (events.hop == 1) & events.paired
            ]
            assert signals["t_breach"] == min(paired.frame, default=-1)


def _signals(controller, end=20):
    return extract_causal_signals(
        "exiD", {}, controller, terminal_frame=end, collision=True, offroad=False
    )


def test_causal_prefix_and_mutually_exclusive_classes():
    assert len(CELLS) == len(set(CELLS)) == 12
    assert CELLS == [(b, c) for b in RISK_BANDS for c in CAUSAL_CLASSES]
    world = SimpleNamespace(
        takeovers=[
            {"frame": 5, "slot": 1, "source": 0, "hop": 1, "paired": False},
            {"frame": 10, "slot": 2, "source": 0, "hop": 1, "paired": True},
            {"frame": 15, "slot": 3, "source": 2, "hop": 2, "paired": True},
        ],
        styles={1: {"audit": (0.0, 1.0, 1.0, 0.0)}},
        collision_pairs=set(),
    )
    empty = _signals(world, 4)
    assert empty == _signals(None) == _signals(SimpleNamespace(takeovers=[]))
    assert empty["t_breach"] == empty["first_handover_frame"] == -1
    assert empty["events"] == [] and not empty["npc_npc_collision"]
    assert empty["breach_source"] == "none"
    assert empty["causal_class"] == "uninteractive_offroad"

    auxiliary = _signals(world, 5)
    assert auxiliary["t_breach"] == -1 and auxiliary["breach_source"] == "aux_handover"
    assert auxiliary["causal_class"] == "single_hop_counterfactual"
    assert not auxiliary["has_cascade"] and not auxiliary["has_social_evidence"]

    world.styles[2] = {"audit": (0.8, 1.0, 1.1, 0.2)}
    social = _signals(world, 10)
    assert social["causal_class"] == "social_game"
    assert social["breach_source"] == "paired_lcb"
    assert social["first_handover_frame"] == 5 and social["t_breach"] == 10
    assert social["max_e_soc"] == 0.8 and social["has_social_evidence"]
    assert social["max_hop"] == 1 and not social["has_cascade"]

    world.styles[3] = {"audit": (0.9, 1.0, 1.0, 0.0)}
    assert _signals(world, 5) == auxiliary
    world.collision_pairs.add((1, 2))
    cascade = _signals(world)
    assert cascade["causal_class"] == "cascade_two_hop"
    assert cascade["has_cascade"] and cascade["has_social_evidence"]
    assert cascade["t_breach"] == 10 and cascade["max_hop"] == 2
    assert cascade["handover_count"] == 3 and cascade["cf_triggers"] == 2
    assert cascade["npc_npc_collision"]
    world.takeovers.pop(1)
    assert _signals(world)["t_breach"] == -1


def test_highway_diagnostics_without_overlap_attribute():
    controller = SimpleNamespace(
        events=[
            {"batch": 0, "frame": 0, "slot": 1, "source": 0, "hop": 1, "paired": True}
        ],
        admission_frame=np.array([[0]]),
        styles={(0, 0): {"audit": (0.0, 1.0, 1.0, 0.0)}},
    )
    trace = {
        "commands": np.zeros((2, 3, 2)),
        "diagnostics": [{"collision_pairs": np.zeros((3, 3), bool)} for _ in range(2)],
    }
    trace["diagnostics"][1]["collision_pairs"][1, 2] = True
    for frame in (1, 2):
        signals = extract_causal_signals(
            "highD",
            trace,
            controller,
            terminal_frame=frame,
            collision=False,
            offroad=False,
        )
        assert signals["t_breach"] == 0
        assert signals["npc_npc_collision"] == (frame == 2)


@pytest.mark.parametrize("domain", fin.DOMAINS)
def test_frozen_risk_boundaries(domain):
    first, second, maximum, endpoint = scales(domain)["evt"]
    cases = [
        (np.nextafter(first, -np.inf), "below_B1", "B1"),
        (first, "B1", "B1"),
        (np.nextafter(first, np.inf), "B2", "B2"),
        (second, "B2", "B2"),
        (np.nextafter(second, np.inf), "B3", "B3"),
        (maximum, "B3", "B3"),
        (np.nextafter(maximum, np.inf), "extrapolation", "B3"),
    ]
    if np.isfinite(endpoint):
        cases.extend(
            [
                (np.nextafter(endpoint, -np.inf), "extrapolation", "B3"),
                (endpoint, "OOS", "B3"),
            ]
        )
    for risk, raw, band in cases:
        assert classify_risk_band(domain, risk) == {
            "risk_band_raw": raw,
            "risk_band": band,
        }
    with pytest.raises(ValueError):
        classify_risk_band(domain, np.nan)
