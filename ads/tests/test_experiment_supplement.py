"""Invariants for conditional generation, paired intervention and braking checks."""

import numpy as np
import pytest
import torch

from ads.comparison.highD.brake_trial import acceleration, preservation
from hierarchical_world_model.comparison.branches import START, Trace, compare, strata
from normalizing_flow.rounD.matched import (
    DIM,
    M_DIM,
    ROOT,
    SLOTS,
    WIDTHS,
    ConditionalStage,
)
from normalizing_flow.rounD.staged_flow import StagedFlow


def test_equal_flow_budget():
    joint = ConditionalStage(SLOTS, DIM, M_DIM, ROOT, widths=WIDTHS)
    assert sum(p.numel() for p in joint.parameters()) == sum(
        p.numel() for p in StagedFlow().parameters()
    )


def test_omitted_context_overrides_empty_corridor():
    state = np.zeros((2, 4))
    state[1, 1] = 8.0
    assert list(strata(state, np.array([True, False]), True)) == [
        ("free", "unknown", 0)
    ]


def trace():
    state = np.zeros((150, 2, 4))
    state[:, 1, 0] = 80
    return Trace(
        state,
        np.ones((150, 2), bool),
        np.zeros((149, 1, 2)),
        np.zeros((149, 1), bool),
        np.zeros(149, bool),
        np.zeros((149, 2), bool),
        state,
    )


def test_prefix_boundary_and_far_false_positive():
    a, b = trace(), trace()
    size = np.ones((2, 2))
    b.owned[START:, 0] = True
    (row,) = compare({}, "selective", a, b, size)
    assert (
        row["group"] == "far"
        and row["extra_ownership"] == START
        and row["constraint"] is None
    )
    b.owned[START - 1, 0] = True
    with pytest.raises(ValueError, match="Prefix mismatch"):
        compare({}, "selective", a, b, size)
    b.owned[START - 1, 0] = False
    b.states[START, 0, 0] = 0.001
    with pytest.raises(ValueError, match="Prefix mismatch"):
        compare({}, "selective", a, b, size)


def test_tracker_acceleration_and_one_sided_gradient():
    prediction = torch.tensor(
        [[[1.0, 0.0, 1.0, 0.0]], [[0.1, 0.0, 1.0, 0.0]], [[2.0, 0.0, 1.0, 0.0]]]
    )
    actual = acceleration(prediction, torch.ones(3), torch.full((3,), 12.0))
    torch.testing.assert_close(actual, torch.tensor([-3.0, -8.0, 4.0]))
    actual.requires_grad_()
    preservation(actual, torch.tensor([-4.0, -6.0, 4.0])).backward()
    assert actual.grad[0] > 0 and actual.grad[1:].eq(0).all()


def test_contact_censors_response_but_preserves_exit_flags():
    a, b = trace(), trace()
    b.contact[START + 1] = True
    b.offroad[START, 0] = True
    b.owned[START + 1 :, 0] = True
    b.action[START + 1 :, 0, 0] = 2
    (row,) = compare({}, "selective", a, b, np.ones((2, 2)))
    assert row["exit_by_contact"] and not row["baseline_ego_offroad"]
    assert row["extra_ownership"] is None and row["action"] is None


def test_reference_only_move_removed_without_redistributing_joint():
    from ads.vector_planner.inD.effective_search import BLOCKS, EffectiveSearch

    for arm in ("adaptive", "uniform"):
        state = EffectiveSearch(arm, np.random.default_rng(1))
        for phase in ("progress", "terminal"):
            p = state.weights(phase)
            assert set(p) == {*BLOCKS, "joint"}
            assert p["joint"] == 0.2 and "reference" not in p
            for move in BLOCKS:
                assert p[move] == pytest.approx(0.8 / 3.0)
            for _ in range(8 if state.adaptive else 0):
                state.alloc.record(phase, "knots", utility=2.0, complete_cost_s=0.1)
            q = state.weights(phase)
            assert q["joint"] == 0.2 and sum(q.values()) == pytest.approx(1.0)
            assert (q["knots"] > p["knots"]) == (arm == "adaptive")
        assert state.next(np.random.default_rng(2), 1)[3] == "fresh"


def test_student_supervises_only_the_executable_braking_command():
    from ads.comparison.highD.brake_trial import requests
    from ads.comparison.highD.student_fit import penalty

    prediction = torch.tensor(
        [[[2.0, 0.0, 1.0, 0.0]], [[12.0, 0.0, 1.0, 0.0]], [[0.9, 0.0, 1.0, 0.0]]],
        requires_grad=True,
    )
    offset = torch.ones(3)
    speed = torch.full((3,), 10.0)
    base = torch.full((3,), -4.0)
    raw, request = requests(prediction, offset, speed)
    assert raw[1] > 100
    torch.testing.assert_close(
        request.clamp(-8.0, 4.0), acceleration(prediction, offset, speed)
    )
    loss = penalty(request, base)
    torch.testing.assert_close(
        loss, preservation(acceleration(prediction, offset, speed), base)
    )
    (gradient,) = torch.autograd.grad(loss, prediction)
    assert gradient[:2].eq(0).all()
    assert gradient[2, 0, 0] > 0


def test_b_is_the_only_repair_and_new_training_visits_every_seed():
    from ads.comparison.highD import student_fit, student_gate

    assert set(student_gate.checkpoints()) == {"base", "B"}
    batches = student_fit.schedule()
    assert len(batches) == 63 and len(batches[-1]) == 4
    order = np.concatenate(batches)
    np.testing.assert_array_equal(np.sort(order), np.arange(500))
    np.testing.assert_array_equal(order, np.concatenate(student_fit.schedule()))


def test_b_training_extension_binds_purpose_draw_and_identity(monkeypatch):
    import pandas as pd

    from ads.common.instances import GeneratedSource, json_hash
    from ads.common.randomness import named_stream
    from ads.comparison.highD import student_stream as stream

    assets = {"world_implementation": "test"}
    monkeypatch.setattr(stream, "SHARDS", [4])
    monkeypatch.setattr(stream, "SHARD_SIZE", 2)
    monkeypatch.setattr(stream, "load_world", lambda _: (None, None, None, assets))
    number = named_stream(stream.NAME, 4)
    source = GeneratedSource(
        None, assets, master_seed=stream.SEED, purpose="repair", stream=number
    )
    draws = [0, 3]
    table = pd.DataFrame(
        {
            "panel": "training",
            "stream": number,
            "draw": draws,
            "instance": ["a", "b"],
            "root": [source.prior_identity(i)[1] for i in draws],
            "exogenous": ["c", "d"],
            "physical": ["e", "f"],
            "assets": json_hash(assets),
        }
    )
    stream.check_extension(table, set())
    for col in ["instance", "root", "exogenous", "physical"]:
        with pytest.raises(ValueError):
            stream.check_extension(table, {table[col].iat[1]})
    for changed in (
        table.iloc[::-1],
        table.assign(panel="tail"),
        table.assign(draw=[0, 4]),
        table.assign(stream=number + 1),
        table.assign(assets="previous"),
        table.assign(physical="repeated"),
    ):
        with pytest.raises(ValueError):
            stream.check_extension(changed, set())


def test_b_selection_requires_complete_matched_replays(monkeypatch):
    import pandas as pd

    from ads.comparison.highD import student_fit

    monkeypatch.setattr(student_fit, "TARGET", 2)
    roster = pd.DataFrame(
        {
            "panel": "training",
            "root": list("abcd"),
            "instance": list("abcd"),
        }
    )
    rows = roster.assign(
        accepted=[False, True, True, True],
        frame=5,
        steps=144,
        aligned=True,
        progress_m=10,
        replays=2,
        acceleration=-3.0,
        executed=-3.0,
        release=1.0,
        features=roster.instance + ".npz",
    )
    assert student_fit.selected(rows, roster).root.tolist() == ["b", "c"]
    for field, bad in (
        ("frame", 0),
        ("steps", 25),
        ("aligned", False),
        ("replays", 1),
        ("features", "a.npz"),
        ("release", 0.5),
        ("executed", -4.0),
    ):
        changed = rows.copy()
        changed.loc[1, field] = bad
        with pytest.raises((ValueError, AssertionError)):
            student_fit.selected(changed, roster)
    with pytest.raises(ValueError):
        student_fit.selected(rows.head(2), roster.head(2))
    with pytest.raises(AssertionError):
        student_fit.selected(rows, roster.iloc[::-1])
    with pytest.raises(ValueError):
        student_fit.selected(rows.assign(root="repeat"), roster.assign(root="repeat"))


def test_student_gate_requires_all_safety_endpoints():
    from ads.comparison.highD.student_gate import passed

    zero = {"violation": 0, "collision": 0, "offroad": 0}
    assert not passed("tail", zero)
    assert passed("natural", zero)
    assert not passed("natural", {**zero, "violation": 1})
    gain = {**zero, "violation": -1}
    assert passed("tail", gain)
    for panel in ("tail", "natural"):
        for metric in ("collision", "offroad"):
            assert not passed(panel, {**gain, metric: 1})
    with pytest.raises(ValueError, match="panel"):
        passed("unknown", gain)


def test_development_rescoring_binds_original_roster_and_weights(tmp_path, monkeypatch):
    import pandas as pd

    from ads.common.cross_domain_admission import atomic_json
    from ads.common.instances import file_hash
    from ads.comparison.highD import student_gate

    monkeypatch.setattr(student_gate, "EXPANSION", tmp_path)
    panel = pd.DataFrame(
        [["tail", "sample", "seed", "world", "policy"]],
        columns=["panel", "instance", "root", "exogenous", "stream"],
    )
    panel.assign(file_sha256="original").to_csv(
        tmp_path / "development.csv", index=False
    )
    paths = {k: tmp_path / k for k in ("base", "B")}
    for arm, path in paths.items():
        path.write_text(arm)
    hashes = {k: file_hash(v) for k, v in paths.items()}
    (tmp_path / "weights.csv").write_text("training receipt")
    seal = tmp_path / "seal.json"
    atomic_json(
        seal,
        {
            "development": file_hash(tmp_path / "development.csv"),
            "training": file_hash(tmp_path / "weights.csv"),
            "shield": False,
            "gate": "original code",
        },
    )
    atomic_json(
        tmp_path / "execution.json",
        {"seal": file_hash(seal), "purpose": "development", "arms": hashes},
    )
    records = pd.concat(
        [panel.assign(arm=k, weights=v) for k, v in hashes.items()], ignore_index=True
    ).assign(progress_m=1.0, collision=[True, False], offroad=False)
    records.to_csv(tmp_path / "outcomes.csv", index=False)
    pd.testing.assert_frame_equal(
        student_gate.development_outcomes(panel, paths), records
    )
    with pytest.raises(AssertionError):
        student_gate.development_outcomes(panel.assign(stream="other"), paths)
    paths["B"].write_text("different model")
    with pytest.raises(ValueError, match="weights"):
        student_gate.development_outcomes(panel, paths)


def test_common_censoring_and_eligibility_do_not_select_on_takeover():
    from hierarchical_world_model.comparison.nominal import assess, cohort

    neutral, scripted = trace(), trace()
    for sample in (neutral, scripted):
        sample.states[:, 1, 0] = -12.0
    scripted.states[START + 1 :, 0, 0] = -2.0
    sizes = np.array([[4.0, 2.0], [4.0, 2.0]])
    labels = cohort(neutral, scripted, sizes)
    assert labels[1]["group"] == "related" and labels[1]["direction"] == -1
    intervention = trace()
    intervention.states[:] = scripted.states
    intervention.action[START + 2, 0, 0] = -2.0
    intervention.states[START + 3 :, 1, 3] = -0.08
    inputs = {
        "key": {"window": "w"},
        "sizes": sizes,
        "cohort": labels,
        "reference": (neutral, scripted),
        "selective": (neutral, intervention),
        "nominal": (neutral, scripted),
    }
    logs = {"w": (neutral.states, neutral.active)}
    actors, _ = assess(inputs, logs)
    assert [r["response"] for r in actors] == ["consistent", "no_action"]
    scripted.contact[START + 2] = True
    actors, _ = assess(inputs, logs)
    assert all(r["response"] == "censored_without_action" for r in actors)
    neutral.active[START, 1] = False
    assert cohort(neutral, scripted, sizes)[1]["group"] == "not_visible"


def test_independent_acceptance_needs_adjusted_tail_and_both_panel_guards():
    import pandas as pd

    from ads.comparison.highD.student_acceptance import METRICS, decision
    from ads.comparison.highD.student_panel import ALPHA

    records = []
    for arm in "BC":
        for panel in ("tail", "natural"):
            for metric in METRICS:
                primary = panel == "tail" and metric == "violation"
                records.append(
                    {
                        "panel": panel,
                        "metric": metric,
                        "before_arm": "base",
                        "after_arm": arm,
                        "primary": primary,
                        "alpha": ALPHA if primary else 0.05,
                        "delta_pp": -1.0 if primary else 0.0,
                        "high_pp": -0.05 if primary else 0.5,
                        "progress_delta_m": -2.0,
                    }
                )
    data = pd.DataFrame(records)
    assert ALPHA == 0.025 and decision(data).safety_passed.all()
    pd.testing.assert_frame_equal(
        decision(data), decision(data.drop(columns="progress_delta_m"))
    )
    for panel, metric, field, bad in (
        ("tail", "violation", "high_pp", 0),
        ("natural", "violation", "delta_pp", 0.1),
        ("tail", "offroad", "delta_pp", 0.1),
        ("natural", "collision", "delta_pp", 0.1),
    ):
        changed = data.copy()
        changed.loc[
            (data.after_arm == "B") & (data.panel == panel) & (data.metric == metric),
            field,
        ] = bad
        assert decision(changed).safety_passed.tolist() == [False, True]
    with pytest.raises(ValueError):
        decision(data.iloc[:-1])


def test_independent_panel_rejects_reused_exogenous_draw_or_legacy_root():
    import pandas as pd

    from ads.comparison.highD.student_panel import SHARD, verify_panel

    def identifiers(k):
        return [f"{k}{i}" for i in range(SHARD * 2)]

    table = pd.DataFrame(
        {
            "panel": ["tail"] * SHARD + ["natural"] * SHARD,
            "prior": [11] * SHARD + [22] * SHARD,
            "draw": list(range(SHARD)) * 2,
            "assets": "frozen",
            **{k: identifiers(k) for k in ("instance", "root", "exogenous", "stream")},
        }
    )
    verify_panel(table, set(), SHARD)
    with pytest.raises(ValueError):
        verify_panel(table, {"root0"}, SHARD)
    table.loc[SHARD, "exogenous"] = "exogenous0"
    with pytest.raises(ValueError):
        verify_panel(table, set(), SHARD)
