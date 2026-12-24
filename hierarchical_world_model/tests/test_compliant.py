"""M2 weighted safety, nominal legality, branch order and action consistency."""

from dataclasses import replace

import numpy as np
import pytest

from hierarchical_world_model.src import compliant_straight as high
from hierarchical_world_model.src.weighted_feasibility import (
    ARMS,
    OFFSETS,
    Forecast,
    Rule,
    solve,
    weights,
)
from process_dataset.shared.safety_envelope_risk import oriented_box_gap

RULE = Rule(ARMS[2], 5, 0.0)
COMPLIANT_RULE = Rule(ARMS[4], 5, 0.5)


def car(x, counts=(1,), errors=None):
    return Forecast(
        np.array([[float(x), 0.0, 0.0]]),
        np.array([2.0, 1.0]),
        np.zeros((len(counts), 1, 3)) if errors is None else errors,
        np.array(counts),
    )


@pytest.mark.parametrize("full", [True, False])
def test_boundary_mass_and_order(full):
    x = car(0, (19, 1), np.array([[[0.0, 0.0, 0.0]], [[9.0, 0.0, 0.0]]]))
    assert x.safe(car(10), 5, full)
    assert not x.safe(car(10), 1, full)
    assert not x.safe(car(100), 5, full, lambda a, b: np.ones((2, 1), bool))


def test_product_support_matches_independent_sat():
    rng = np.random.default_rng(20260926)
    for m in (1, 4, 8, 32):
        for dist in (1, 2, 4, 6, 12, 50):
            a, b = [
                Forecast(
                    np.tile([x, 0.0, 0.2], (9, 1)),
                    np.array([3.0, 1.5]),
                    rng.normal(0, 0.8, (m, 9, 3)),
                    rng.integers(1, 90, m),
                )
                for x in (0.0, float(dist))
            ]
            hits = (
                oriented_box_gap(a.poses()[:, None], a.size, b.poses()[None], b.size)
                <= 0
            ).any(-1)
            mass = np.outer(a.counts, b.counts)
            for alpha in (1, 5, 10):
                expected = 100 * mass[hits].sum() <= alpha * mass.sum()
                assert a.safe(b, alpha, False) == a.safe(b, alpha, True) == expected


def test_identical_branches_never_transfer():
    for i in (0, 4):
        result, _ = solve(
            COMPLIANT_RULE, lambda k: car(0), [car(i)] * 2, [], audit=True, diagnose=True
        )
        assert not result.trigger and not result.infeasible_both
        assert result.preexisting == (i == 0)
        assert result.controls == 1


def test_minimum_adjustment_and_neighbour_guard():
    ego = [car(5), car(0)]
    action = lambda k: car(0 if k == 0 else -3)
    for name in ARMS[3:5]:
        result, _ = solve(replace(COMPLIANT_RULE, arm=name), action, ego, [], audit=True)
        assert result.adjustment == 1 and result.controls == 2 and not result.trigger
    for name in (ARMS[1], ARMS[2], ARMS[5]):
        r = replace(RULE, arm=name)
        assert r.limit == 1 and not r.compliant
        result, _ = solve(r, action, ego, [], audit=True)
        assert result.trigger and not result.adjustment and result.controls == 1
    result, _ = solve(COMPLIANT_RULE, action, ego, [car(-3)], audit=True)
    assert result.trigger


def test_original_control_is_always_evaluated():
    with pytest.raises(AssertionError):
        solve(COMPLIANT_RULE, lambda k: None, [car(5), car(0)], [])
    result, _ = solve(
        COMPLIANT_RULE, lambda k: car(0) if k == 0 else None, [car(5), car(0)], [], audit=True
    )
    assert result.trigger and not result.adjustment


def test_two_state_ablation_factor_isolation():
    from hierarchical_world_model.comparison import compliant_validation as val

    assert [r.arm for r in val.GRID] == [ARMS[2], ARMS[2], ARMS[2]]
    assert all(r.delta == 0.0 and r.limit == 1 and not r.compliant for r in val.GRID)
    cfg = val.settings(RULE)
    assert cfg["Emp"] is None
    for name in (ARMS[1], ARMS[2], ARMS[5]):
        assert cfg[name].delta == 0.0 and cfg[name].limit == 1 and not cfg[name].compliant
    for name in ARMS[3:5]:
        assert cfg[name].delta == val.ABLATION_DELTA and cfg[name].limit == 3
    assert cfg[ARMS[4]].compliant and not cfg[ARMS[3]].compliant


def track(offsets, n=10, size=(2.0, 1.0)):
    path = np.column_stack([offsets, np.zeros(n), np.zeros(n)])
    return Forecast(path, np.array(size), np.zeros((1, n, 3)), np.array([1]))


@pytest.mark.parametrize("full", [True, False])
def test_coupled_zero_false_trigger_identity(full):
    candidate = car(0)
    ego = car(0)
    assert candidate.coupled_safe(ego, candidate, ego, 1, full)
    assert candidate.coupled_safe_other(candidate, ego, 1, full)


@pytest.mark.parametrize("full", [True, False])
def test_coupled_catches_earlier_collision_when_nominal_hits_later(full):
    t = np.arange(10)
    npc = track(np.zeros(10))
    nominal_ego = track((8 - t) * 5.0)
    actual_ego = track((3 - t) * 5.0)
    assert not npc.coupled_safe(actual_ego, npc, nominal_ego, 5, full)
    assert npc.coupled_safe(actual_ego, npc, actual_ego, 5, full)


@pytest.mark.parametrize("m", [1, 4, 8, 32])
def test_coupled_product_support_matches_independent_sat(m):
    rng = np.random.default_rng(20260926)
    for dist in (1, 2, 4, 6, 12, 50):
        counts = rng.integers(1, 90, m)
        errors = rng.normal(0, 0.8, (m, 9, 3))
        other_counts = rng.integers(1, 90, m)
        other_errors = rng.normal(0, 0.8, (m, 9, 3))

        def make(x, c, e):
            return Forecast(np.tile([x, 0.0, 0.2], (9, 1)), np.array([3.0, 1.5]), e, c)

        a = make(0.0, counts, errors)
        a0 = make(float(rng.uniform(-3, 3)), counts, errors)
        b = make(float(dist), other_counts, other_errors)
        b0 = make(float(dist + rng.uniform(-4, 4)), other_counts, other_errors)
        hit = lambda p, q: (
            oriented_box_gap(p.poses()[:, None], p.size, q.poses()[None], q.size) <= 0
        )
        new = (hit(a, b) & ~hit(a0, b0)).any(-1)
        mass = np.outer(counts, other_counts)
        for alpha in (1, 5, 10):
            expected = 100 * mass[new].sum() <= alpha * mass.sum()
            assert (
                a.coupled_safe(b, a0, b0, alpha, False)
                == a.coupled_safe(b, a0, b0, alpha, True)
                == expected
            )


def test_int64_mass_guard_on_highd_counts():
    big = (23458912, 3228771)
    assert weights(big, big)[2] == sum(big) ** 2
    shifted = np.zeros((2, 1, 3))
    shifted[1, 0, 0] = 100.0

    def at(x, counts, errors=np.zeros((2, 1, 3))):
        path = np.array([[x, 0.0, 0.0]])
        return Forecast(path, np.array([2.0, 1.0]), errors, np.array(counts))

    # Only the ego's unshifted code overlaps; its mass share decides.
    for counts, safe in ((big, False), ((1, 23458912), True)):
        for full in (True, False):
            candidate = at(0, counts)
            ego = at(0, counts, shifted)
            moved = at(50, counts)
            elsewhere = at(-50, counts, shifted)
            assert candidate.coupled_safe(ego, moved, elsewhere, 1, full) == safe
    with pytest.raises(AssertionError):
        weights((10**10, 1), (10**10, 1))


def test_high_speed_offset_and_first_action():
    state = np.array([0.0, 0.0, 30.0, 0.0])
    ref = np.zeros((37, 6))
    ref[:, 0] = np.arange(37) * 1.2
    ref[:, 2] = 30.0

    def args(commands):
        return state, commands, ref, (2.0, 2.0), (-8.0, 4.0, 0.6)

    path, a, r = high.integrate(*args(np.zeros((37, 2))), OFFSETS[0], 3.5)
    np.testing.assert_allclose(path[:, 0], np.arange(1, 38) * 1.2)
    assert a == r == 0
    assert high.integrate(*args(np.zeros((37, 2))), OFFSETS[1], 3.5)[1] == -0.5
    slower = high.integrate(*args(np.zeros((37, 2))), OFFSETS[3], 3.5)[0]
    assert slower[-1, 0] < path[-1, 0] and np.all(slower[:, 1] == 0)
    first = np.zeros((37, 2))
    first[0, 0] = 100.0
    assert high.integrate(*args(first.copy()), OFFSETS[0], 3.5) is not None
    assert high.integrate(*args(first.copy()), OFFSETS[1], 3.5) is None


def test_curve_nominal_tracking_and_native_first_command():
    from types import SimpleNamespace

    from hierarchical_world_model.exid_ind import compliant_control as curved

    reference = np.zeros((150, 6))
    reference[:, 0] = np.arange(150) * 0.48
    reference[:, 3] = 12.0
    reference[:, 4] = reference[:, 0]
    settings = curved.ring.Control()
    state = np.array([0.0, 0.0, 0.0, 12.0, 0.0, 0.0])
    first = np.array([-0.5, 0.002])
    params = (
        settings.position_gain,
        settings.speed_gain,
        settings.brake_limit,
        settings.accel_limit,
        settings.steering_limit,
        35.0,
    )
    look = np.repeat(round(settings.lookahead_s / curved.DT), 37)
    commands = curved.sequence(state, 4.0, reference, 0, look, first, params)
    np.testing.assert_array_equal(commands[0], first)
    path, speed = curved.pc.integrate(state, 4.0, commands)
    car = SimpleNamespace(path=SimpleNamespace(curvature=lambda s: 0.0), LENGTH=4.0)
    for step in range(1, 37):
        car.position = path[step - 1, :2]
        car.heading = path[step - 1, 2]
        car.speed = speed[step - 1]
        np.testing.assert_allclose(
            commands[step],
            curved.ring.track_reference(car, reference, step, settings),
            atol=1e-11,
        )


def test_banked_counts_and_split():
    from hierarchical_world_model.src.error_trajectories import MODEL_PATH
    from hierarchical_world_model.src.weighted_feasibility import library

    for domain, n in (
        ("highD", 76646247),
        ("inD", 4370),
        ("rounD", 73292),
        ("exiD", 60877),
    ):
        paths, counts = library(domain, False)
        assert paths.shape == (*counts.shape, 37, 3)
        assert counts.sum() == n and counts.min() >= 0
        if domain == "highD":
            with np.load(MODEL_PATH) as frozen:
                np.testing.assert_array_equal(frozen["trajectories"], paths)
                np.testing.assert_allclose(
                    frozen["weights"], counts / counts.sum(1, keepdims=True), rtol=1e-12
                )


def test_physical_playback_certificate():
    import pandas as pd

    from hierarchical_world_model.comparison.compliant_validation import TABLES

    trace = pd.read_csv(TABLES / "playback.csv").query("focus")
    step = trace[trace.adjusted].iloc[0]
    twin = trace[(trace.arm == ARMS[3]) & (trace.frame == step.frame)].iloc[0]
    assert not step.owned and not twin.owned
    assert 0.2 < abs(step.acceleration - twin.acceleration) <= 1.5 + 1e-6
    prefix = trace[trace.frame < step.frame]
    a, b = [
        prefix[prefix.arm == name][["x", "y", "yaw", "speed"]].values
        for name in ARMS[3:5]
    ]
    np.testing.assert_array_equal(a, b)


def test_promotion_requires_all_gates(monkeypatch):
    import pandas as pd

    from hierarchical_world_model.comparison import compliant_report as report

    monkeypatch.setattr(report, "DOMAINS", ["highD"])
    output = {}
    monkeypatch.setattr(report, "write", output.__setitem__)
    table = pd.DataFrame(
        [
            dict(
                arm=a,
                domain="highD",
                ade_m=1.0 if a == ARMS[4] else 2.0,
                neutral_rate=0.0,
                prefix_equal=True,
                max_switch_error_m=0.0003,
                wall_ratio=1.5,
            )
            for a in ARMS
        ]
    )
    checks = table.assign(audited=10)
    steps = pd.DataFrame(
        [
            dict(
                domain="highD",
                selected=True,
                agreement_vs_64=1.0,
                neutral_match_64=True,
            )
        ]
    )
    control = pd.DataFrame(
        [
            dict(
                arm=a,
                domain=d,
                added=17 if d == "exiD" else 0,
                emp_archive_differences=0,
            )
            for a in ARMS
            for d in ("exiD", "rounD", "inD")
        ]
    )
    panel = table.assign(
        planner="carl",
        collisions=[3, 3, 2, 2, 1, 3],
        handovers=[5, 5, 4, 4, 2, 3],
        late=0,
        missed=0,
        unknown_target=0,
        cf_triggers=3,
        emp_archive_differences=0,
    )

    def decision(arm=ARMS[4]):
        report.assess(table, checks, steps, control, panel)
        return output["decision"].set_index("arm").loc[arm]

    assert decision().passed and decision().strict_superiority
    control.loc[control.domain == "exiD", "added"] = 18
    assert not decision().passed
    control.loc[control.domain == "exiD", "added"] = 17
    table.loc[table.arm == ARMS[4], "ade_m"] = 3.0
    assert not decision().passed
    table.loc[table.arm == ARMS[4], "ade_m"] = 1.0
    panel.loc[panel.arm == ARMS[4], "missed"] = 1
    assert not decision().passed
    panel.loc[panel.arm == ARMS[4], "missed"] = 0
    steps["agreement_vs_64"] = 0.5
    assert not decision().passed
    steps["agreement_vs_64"] = 1.0
    panel.loc[panel.arm == ARMS[4], "handovers"] = 4
    assert decision().passed and not decision().strict_superiority
    assert decision(ARMS[2]).passed


def _convoy(offset=0.0, speed=10.0, frames=150):
    states = np.zeros((frames, 3, 4))
    t = np.arange(frames) * 0.04
    for slot, (x0, y0, v) in enumerate(((100.0, 0.0, 10.0), (80.0, 0.0, 12.0), (50.0, 3.5, 9.0))):
        states[:, slot, 0] = x0 + offset + v * t
        states[:, slot, 1] = y0
        states[:, slot, 3] = v if slot else speed
    return states


def test_marginal_features_leader_corridor_and_bins():
    from hierarchical_world_model.src.npc_experiments.metrics import (
        FEATURE_EDGES,
        feature_counts,
        feature_values,
        jsd_nats,
    )

    size = np.tile([4.5, 1.8], (3, 1))
    ok = np.ones((150, 3), bool)
    values = feature_values(_convoy(), ok, size, "highD")
    # Vehicle 1 follows the ego 20 m ahead; vehicle 2 is in another lane.
    assert len(values["gap"]) == 150
    np.testing.assert_allclose(values["gap"], 15.5 - 2.0 * 0.04 * np.arange(150), atol=1e-9)
    np.testing.assert_allclose(values["ttc"][0], values["gap"][0] / 2.0, rtol=1e-9)
    assert len(values["ttc"]) == 150 and np.all(np.diff(values["gap"]) < 0)
    counts = feature_counts(values)
    for name, edges in FEATURE_EDGES.items():
        assert len(counts[name]) == len(edges) - 1
    assert jsd_nats(counts["gap"], counts["gap"]) == 0.0
    shifted = feature_counts(feature_values(_convoy(), ok, size, "highD"))
    shifted["gap"] = np.roll(shifted["gap"], 3)
    assert jsd_nats(counts["gap"], shifted["gap"]) > 0
    assert np.isnan(jsd_nats(np.zeros(5), np.ones(5)))
    far = feature_counts({"speed": np.array([-5.0, 1e6]), **{k: np.empty(0) for k in FEATURE_EDGES if k != "speed"}})
    assert far["speed"][0] == 1 and far["speed"][-1] == 1


def test_batch_divergence_matches_scalar_jsd():
    from hierarchical_world_model.comparison.compliant_report import divergence
    from hierarchical_world_model.src.npc_experiments.metrics import jsd_nats

    rng = np.random.default_rng(20260926)
    p, q = rng.integers(0, 50, (2, 3, 12)).astype(float)
    for k in range(3):
        np.testing.assert_allclose(divergence(p[k], q[k]), jsd_nats(p[k], q[k]), rtol=1e-9)


def _trace(speed_steps, steer=None, owned=None):
    from hierarchical_world_model.comparison.branches import Trace

    n = 150
    states = np.zeros((n, 2, 4))
    states[:, 1, 3] = np.r_[0.0, np.cumsum(speed_steps)][:n] if len(speed_steps) else 10.0
    action = np.zeros((n - 1, 1, 2))
    if steer is not None:
        action[:, 0, 1] = steer
    return Trace(
        states,
        np.ones((n, 2), bool),
        action,
        np.zeros((n - 1, 1), bool) if owned is None else owned,
        np.zeros(n - 1, bool),
        np.zeros((n - 1, 2), bool),
        states,
    )


def test_micro_kinematics_and_local_stats():
    from hierarchical_world_model.comparison import compliant_validation as val

    steps = np.zeros(149)
    steps[30] = 0.04
    steer = np.zeros(149)
    steer[30:] = 0.02
    tr = _trace(steps, steer)
    tr.offroad[30, 1] = True
    out = val.micro_kinematics(tr, [(30, 1, True), (40, 1, False)])
    assert out["micro_steps"] == 1 and out["micro_offroad"] == 1
    assert abs(out["micro_max_dv"] - 0.04) < 1e-12 and abs(out["micro_max_dsteer"] - 0.02) < 1e-12
    mapped = val.micro_kinematics(tr, [(30, 5, True)], slots=[0, 5])
    assert mapped["micro_steps"] == 1
    stats = val.local_stats({"X": {"w": (tr, tr)}}, "X", [("w", 1, 1, np.arange(25, 60))], {"w": np.tile([4.0, 1.8], (2, 1))}, "highD")
    assert stats["steps"] == 35 and stats["actors"] == 1
    assert abs(stats["max_dv"] - 0.04) < 1e-12 and abs(stats["max_dsteer"] - 0.02) < 1e-12
    assert stats["npc_offroad_steps"] == 1 and abs(stats["npc_offroad_rate"] - 1 / 35) < 1e-12


def test_figure_rows_keep_frozen_names_and_order():
    import pandas as pd

    from hierarchical_world_model.comparison.compliant_figures import arm_table

    data = pd.DataFrame(
        {
            "arm": ["Emp", "Compliant-Paired-Nom"] * 2,
            "display_name_en": ["16-Pair Baseline", "Three-State Zero-Error Control"] * 2,
            "domain": ["exiD", "exiD", "inD", "inD"],
            "added": [18, 7, 0, 1],
        }
    )
    table = arm_table(data, "added", "domain", ["inD", "exiD"])
    assert list(table.index) == list(data.display_name_en.unique())
    assert table.values.tolist() == [[0, 18], [1, 7]]
    data.loc[3, "display_name_en"] = "Different control"
    with pytest.raises(ValueError):
        arm_table(data, "added", "domain", ["inD", "exiD"])


def test_display_names_cover_every_world_without_bare_codes():
    import re

    from hierarchical_world_model.comparison import compliant_factual as factual
    from hierarchical_world_model.comparison.compliant_report import (
        DISPLAY_NAMES,
        DISPLAY_NAMES_ZH,
        annotate_names,
    )

    import pandas as pd

    for mode in (*factual.MODES, *ARMS, "Nom"):
        assert mode in DISPLAY_NAMES and mode in DISPLAY_NAMES_ZH
    for name in (*DISPLAY_NAMES.values(), *DISPLAY_NAMES_ZH.values()):
        assert not re.search(r"\b(Emp|Det|Nom|R|A)\b", name)
    table = annotate_names(pd.DataFrame(dict(arm=["R", ARMS[4]], x=[1, 2])))
    assert list(table.columns) == ["arm", "display_name_en", "display_name_zh", "x"]
    with pytest.raises(AssertionError):
        annotate_names(pd.DataFrame(dict(arm=["unknown"])))


def test_benchmark_d_gates(monkeypatch):
    import pandas as pd

    from hierarchical_world_model.comparison import compliant_factual as factual
    from hierarchical_world_model.comparison import compliant_report as report

    monkeypatch.setattr(report, "DOMAINS", ["highD"])
    output = {}
    monkeypatch.setattr(report, "write", output.__setitem__)
    table = pd.DataFrame(
        [
            dict(arm=a, domain="highD", ade_m=1.0, neutral_rate=0.0, prefix_equal=True, max_switch_error_m=0.0003, wall_ratio=1.0)
            for a in ARMS
        ]
    )
    checks = table.assign(audited=10)
    steps = pd.DataFrame([dict(domain="highD", selected=True, agreement_vs_64=1.0, neutral_match_64=True)])
    control = pd.DataFrame(
        [dict(arm=a, domain=d, added=0, emp_archive_differences=0) for a in ARMS for d in ("exiD", "rounD", "inD")]
    )
    panel = table.assign(
        planner="carl", collisions=3, handovers=[5, 5, 4, 4, 2, 3], late=0, missed=0,
        unknown_target=0, cf_triggers=3, emp_archive_differences=0,
    )
    modes = ["R", "A", "Route-IDM", "Det", "Emp", *factual.PAIRED]
    assert ARMS[3] not in modes
    accuracy = pd.DataFrame(
        [
            dict(
                domain="highD",
                mode=m,
                ade=1.0,
                fde=2.0,
                npc_exit=2 if m in ("R", ARMS[2], ARMS[4]) else 1,
            )
            for m in modes
        ]
    )
    jsd = pd.DataFrame(
        [
            dict(domain="highD", mode=m, feature=f, jsd_nats=v)
            for m, v in (
                ("R", 0.01),
                ("Det", 0.01),
                ("Emp", 0.01),
                ("A", 0.2),
                ("Route-IDM", 0.3),
                *[(a, 0.02) for a in factual.PAIRED],
            )
            for f in ("speed", "gap")
        ]
    )

    def passed(arm=ARMS[2]):
        report.assess(table, checks, steps, control, panel, accuracy, jsd)
        return output["decision"].set_index("arm").loc[arm]

    row = passed(ARMS[2])
    assert row.passed and row.factual_ade and row.factual_fde and row.factual_npc_exit and row.marginal_jsd
    assert passed(ARMS[3]).passed and passed(ARMS[4]).passed
    accuracy.loc[accuracy["mode"] == ARMS[2], "ade"] = 1.5
    assert not passed().passed and not passed().factual_ade
    accuracy.loc[accuracy["mode"] == ARMS[2], "ade"] = 1.0
    accuracy.loc[accuracy["mode"] == ARMS[2], "npc_exit"] = 3
    assert not passed().factual_npc_exit and not passed().passed
    accuracy.loc[accuracy["mode"] == ARMS[2], "npc_exit"] = 2
    jsd.loc[jsd["mode"] == ARMS[2], "jsd_nats"] = 0.25
    assert not passed().marginal_jsd and not passed().passed
