from timeit import timeit
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src import style_encoder as style


def observations():
    states = np.zeros((150, 3, 4))
    states[:, :, 0] = np.arange(150)[:, None] * 0.8 + [0, 25, 10]
    states[:, :, 3] = 20
    states[:, 2, 1] = 3.5
    return states, np.ones((150, 3), bool), np.tile([4.0, 2.0], (3, 1))


def test_final_figure_contract():
    import ast
    from pathlib import Path

    import pandas as pd

    from hierarchical_world_model.comparison import conformal_style_figures as figures

    tree = ast.parse(Path(figures.__file__).read_text())
    calls = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert {'bar', 'barh', 'plot'} <= calls
    assert not calls.intersection({'scatter', 'errorbar', 'forest_panel', 'hlines', 'vlines'})
    figure, axis = figures.plt.subplots()
    table = pd.DataFrame({'baseline': [1, 2], 'controller': [3, 4]})
    figures.seam_bars(axis, table, 'Test')
    assert axis.get_xlim()[0] == 0 and all(bar.get_x() == 0 for bar in axis.patches)
    for missing in (np.nan, np.inf, -1):
        with pytest.raises(ValueError, match="Incomplete table"):
            figures.seam_bars(axis, table.assign(controller=[1, missing]), "Incomplete table")
    assert len(axis.patches) == 4
    figures.plt.close(figure)


def test_four_domain_consolidation():
    from hierarchical_world_model.comparison import style_consolidate as report

    tables = {name: report.collect(name) for name in report.FILES}
    for name, frame in tables.items():
        path = report.OUT / f"{name}_4domain.csv"
        assert frame.to_csv(index=False) == path.read_text()
    assert report.audit(tables).to_csv(index=False) == (
        report.OUT / "four_domain_gates.csv"
    ).read_text()


def test_reject_mislabeled_style_table(tmp_path, monkeypatch):
    from hierarchical_world_model.comparison import style_consolidate as report

    monkeypatch.setattr(report.pilot, "ROOT", tmp_path)
    folder = tmp_path / "highD/style_takeover"
    folder.mkdir(parents=True)
    (folder / "seam_test.csv").write_text("domain,source\nexiD,test_forced\n")
    with pytest.raises(ValueError, match="数据集不符"):
        report.collect("seam")


def test_style_evaluation_paths(monkeypatch, tmp_path):
    import pandas as pd

    from hierarchical_world_model.comparison import style_evaluation as pilot

    pilot_dir = tmp_path / "dataset_comparison/style_takeover_pilot"
    transfer_dir = tmp_path / "dataset_comparison/style_takeover"
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    monkeypatch.setattr(pilot, "OUT", pilot_dir)
    monkeypatch.setattr(pilot, "TRANSFER_OUT", transfer_dir)
    assert pilot.window_path("highD", "val") == pilot_dir / "highD_windows.csv"
    with pytest.raises(ValueError):
        pilot.window_path("highD", "train")
    for domain, directory in [("highD", pilot_dir), ("rounD", transfer_dir)]:
        directory.mkdir(parents=True)
        local = tmp_path / domain / "style_takeover"
        local.mkdir(parents=True)
        assert pilot.window_path(domain, "test") == local / f"{domain}_windows_test.csv"
        table = pd.DataFrame({"domain": [domain], "windows": [500]})
        pilot.save_summary("benchmark_a_test", table)
        pd.testing.assert_frame_equal(pd.read_csv(local / "benchmark_a_test.csv"), table)
        assert not (directory / "benchmark_a_test.csv").exists()
    with pytest.raises(ValueError, match="mix"):
        pilot.save_summary("benchmark_a_test", pd.DataFrame({"domain": ["highD", "rounD"]}))


def test_sealed_handover_events():
    import pandas as pd

    from hierarchical_world_model.comparison import style_benchmark_b as benchmark
    from hierarchical_world_model.comparison import style_consolidate as report

    groups = (*benchmark.GROUPS, *benchmark.BLIND_GROUPS)
    observed = pd.DataFrame(row for group in groups for row in benchmark.summarize_seams(group))
    expected = report.collect("benchmark_b_seams").drop(columns="protocol_scope")
    pd.testing.assert_frame_equal(observed, expected, check_dtype=False, check_exact=True)
    with pytest.raises(ValueError, match="Sealed pilot"):
        benchmark.mechanism_worker(("carl", 0, 1, False))
    with pytest.raises(FileExistsError):
        benchmark.mechanism("rounD")


def test_reject_missing_or_duplicate_handover_pairs():
    import pandas as pd

    from hierarchical_world_model.comparison import style_benchmark_b as benchmark

    events = pd.DataFrame([
        dict(method=method, instance="01", frame=5, slot=1)
        for method in (benchmark.V1, benchmark.V2)
    ])
    outcomes = events.assign(policy="Base", handovers=1)
    benchmark.check_events(events, outcomes)
    for rows in (events.iloc[:1], events.assign(instance="02"), pd.concat([events, events])):
        with pytest.raises(ValueError, match="未正确配对"):
            benchmark.check_events(rows, outcomes)


def test_ring_prior_and_loading():
    spread = np.full((2, 6), .4)
    mean, sigma = style.prior('rounD', spread)
    params = np.load(style.ROOT / 'rounD/execution/npc_calibration.npz')['parameters']
    np.testing.assert_allclose(np.exp(mean[:, :5]), np.tile(params[[0, 4, 3, 1, 2]], (2, 1)))
    np.testing.assert_allclose(1 / (1 + np.exp(-mean[:, 5])), np.clip((params[5] - .5) / 2.1, .001, .999))
    np.testing.assert_array_equal(sigma, spread)
    for graph in (SimpleNamespace(), SimpleNamespace(lanes={})):
        assert style.local_limit(SimpleNamespace(graph=graph), 0, None, 13.89) == 13.89
    assert not style.load_encoder('highD').training


def test_ring_hook(monkeypatch):
    from hierarchical_world_model.comparison import style_train as train

    row = next(train.source.read_events().query("split=='train'").itertuples())
    log, valid, size, scene = train.ring_case(row, train.source.RoundaboutRoadGraph())
    slot = np.flatnonzero(valid[50])[0]
    captured = []

    def infer(domain, inputs, shift):
        captured.append(np.concatenate([value.ravel() for value in inputs]))
        return (10, 2, 1, 2, 3, .5), None

    def step(world):
        return policy.ring.autonomous(None, world.trace[50], slot, scene, None, .5, valid[50])

    monkeypatch.setattr(policy, 'infer', infer)
    monkeypatch.setattr(policy.ring.World, 'step', step)
    monkeypatch.setattr(policy.ring, 'autonomous', lambda *args: args[4])
    with policy.execute('rounD', policy.V2):
        for future in (0., np.nan):
            log[51:] = future
            world = SimpleNamespace(frame=50, trace=log, present=valid, size=size, switched=valid[50])
            model = policy.ring.World.step(world)
            assert policy.ring.World.step(world) is model is world.styles[slot]['model']
    assert len(captured) == 2 and np.array_equal(*captured)


def test_prefix_causal():
    states, valid, size = observations()
    model = style.Encoder("highD", np.zeros((2, 6)), np.ones((2, 6)))

    def evaluate():
        inputs = style.prefix(states, valid, size, 0, 50, False, 60)
        assert np.array_equal(inputs[2], [1, 1, 1])
        return model(*map(torch.from_numpy, inputs))

    before = evaluate()
    states[51:] = np.nan
    valid[51:] = False
    assert all(torch.equal(first, second) for first, second in zip(before, evaluate()))
    cold, _, gates = style.prefix(states, valid, size, 0, 0, False, 60)
    assert not cold[:-1].any() and gates[0] == pytest.approx(0.1)


@pytest.mark.parametrize("domain", style.BOUNDS)
def test_fusion(domain):
    model = style.Encoder(domain, np.full((2, 6), 0.3), np.full((2, 6), 0.7))
    gates = torch.tensor([[1, 0, 0], [1, 1, 0.1]])
    mean, sigma = model(torch.zeros(2, 10, 11), torch.zeros(2, 4), gates)
    assert torch.equal(mean[0, [1, 2, 4, 5]], model.mu0[0, [1, 2, 4, 5]])
    assert torch.equal(sigma[0, [1, 2, 4, 5]], model.sd0[0, [1, 2, 4, 5]])
    assert (sigma[1] < model.sd0[0]).all()
    for shift in (-1.5, 0.0, 1.5):
        theta = model.decode(mean, sigma, torch.zeros(2, dtype=torch.long), shift)
        assert (theta[:, :5] >= model.bounds[0]).all() and (
            theta[:, :5] <= model.bounds[1]
        ).all()
        assert ((theta[:, 5] > 0) & (theta[:, 5] < np.pi / 2)).all()


def test_geometry_limit():
    class Line:
        def to_frenet(self, poses):
            return poses

        def from_frenet(self, progress):
            return np.array([progress, 0.0, 0.0])

    states, valid, size = observations()
    native = style.observe(states[50], valid[50], size, 0)
    straight = style.observe(states[50], valid[50], size, 0, Line())
    assert native[0][:9] == straight[0][:9] and straight[1] == straight[2] == 0
    for domain in style.GAPS:
        for curvature in (0.0, 1e-14, -1e-14):
            assert style.social(domain, 0.7, curvature)[0] == pytest.approx(
                0.05 + 0.65 * 0.7
            )


def test_ripple_and_jitter():
    from hierarchical_world_model.comparison.style_train import jitter

    states, valid, sizes = observations()
    states[:, 0, 3] = 40 + 0.06 * (-1.0) ** np.arange(150)
    history = style.prefix(states, valid, sizes, 0, 50, False, 40)[0]
    assert abs(history[1, 2]) == pytest.approx(0.6, abs=2e-5)
    assert not history[2:, 2:4].any()
    history[3] = 0
    inputs = torch.from_numpy(history).unsqueeze(0)
    noisy = jitter(inputs)[0]
    assert not noisy[3].any() and not inputs[0, 4, 2:4].any()
    for tick, lag in [(1, 1), (4, 2), (5, 1), (9, 2)]:
        torch.testing.assert_close(
            noisy[tick, 2:4], (noisy[tick, :2] - noisy[tick - lag, :2]) * (5 / lag)
        )


def test_lattice_speed_and_screening():
    legal = np.ones((15, 10), bool)

    def plan():
        return policy.lattice(
            20.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.5, 0.5, np.empty((0, 6)), legal
        )

    assert plan() == (1.0, 0.0)
    assert timeit(plan, number=2000) / 2000 < 0.0005
    legal[:] = False
    assert plan() == (1.0, 0.0)
    assert (
        policy.lattice(
            20.0, 0.0, 0.0, 0.0, 1.0, 2.0, -0.5, 0.5, np.empty((0, 6)), ~legal
        )[0]
        == 1.0
    )


def test_residual_and_emergency():
    commands = style.Residual()(torch.randn(100, 13) * 1000)
    assert (commands.abs() <= torch.tensor([1.0, 0.04])).all()
    assert policy.ramp(np.array([-3.0, 0.0]), np.zeros(2), 0)[0] == -3
    assert policy.ramp(np.array([1.0, 0.0]), np.zeros(2), 0)[0] == pytest.approx(0.2)


def test_decode_direction():
    mean = np.tile(np.log([8.0, 1.0, 1.0, 1.0, 2.0, 1.0]), (2, 1))
    encoder = style.Encoder("exiD", mean, np.full_like(mean, 0.2))
    assert tuple(encoder.bounds[:, 0]) == (3.0, 55.0)
    center, sigma = encoder.mu0[0], encoder.sd0[0]
    aggressive = encoder.decode(center, sigma, 0, -1.5)
    conservative = encoder.decode(center, sigma, 0, torch.tensor(1.5))
    assert torch.equal(
        (conservative - aggressive).sign(), torch.tensor([-1, 1, 1, -1, -1, 1])
    )
    assert (
        encoder.decode(center, sigma, 0, torch.ones(6))
        > encoder.decode(center, sigma, 0)
    ).all()


def test_spline_emergency_and_tracking():
    assert policy.quintic(0.1, 0.2, 0.4, 0.0) == pytest.approx((0.1, 0.2, 0.0))
    assert policy.quintic(0.1, 0.2, 0.4, 2.0) == pytest.approx((0.4, 0.0, 0.0))
    legal = np.zeros((15, 10), bool)
    legal[1:3] = True
    assert (
        policy.lattice(
            20.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, np.empty((0, 6)), legal
        )[0]
        == -6.0
    )
    assert policy.travel(2.0, -6.0, 2.0) == pytest.approx(1 / 3)


@pytest.mark.parametrize("offset, expected", [(0.0, 0.1), (0.35, 0.02)])
def test_native_yaw(monkeypatch, offset, expected):
    states, valid, sizes = observations()
    cache = dict(
        theta=np.ones(6),
        lane=SimpleNamespace(frequency=1.0, acceleration_limit=1.0, jerk_limit=1.0),
        state=torch.zeros(6),
        plan=(1.0, offset, 0.0, 0.0, 1.0, 0),
    )
    monkeypatch.setattr(
        policy, "frenet_feedback", lambda *args, **kwargs: torch.tensor(0.02)
    )
    action = policy.adjust(
        policy.V3,
        cache,
        4,
        np.array([0.0, 0.1]),
        np.zeros(2),
        states[0],
        valid[0],
        sizes,
        0,
        1.0,
        (-2.0, 2.0),
    )
    assert action == pytest.approx([1.0, expected])


def test_mapped_collision():
    class Route:
        def __init__(self, crossing):
            self.crossing = crossing

        def to_frenet(self, pose):
            return (0.0, 0.0, 0.0)

        def from_frenet(self, progress, side, angle=0.0):
            if self.crossing:
                return np.column_stack(
                    (
                        4 + 0.1 * (progress - 4) ** 2,
                        progress - 4,
                        np.arctan2(1.0, 0.2 * (progress - 4)),
                    )
                )
            return np.column_stack((progress, side, angle))

    graph = SimpleNamespace(on_road=lambda poses, size: np.ones(len(poses), bool))
    scene = SimpleNamespace(paths=[Route(False), Route(True)], graph=graph)
    states = np.array([[0.0, 0.0, 0.0, 20.0], [5.6, -4.0, 2.245, 20.0]])
    sizes = np.tile([4.0, 2.0], (2, 1))
    plans, accelerations = policy.profiles(20.0, 0.0, 0.0, 1.0, 0.0)
    assert accelerations[0] == 1.0 and not plans[0, :, 1].any()
    legal, poses, peers = policy.world_screen(
        scene, 0, [1], states, sizes, plans, accelerations
    )
    assert peers[0, 0] == pytest.approx([4.0, 0.0, np.pi / 2])
    assert policy.lattice(
        20.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -1.0,
        1.0,
        sizes[1:],
        legal,
        (poses, peers, sizes[0]),
    ) == (-6.0, 0.0)


@pytest.mark.parametrize(
    "base, leader, expected",
    [(-6.0, False, -6.0), (-0.6, False, -0.6), (0.0, True, 0.0), (0.0, False, 0.8)],
)
def test_braking_envelope(monkeypatch, base, leader, expected):
    states, valid, sizes = observations()
    valid[0, 1] = leader
    monkeypatch.setattr(
        policy,
        "models",
        lambda domain: (None, lambda features: torch.tensor([0.8, 0.0])),
    )
    action = policy.adjust(
        policy.V4,
        dict(theta=np.ones(6)),
        5,
        np.array([base, 0.0]),
        np.zeros(2),
        states[0],
        valid[0],
        sizes,
        0,
        0.0,
        (-1.0, 1.0),
    )
    assert action[0] == pytest.approx(expected)


def test_split_guard():
    from hierarchical_world_model.comparison.style_evaluation import data

    for domain in style.BOUNDS:
        with pytest.raises(AssertionError):
            data(domain, "train")


def test_pilot_validation_outputs(tmp_path, monkeypatch):
    import pandas as pd

    from hierarchical_world_model.comparison import style_evaluation

    local = tmp_path / "highD/style_takeover"
    local.mkdir(parents=True)
    monkeypatch.setattr(style_evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(style_evaluation, "OUT", tmp_path)
    for name in ("benchmark_a", "observability_audit", "seam"):
        style_evaluation.save_summary(f"{name}_val", pd.DataFrame({"domain": ["highD"]}))
        assert (local / f"{name}_val.csv").exists()
        assert not (local / f"{name}.csv").exists()
    assert list(tmp_path.glob("*.csv")) == [tmp_path / "benchmark_a_val.csv"]


def test_step2_boundaries():
    from hierarchical_world_model.comparison import style_benchmark_b as benchmark

    base = SimpleNamespace(yield_order_acc=1., collision_rate=0., offroad_rate=0.)
    winner = SimpleNamespace(delta_ade_4s_vs_v1_hi=-.1, delta_fde_4s_vs_v1_hi=-.1,
                             delta_speed_corr_vs_v1=.01, yield_order_acc=.985,
                             collision_rate=.01, offroad_rate=.005)
    assert benchmark.fidelity(base, winner)
    winner.delta_fde_4s_vs_v1_hi = 0
    assert not benchmark.fidelity(base, winner)
    seam = SimpleNamespace(events=1, max_c0_jump_m=0., prefix_bitwise_equal=1.,
                           mean_da_switch=.1, mean_dsteer_or_yaw_switch=.1)
    assert benchmark.continuous(seam, seam)
    seam.max_c0_jump_m = .0004
    assert not benchmark.continuous(seam, seam)


def test_gate_c(monkeypatch):
    import pandas as pd

    from hierarchical_world_model.comparison import style_benchmark_b as benchmark

    monkeypatch.setattr(benchmark, "continuous", lambda base, winner: True)
    rows = []
    for group in benchmark.GROUPS:
        domain, planner = benchmark.mech.panel.GROUPS[group]
        for method, deployment in benchmark.methods(group):
            rows.append(dict(
                domain=domain, planner=benchmark.locked.LABELS[planner], method=method,
                policy="Continuation B" if deployment == "B" else deployment,
                scenarios=1024, invalid=16 if domain == "exiD" else 0,
                archive_differences=0, missed=0, static_missed=0, wall_ratio_vs_emp=1,
                violations={"Base": 2, "conservative": 3, "B": 1}[deployment],
            ))
    table = pd.DataFrame(rows)
    seams = table[table.policy == "Base"]

    def passes(panel):
        checks = benchmark.gates(panel, seams).set_index("gate")
        return checks.at["Gate_C_Mechanism_Ordering", "passed"]

    assert passes(table)
    for method, field, value in [
        (benchmark.V2, "invalid", 17),
        (benchmark.EMP, "archive_differences", 1),
    ]:
        changed = table.copy()
        changed.loc[(table.domain == "exiD") & (table.method == method), field] = value
        assert not passes(changed)
    for deployment in ("conservative", "Continuation B"):
        for field, value in [("invalid", 1), ("violations", 2)]:
            changed = table.copy()
            changed.loc[table.policy == deployment, field] = value
            assert not passes(changed)


def test_shield_and_corridor():
    assert policy.SHIELD_STEPS == 10
    stopped = policy.shield(
        np.array([0.0, 0.79, 0.0, 40.0]),
        [4.0, 2.0],
        np.zeros(2),
        np.array([0.0, 0.04]),
        (-1.0, 1.0),
    )
    assert stopped[1] == 0.02
    state = np.array([0.0, 0.99, 0.0, 30.0])
    result = policy.shield(
        state, [4.0, 2.0], np.zeros(2), np.array([0.0, 0.05]), (-1.0, 1.0)
    )
    assert 0 <= result[1] < 0.05
    assert (
        0.99 + sum(0.04 * 30 * np.sin(0.04 * tick * result[1]) for tick in range(1, 11))
        <= 1
    )
    corridor = np.ones((150, 6))
    assert policy.own_corridor(corridor, False) is corridor


def test_first_handover():
    from hierarchical_world_model.comparison.style_evaluation import prefix_difference

    base = dict(states=np.zeros((6, 3, 4)), handover=[(2, 1), (4, 2)])
    other = dict(base, states=base["states"].copy())
    other["states"][3, 2, 0] = 1.0
    assert prefix_difference(base, other) == (0.0, 1)
    other["states"][2, 0, 0] = -0.0
    with pytest.raises(AssertionError):
        prefix_difference(base, other)


def test_shift_prefix(monkeypatch):
    import pandas as pd

    from hierarchical_world_model.comparison import style_evaluation as pilot

    if not (style.ROOT / "highD/style_takeover/residual_policy.pt").exists():
        mean, sigma = style.prior("highD", np.full((2, 6), 0.3))
        models = style.Encoder("highD", mean, sigma), style.Residual()
        monkeypatch.setattr(policy, "models", lambda domain: models)

    index = next(
        index
        for index in range(100)
        if pilot.case("highD", "val", index)[1][:, 1].all()
    )
    jobs = pd.DataFrame([dict(index_id=index, slot=1)])
    traces = [
        next(pilot.high_batch(jobs, "val", (policy.V2,), shift))[2]
        for shift in (0.0, -1.5, 1.5)
    ]
    for trace in traces[1:]:
        assert np.array_equal(trace[:51], traces[0][:51])
        assert not np.array_equal(trace[51:, 1], traces[0][51:, 1])
