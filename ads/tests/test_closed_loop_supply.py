"""供材身份、离线选材信息边界与独立配额契约。"""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ads.common import handback
from ads.common.counterfactual_world import CELLS
from ads.comparison import closed_loop_supply as supply
from ads.comparison.protocol import seed, sha256


def test_worker_reuses_round_decoder_graph(tmp_path, monkeypatch):
    original, wrapped = object(), object()
    network = SimpleNamespace(decoder=original)
    events = []

    class Evaluator:
        def __init__(self, domain, planner):
            self.policy = SimpleNamespace(network=network)
            self.assets = None

    @contextmanager
    def graph(domain, policy):
        assert domain == "rounD" and policy.network.decoder is original
        events.append("enter")
        policy.network.decoder = wrapped
        try:
            yield
        finally:
            policy.network.decoder = original
            events.append("exit")

    def replay(row, evaluator, assets, factory):
        assert evaluator.policy.network.decoder is wrapped
        events.append(row["instance_id"])
        return SimpleNamespace(execute=None), (0, 5), "a" * 64

    grid = SimpleNamespace(
        cost=3,
        records={0: {"steps": 2, "replay_steps": 0}},
        winners={},
        censored=False,
        reason=lambda arm: "none",
    )
    monkeypatch.setattr(supply, "Evaluator", Evaluator)
    monkeypatch.setattr(supply.ring.traffic.initial, "world_setup", lambda: (None,))
    monkeypatch.setattr(supply.traffic, "flow_decoder_graph", graph)
    monkeypatch.setattr(
        supply.traffic, "integrated_world", lambda domain: nullcontext()
    )
    monkeypatch.setattr(supply, "replay_student", replay)
    monkeypatch.setattr(
        handback, "Study", lambda *args: SimpleNamespace(run=lambda: grid)
    )
    supply.initialize.cache_clear()
    try:
        for key in ("first", "second"):
            row = {
                "group": "rounD",
                "instance_id": key,
                "ads_steps": 1,
                "collision": True,
                "offroad": False,
            }
            supply.solve(row, tmp_path)
        assert events == ["enter", "first", "second"]
        assert network.decoder is wrapped
        supply.initialize("inD")
        assert network.decoder is original
    finally:
        supply.initialize.cache_clear()
    assert events == ["enter", "first", "second", "exit"]


@pytest.mark.parametrize("terminal,reason", [(4, "collision"), (5, "offroad")])
def test_withdraw_first_at_or_after_failure(tmp_path, monkeypatch, terminal, reason):
    frames = tuple(range(0, handback.HORIZON, 5))
    prefix = {"states": np.arange(terminal + 1)}
    digest = supply.handback_lqr.digest(prefix)
    executed = []

    def execute(spec):
        assert spec.full or frames[spec.start] < terminal
        executed.append(spec)
        if spec == handback.Intervention(0, 2, "brake"):
            trace = {"states": np.arange(handback.HORIZON + 1)}
            verified = supply.handback_lqr.digest(trace)
            return handback.Result(handback.HORIZON, "safe", 10, 1.0, verified, trace)
        return handback.Result(terminal, reason, -1, 0.0, digest)

    monkeypatch.setattr(supply, "initialize", lambda group: (None, None))
    monkeypatch.setattr(
        supply.traffic, "integrated_world", lambda domain: nullcontext()
    )
    monkeypatch.setattr(
        supply,
        "replay_student",
        lambda *args: (SimpleNamespace(execute=execute), frames, digest),
    )
    row = {
        "group": "rounD",
        "instance_id": "early",
        "ads_steps": terminal,
        "collision": reason == "collision",
        "offroad": reason == "offroad",
    }
    supply.solve(row, tmp_path)
    assert any(s.full for s in executed)
    root = supply.folder("rounD", tmp_path) / "cases/early"
    trials = supply.read_csv(root / "attempts.csv.gz")
    failed = trials.loc[trials.frame.eq(5)]
    assert len(failed) == 1
    first = failed.iloc[0]
    assert first.phase == "withdraw" and first.reason == reason
    assert first.steps == terminal and first.replay_steps == 0
    assert first.digest == digest and first.returned == -1
    assert first.energy == 0.0 and not first.qualified
    choices = supply.read_csv(root / "choices.csv").set_index("arm")
    assert choices.at["minimal", "count"] == 2
    assert not choices.at["minimal", "safe_without_first"]
    cost = terminal + trials.steps.sum() + trials.replay_steps.sum()
    assert choices.cost.eq(cost).all() and cost <= handback.CAP


def test_hash_columns_never_inferred(tmp_path, monkeypatch):
    columns = (
        "digest",
        "trace_sha256",
        "instance_id",
        "root_id",
        "outcome_sha256",
        "root_sha256",
        "exogenous_sha256",
        "policy_stream",
        "archive",
    )
    hashes = ["09e343548528576e0123456789abcdef", "00000123", "09e999999", "1e04"]
    native = pd.read_csv

    def checked(path, **kwargs):
        assert all(kwargs["dtype"][name] is str for name in columns)
        return native(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", checked)
    for i, name in enumerate(
        ("choices.csv", "choices.csv", "attempts.csv.gz", "roster.csv")
    ):
        path = tmp_path / str(i) / name
        path.parent.mkdir()
        expected = hashes[i:] + hashes[:i]
        pd.DataFrame(dict.fromkeys(columns, expected)).to_csv(path, index=False)
        table = supply.read_csv(path)
        for column in columns:
            assert table[column].tolist() == expected
            assert all(isinstance(value, str) for value in table[column])


def _pool(tmp_path):
    keys = sorted(
        (f"case-{i}" for i in range(96)),
        key=lambda k: seed("closed_loop_supply", k),
    )
    path = tmp_path / "trace.pkl.gz"
    shape = {
        "ego": np.zeros((31, 2)),
        "npc": np.empty((31, 0, 2)),
        "duration_s": 2.0,
    }
    pd.to_pickle({"shape": shape}, path)
    # 默认序前段谱系集中，首批独立种子仍集中在同一个风险交互分层。
    cells = [CELLS[0] if i < 60 else CELLS[1 + i % 11] for i in range(len(keys))]
    return pd.DataFrame(
        {
            "instance_id": keys,
            "root_id": [f"seed-{max(i - 24, 0)}" for i in range(len(keys))],
            "outcome_sha256": keys,
            "risk_band": [cell[0] for cell in cells],
            "causal_class": [cell[1] for cell in cells],
            "run": 0,
            "attempt": range(len(keys)),
            "root_sha256": keys,
            "exogenous_sha256": keys,
            "policy_stream": keys,
            "path": str(path),
            "archive": sha256(path),
            "F": True,
            "Q": True,
            "collision": True,
            "offroad": False,
            "ads_steps": 100,
        }
    )


def _choices(root, keys):
    root.mkdir(parents=True)
    mode = "witnessed_Q" if len(keys) >= 64 else "expanded_F"
    (root / "protocol.json").write_text(json.dumps({"pool_mode": mode}))
    for i, key in enumerate(keys):
        dest = root / "cases" / key
        dest.mkdir(parents=True)
        single = i in (0, 1, 25, 28, 40)
        counts = {"full": 0, "single": 1, "fixed": 4, "minimal": 1 if single else 2}
        passed = {
            "full": True,
            "single": single,
            "fixed": i < 80 and i % 2 == 0,
            "minimal": i < 90,
        }
        records = []
        for arm in handback.ARMS:
            file = dest / (arm + ".npz")
            if passed[arm]:
                np.savez(file, count=counts[arm])
            records.append(
                {
                    "instance_id": key,
                    "arm": arm,
                    "cost": 501,
                    "steps": 149,
                    "found": passed[arm],
                    "count": counts[arm],
                    "returned": 10 if counts[arm] else -1,
                    "trace_sha256": sha256(file) if passed[arm] else "",
                }
            )
        pd.DataFrame(records).to_csv(dest / "choices.csv", index=False)


def test_ranking_precedes_supervision_and_quotas_are_independent(tmp_path, monkeypatch):
    pool = _pool(tmp_path)
    keys = pool.instance_id.tolist()
    reader = supply.read_csv
    rankings = []

    def read(path, **kwargs):
        if path.name == "choices.csv":
            protocol = json.loads((path.parents[2] / "protocol.json").read_text())
            assert len(protocol["offline_ranking"]) == len(pool)
        return reader(path, **kwargs)

    monkeypatch.setattr(supply, "read_csv", read)
    monkeypatch.setattr(
        supply,
        "population",
        lambda group, output, **kw: (pool.iloc[::-1], "witnessed_Q"),
    )
    for label, order in (("forward", keys), ("reversed", keys[::-1])):
        output = tmp_path / label
        root = supply.folder("carl", output)
        _choices(root, order)
        roster, capacity = supply.select("carl", out_root=output)
        spec = json.loads((root / "protocol.json").read_text())
        rankings.append(spec["offline_ranking"])
        assert 0 < spec["full_pool_ratio_lower_bound"] < 1
        assert spec["full_pool_utility"] < spec["all_separated_upper_bound"]
        metrics = capacity.set_index("candidate")
        assert set(metrics.index) == set(supply.CANDIDATES)
        assert metrics.total_refine_steps.eq(501 * len(keys)).all()
        assert metrics.loc["adaptive_fixed_k1", "selected"] == 5
        assert metrics.loc["adaptive_fixed_k1", "shortfall"] == 27
        assert metrics.loc["adaptive_fixed_k1", "unique_roots"] == (
            4 if label == "forward" else 5
        )
        assert metrics.loc["adaptive_full_teacher", "selected"] == 32
        assert metrics.loc["adaptive_fixed_k4", "selected"] == 32
        assert metrics.loc["adaptive_fixed_k4", "k_gt_1"] == 32
        default = metrics.loc["adaptive_minimal_k_star"]
        greedy = metrics.loc["offline_submodular_minimal_k_star"]
        assert default.selected == greedy.selected == 32
        assert default.unique_roots == (8 if label == "forward" else 14)
        assert greedy.unique_roots == 32
        assert greedy.covered_cells_12 == 12
        assert greedy.utility_F > 2 * default.utility_F
        eligible = {
            "full": order,
            "minimal": order[:90],
            "single": [order[i] for i in (0, 1, 25, 28, 40)],
            "fixed": order[:80:2],
        }
        indexed = pool.set_index("instance_id")
        reference = indexed.loc[[k for k in keys if k in eligible["minimal"]][:32]]
        for candidate, arm in supply.CANDIDATES.items():
            ids = (
                keys
                if candidate.startswith("adaptive_")
                else [row["instance_id"] for row in rankings[-1]]
            )
            expected = indexed.loc[[k for k in ids if k in eligible[arm]][:32]]
            actual = roster[roster.candidate.eq(candidate)]
            assert actual.instance_id.tolist() == expected.index.tolist()
            assert actual.selection_rank.tolist() == [
                ids.index(k) for k in expected.index
            ]
            stats = metrics.loc[candidate]
            assert stats.max_single_root_share == (
                expected.root_id.value_counts().max() / len(expected)
            )
            assert stats.overlap_roots_vs_adaptive_min == len(
                set(expected.root_id) & set(reference.root_id)
            )
            assert stats.overlap_instances_vs_adaptive_min == len(
                set(expected.index) & set(reference.index)
            )
    assert rankings[0] == rankings[1]


def test_skewed_pool_preserves_repeated_seeds_in_both_orders(tmp_path, monkeypatch):
    pool = _pool(tmp_path)
    # 同一种子的两个新分层应优先于已有分层中的其他种子。
    pool.loc[[60, 61], "root_id"] = "seed-0"
    keys = pool.instance_id.tolist()
    monkeypatch.setattr(
        supply, "population", lambda group, output, **kw: (pool, "witnessed_Q")
    )
    root = supply.folder("carl", tmp_path)
    _choices(root, keys)
    roster, capacity = supply.select("carl", out_root=tmp_path)
    spec = json.loads((root / "protocol.json").read_text())
    frozen = [r["instance_id"] for r in spec["offline_ranking"]]
    assert frozen[:3] == [keys[0], keys[60], keys[61]]
    metrics = capacity.set_index("candidate")
    default = metrics.loc["adaptive_minimal_k_star"]
    greedy = metrics.loc["offline_submodular_minimal_k_star"]
    assert default.max_single_root_share == 25 / 32
    assert greedy.max_single_root_share == 3 / 32
    assert default.unique_roots == 8 and greedy.unique_roots == 30
    selected = roster[roster.candidate.eq(greedy.name)]
    assert selected.instance_id.tolist() == [k for k in frozen if k in keys[:90]][:32]


def test_selection_refresh_checks_original_cases_and_fixed_trace(tmp_path, monkeypatch):
    pool = _pool(tmp_path).iloc[:2]
    monkeypatch.setattr(
        supply, "population", lambda group, output, **kw: (pool, "expanded_F")
    )
    root = supply.folder("inD", tmp_path)
    _choices(root, pool.instance_id)
    supply.select("inD", out_root=tmp_path)
    protocol = root / "protocol.json"
    previous = json.loads(protocol.read_text())
    previous["candidates"].pop("adaptive_fixed_k4")
    previous["selection"] = "旧选材"
    protocol.write_text(json.dumps(previous))
    _, capacity = supply.select("inD", out_root=tmp_path)
    assert len(capacity) == 5
    assert json.loads(protocol.read_text())["candidates"] == supply.CANDIDATES
    case = root / "cases" / pool.instance_id.iloc[0]
    choices = case / "choices.csv"
    original = choices.read_bytes()
    choices.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="cases_sha256"):
        supply.select("inD", out_root=tmp_path)
    choices.write_bytes(original)
    (case / "fixed.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="轨迹"):
        supply.select("inD", out_root=tmp_path)


@pytest.mark.parametrize(
    "field,value", [("cost", handback.CAP + 1), ("returned", 0), ("arm", "full")]
)
def test_reject_incomplete_or_invalid_corrections(tmp_path, field, value):
    root = tmp_path / "supply"
    _choices(root, ["case"])
    path = root / "cases/case/choices.csv"
    rows = supply.read_csv(path)
    rows.loc[rows.arm.eq("single"), field] = value
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError):
        supply._load_choices(root, ["case"])


def test_smoke_and_formal_budget_boundaries():
    with pytest.raises(ValueError):
        supply.Campaign("carl", 0, stage="smoke", out_root=supply.ADS)
    with pytest.raises(ValueError):
        supply.Campaign("inD", 0, stage="supply", limit=15_000)


def test_consolidate_checks_all_groups_and_rejects_overlap(tmp_path, monkeypatch):
    pool = _pool(tmp_path).iloc[:2]
    monkeypatch.setattr(
        supply, "population", lambda group, output, **kw: (pool, "expanded_F")
    )
    for group, (domain, planner) in supply.GROUPS.items():
        root = supply.folder(group, tmp_path)
        _choices(root, pool.instance_id)
        supply.select(group, out_root=tmp_path)
        for run in range(supply.ROUNDS):
            path = root / "discovery" / str(run) / "supply_isolation.csv"
            path.parent.mkdir(parents=True)
            pd.DataFrame(
                [
                    {
                        "group": group,
                        "domain": domain,
                        "planner": planner,
                        "run": run,
                        "source": "history",
                        "overlap": 0,
                    }
                ]
            ).to_csv(path, index=False)
    isolation, capacity = supply.consolidate(tmp_path)
    assert len(isolation) == 15 and isolation.overlap.eq(0).all()
    assert len(capacity) == 25
    assert capacity.groupby("group").candidate.nunique().eq(5).all()
    assert capacity.max_single_root_share.eq(1).all()
    assert capacity.overlap_roots_vs_adaptive_min.eq(1).all()
    assert capacity.overlap_instances_vs_adaptive_min.eq(capacity.selected).all()
    supply.read_csv(path).assign(overlap=1).to_csv(path, index=False)
    with pytest.raises(AssertionError):
        supply.consolidate(tmp_path)


@pytest.mark.parametrize("witnessed,mode", [(63, "expanded_F"), (64, "witnessed_Q")])
def test_population_counts_distinct_outcomes_and_prefers_first_witness(witnessed, mode):
    records = [(0, False), ("unverified", False)]
    records += [(i, True) for i in range(witnessed)]
    records += [(0, True), ("unverified", False)]
    failures = pd.DataFrame(
        [
            {
                "instance_id": f"instance-{index}",
                "outcome_sha256": str(outcome),
                "run": index // 32,
                "attempt": index % 32,
                "F": True,
                "Q": qualified,
            }
            for index, (outcome, qualified) in enumerate(records)
        ]
    )
    pool, actual = supply._eligible_pool(failures)
    assert actual == mode
    assert pool.outcome_sha256.is_unique
    indexed = pool.set_index("outcome_sha256")
    assert indexed.loc["0", "instance_id"] == "instance-2"
    assert pool.Q.sum() == witnessed
    if mode == "expanded_F":
        assert indexed.loc["unverified", "instance_id"] == "instance-1"
    else:
        assert pool.Q.all()


@pytest.mark.parametrize("size", [0, 2])
def test_zero_capacity_keeps_all_denominators(tmp_path, monkeypatch, size):
    pool = _pool(tmp_path).iloc[:size].assign(Q=False)
    monkeypatch.setattr(
        supply, "population", lambda group, output, **kw: (pool, "expanded_F")
    )
    root = supply.folder("inD", tmp_path)
    root.mkdir(parents=True)
    (root / "protocol.json").write_text('{"pool_mode":"expanded_F"}')
    for key in pool.instance_id:
        dest = root / "cases" / key
        dest.mkdir(parents=True)
        pd.DataFrame(
            {
                "arm": handback.ARMS,
                "cost": 30,
                "instance_id": key,
                "found": False,
                "count": None,
                "returned": None,
            }
        ).to_csv(dest / "choices.csv", index=False)
    roster, capacity = supply.select("inD", out_root=tmp_path)
    assert roster.empty and len(capacity) == 5
    assert capacity.pool_size.eq(size).all() and capacity.selected.eq(0).all()
    assert capacity.shortfall.eq(32).all()
    assert capacity.k_eq_1.eq(0).all() and capacity.k_gt_1.eq(0).all()
    assert capacity.total_refine_steps.eq(30 * size).all()
    assert capacity.max_single_root_share.eq(0).all()
    assert capacity.overlap_roots_vs_adaptive_min.eq(0).all()
    assert capacity.overlap_instances_vs_adaptive_min.eq(0).all()


def test_receipts_exclude_smoke_and_recheck_previous_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(supply.trial, "LIMIT", 149)
    monkeypatch.setattr(supply, "reservations", lambda domain: {"history": {"old"}})
    root = supply.folder("carl", tmp_path)
    previous = set()
    source = Path(supply.__file__)
    snapshot = "0" * 64
    dependency = Path(handback.__file__)
    for run in range(3):
        path = root / "discovery" / str(run)
        path.mkdir(parents=True)
        stream = seed("physical", "highD", "closed_loop/supply", run)
        tag = {"group": "carl", "domain": "highD", "planner": "carl", "run": run}
        spec = {
            **tag,
            "method": "adaptive_default",
            "world": "M2-Final",
            "weight": "student",
            "shield": False,
            "master": supply.SEED,
            "purpose": "repair",
            "stage": "supply",
            "limit": 149,
            "frequency_hz": 25,
            "initial": supply.trial.allocation.INITIAL["highD"],
            "prior": "tail",
            "stream": stream,
            "prior_stream": seed(stream, "tail"),
            "source": {str(source): snapshot, str(dependency): sha256(dependency)},
        }
        supply.freeze(path / "protocol.json", spec)
        pd.to_pickle({"spec": spec}, path / "progress.pkl")
        data = pd.DataFrame(
            [
                {
                    "attempt": 0,
                    "instance_id": f"sample-{run}",
                    "admitted": True,
                    "root_id": f"seed-{run}",
                    "eligible": False,
                    "F": False,
                    "Q": False,
                    "f_at": None,
                    "q_at": None,
                    "outcome_sha256": None,
                    "new_failure": False,
                    "background_steps": 149,
                    "ads_steps": 0,
                    "witness_steps": 0,
                    "physical_steps": 149,
                }
            ]
        )
        data.to_csv(path / "attempts.csv.gz", index=False)
        pd.DataFrame(
            [[0, "background", 0, 149, 149]],
            columns=["attempt", "phase", "start", "paid", "end"],
        ).to_csv(path / "events.csv.gz", index=False)
        sources = {"history": {"old"}, "previous_runs": previous}
        supply.discovery.audit(data, sources, **tag).to_csv(
            path / supply.AUDIT, index=False
        )
        previous.update(supply.identities(data))
        supply.freeze(
            path / "receipt.json", {k: sha256(path / k) for k in supply._files(data)}
        )
    cases, mode = supply.population("carl", tmp_path)
    assert cases.empty and mode == "expanded_F"
    protocol = root / "protocol.json"
    current = json.loads(protocol.read_text())
    legacy = json.loads(protocol.read_text())
    assert legacy.pop("discovery_supply_source_sha256") == snapshot
    assert legacy.pop("supply_source_sha256") == sha256(source)
    legacy["sources"][str(source)] = snapshot
    protocol.write_text(json.dumps(legacy))
    supply.population("carl", tmp_path)
    assert json.loads(protocol.read_text()) == legacy
    supply.population("carl", tmp_path, refresh=True)
    assert json.loads(protocol.read_text()) == current
    with monkeypatch.context() as changed:
        changed.setattr(
            supply, "sha256", lambda p: snapshot if p == dependency else sha256(p)
        )
        with pytest.raises(ValueError, match="依赖"):
            supply.population("carl", tmp_path, refresh=True)
    assert supply._prior_runs(root / "discovery", 3, "supply") == previous
    with pytest.raises(AssertionError):
        supply._read_run("carl", 2, root, {"sample-2", "seed-0", "seed-1", "sample-0"})
    (path / "progress.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        supply.population("carl", tmp_path)
    (path / "protocol.json").write_text(json.dumps({**spec, "stage": "smoke"}))
    with pytest.raises(ValueError, match="协议"):
        supply.population("carl", tmp_path)


def test_retention_rejects_unselected_supply_identity(tmp_path, monkeypatch):
    from ads.comparison import closed_loop_training as training

    monkeypatch.setattr(
        training, "_high_retention", lambda planner: ("keep", {"held"}, [])
    )
    monkeypatch.setattr(supply, "reservations", lambda domain: {"development": {"dev"}})
    path = supply.folder("diffusion_planner", tmp_path) / "discovery/0"
    path.mkdir(parents=True)
    rows = pd.DataFrame({"admitted": [True, False], "instance_id": ["free", "held"]})
    rows.to_csv(path / "attempts.csv.gz", index=False)
    assert training.retention_source("carl", tmp_path)["overlap"]["supply"] == 0
    rows.assign(admitted=True).to_csv(path / "attempts.csv.gz", index=False)
    with pytest.raises(ValueError, match="重叠"):
        training.retention_source("carl", tmp_path)


def test_training_receipt_seals_curve_and_weights(tmp_path, monkeypatch):
    import torch

    from ads.comparison import closed_loop_training as training

    assert training.UPDATES == {
        "highD": training.high.keep.STEPS,
        "exiD": 250,
        "rounD": 1000,
        "inD": 250,
    }
    monkeypatch.setitem(training.UPDATES, "inD", 2)
    name = "adaptive_minimal_k_star"
    root = training.training("inD", tmp_path)
    dest = root / name
    dest.mkdir(parents=True)
    supply.freeze(root / "protocol.json", {"shield": False})
    curve = [
        {"update": 1, "seconds": 0.5, "tail_loss": 1.0},
        {"update": 2, "seconds": 1.2, "tail_loss": 0.25},
    ]
    training.fit.save(dest, {"p": torch.ones(1)}, [(0, 0, -1)] * 2, curve)
    roster = pd.DataFrame({"root_id": ["first"]})
    result = training._result("inD", name, roster, tmp_path, seal=True)
    assert result["final_loss"] == 0.25 and result["all_finite"]
    assert result == training._result("inD", name, roster, tmp_path)
    assert training.fit.complete(dest)
    with (dest / "curve.csv").open("a") as output:
        output.write("\n")
    with pytest.raises(ValueError, match="回执"):
        training._result("inD", name, roster, tmp_path)
    (dest / "weights.pth").write_bytes(b"changed")
    with pytest.raises(AssertionError):
        training.fit.complete(dest)


def test_training_summary_covers_five_candidates_per_group(tmp_path, monkeypatch):
    import torch

    from ads.comparison import closed_loop_training as training

    assert training.CANDIDATES == supply.CANDIDATES
    assert training.CANDIDATES["adaptive_fixed_k4"] == "fixed"
    roster = pd.DataFrame({"candidate": list(supply.CANDIDATES), "root_id": "seed"})
    config = {"shield": False, "candidates": supply.CANDIDATES}
    monkeypatch.setattr(training, "roster", lambda group, output: roster)
    monkeypatch.setattr(training, "_protocol", lambda group, output: config)
    curve = [{"update": 1, "seconds": 0.1, "correction": 1.0, "tail_loss": 0.25}]
    for group, (domain, _) in supply.GROUPS.items():
        monkeypatch.setitem(training.UPDATES, domain, 1)
        root = training.training(group, tmp_path)
        supply.freeze(root / "protocol.json", config)
        for name in supply.CANDIDATES:
            dest = root / name
            dest.mkdir()
            training.fit.save(dest, {"p": torch.ones(1)}, [(0, 0, -1)], curve)
            selected = roster[roster.candidate.eq(name)]
            training._result(group, name, selected, tmp_path, seal=True)
    summary = training.summarize(tmp_path)
    assert len(summary) == 25 and summary.all_finite.all()
    assert summary.groupby("group").candidate.nunique().eq(5).all()
    assert summary.selected.eq(1).all() and summary.updates.eq(1).all()
