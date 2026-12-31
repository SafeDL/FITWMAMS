"""P1-3 只读封存输入或使用内存替身，不初始化策略或执行物理仿真。"""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ads.comparison import avoidability_library_audit as audit


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    folder = tmp_path_factory.mktemp("roster")
    manifest = audit.build_roster(folder)
    path = folder / "roster.csv.gz"
    data, key = audit.load_roster(path)
    return data, key, manifest, path


def test_frozen_quotas_and_repeatability(frozen, tmp_path):
    data, key, manifest, path = frozen
    assert audit.build_roster(tmp_path) == manifest
    assert path.read_bytes() == (tmp_path / path.name).read_bytes()
    assert key == manifest["roster_sha256"]
    assert manifest["master_seed"] == 20260926
    assert len(data) == 803 and data.Q.sum() == 500
    assert data.instance_id.nunique() == manifest["unique_scenes"] == 802
    assert data[data.instance_id.duplicated()].instance_id.tolist() == [audit.SHARED]
    shared = data[data.instance_id == audit.SHARED]
    assert shared.attempt.eq(1557).all() and not shared.Q.any()
    assert shared.policy_stream.nunique() == shared.outcome_sha256.nunique() == 2
    pools = [(621, 1), (1416, 2), (515, 288), (808, 168), (713, 271)]
    for policy, (q, exhausted) in zip(audit.GROUPS, pools, strict=True):
        part = data[data.policy == policy]
        assert part.instance_id.is_unique and part.outcome_sha256.is_unique
        assert part.Q.sum() == 100 and (~part.Q).sum() == min(exhausted, 100)
        stats = manifest["policies"][policy]
        assert (stats["Q"]["available"], stats["exhausted"]["available"]) == (q, exhausted)
        assert stats["Q"]["selected"]["unique_roots"] == part[part.Q].root_id.nunique()
    assert list(audit.CAPS.values()) == [285633, 288166, 536400, 536400, 536400]
    assert sum(audit.CAPS.values()) == 803 * 2533 + 500 * 298 == 2182999
    with (tmp_path / path.name).open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="名单校验"):
        audit.load_roster(tmp_path / path.name)


def test_anchors_are_checked(tmp_path, monkeypatch):
    anchors = pd.read_csv(audit.ANCHOR)
    anchors.loc[0, "censored"] = 1
    anchors.loc[1, "no_verified_alternative"] = 0
    path = tmp_path / "anchors.csv"
    anchors.to_csv(path, index=False)
    monkeypatch.setattr(audit, "ANCHOR", path)
    with pytest.raises(ValueError, match="(?s)censored.*no_verified_alternative"):
        audit.pool()


def test_all_actions_are_nested_and_native(frozen):
    from ads.common.expert import Candidate
    from ads.common.lanelet_native import due
    from ads.common.lanelet_witness import DECISION_FRAMES, RESPONSE_FAMILIES, Response
    from ads.comparison.highD.traffic_modes import candidates
    from ads.flow_planner.rounD import observed_witness as ring

    data = frozen[0]
    for row in data.to_dict("records"):
        trace = audit.archive(row)
        schedule = audit.schedule(row)
        assert schedule[0] is None and schedule[1::2] == schedule[2::2]
        assert len(schedule) == (19 if row["Q"] else 17)
        options = json.loads(row["additions"])
        assert len(options) == len(set(map(audit.encode, options))) == 8
        spec = None
        if row["Q"]:
            spec = json.loads(row["original"])
            assert len(audit.archived_digest(row["domain"], trace, spec)) == 64
            start = spec.pop("start")
            assert 0 <= start < row["ads_steps"]
        if row["domain"] == "highD":
            native = set(candidates(trace["entry"].event))
            assert not native.intersection(Candidate(**a) for a in options)
            if spec:
                assert start == 0 and Candidate(**spec) in native
        elif row["domain"] == "rounD":
            native = (*ring.strategies("rear"), ring.GAP_PACE, ring.GAP_YIELD)
            params = {(s.family, s.pace, s.acceleration) for s in native}
            assert not params.intersection(
                (s["family"], s["pace"], s["acceleration"]) for s in options
            )
            if spec:
                assert start % ring.DECISION_FRAMES == 0 and audit.ring_response(spec) in native
        else:
            assert all(
                Response(**a) not in RESPONSE_FAMILIES[a["kind"]] and a["offset"] for a in options
            )
            if spec:
                assert due(start) if row["domain"] == "exiD" else start % DECISION_FRAMES == 0
                if spec["kind"] != "geometry":
                    assert Response(**spec) in RESPONSE_FAMILIES[spec["kind"]]


def test_reached_prefix_and_legal_exit(monkeypatch):
    from ads.carl.exiD import highway_witness

    states = np.zeros((11, 2, 6))
    commands = np.zeros((10, 2, 2))
    visible = np.ones((11, 2), dtype=bool)
    student = {"states": states, "visible": visible, "commands": commands}
    world = SimpleNamespace(
        frame=10,
        complete=True,
        first_violation=None,
        collision_pairs=[],
        offroad=np.zeros(2, bool),
        trace=states.copy(),
        commands=commands,
        present=visible,
    )

    def execute(entry, assets, prefix, response):
        assert prefix.shape == (5, 2) and response.kind == "yield"
        return world, []

    monkeypatch.setattr(highway_witness, "execute_response", execute)
    spec = {"start": 5, "kind": "yield", "preferred": -3.0}
    args = ("exiD", None, None, None, student, spec)
    assert audit.execute_action(*args)["safe"]
    world.offroad[1] = True
    assert not audit.execute_action(*args)["safe"]
    world.trace[5, 1, 0] = 1e-6
    assert not audit.execute_action(*args)["safe"]
    world.trace[5, 1, 0] = 1
    with pytest.raises(ValueError, match="前缀"):
        audit.execute_action(*args)


def test_cp_upper():
    assert audit.cp_upper(0, 100) == pytest.approx(1 - 0.05**0.01)
    assert audit.cp_upper(0, 1) == pytest.approx(0.95)
    assert audit.cp_upper(1, 2) == pytest.approx(0.95**0.5)
    assert audit.cp_upper(2, 2) == 1
    with pytest.raises(ValueError):
        audit.cp_upper(0, 0)


def fake_result(steps, safe=False, signature="a"):
    return {"steps": steps, "safe": safe, "signature": signature * 64}


def test_resume_interruption_and_cap(frozen, tmp_path, monkeypatch):
    data, key, _, path = frozen
    part = data[data.policy == "highD_carl"].iloc[:2]
    monkeypatch.setattr(audit, "load_roster", lambda _: (part, key))
    calls = []

    @contextmanager
    def fake_executor(policy):
        def prepare(row):
            def run(action):
                calls.append(action)
                if len(calls) == 3:
                    raise RuntimeError("模拟中断")
                return fake_result(row["ads_steps"] if action is None else 149, action is not None)

            return run

        yield prepare

    monkeypatch.setattr(audit, "executor", fake_executor)
    args = path, "highD_carl", tmp_path
    with pytest.raises(RuntimeError, match="模拟中断"):
        audit.run_policy(*args)
    with monkeypatch.context() as patch:
        patch.setitem(audit.CAPS, "highD_carl", 1)
        with pytest.raises(ValueError, match="预算"):
            audit.run_policy(*args)
    audit.run_policy(*args)
    audit.run_policy(*args)
    assert len(calls) == 17 + 19 + 1 and calls.count(None) == 2
    row = part.iloc[0].to_dict()
    _, state = audit.checkpoint(tmp_path / "highD_carl", row, key)
    assert state["interrupted"] == 1
    assert audit.check_state(row, state, key) == row["ads_steps"] + 17 * 149
    with pytest.raises(ValueError, match="分片"):
        audit.check_state(row, state, "changed")
    state["runs"][1]["steps"] = 150
    with pytest.raises(ValueError, match="无效"):
        audit.check_state(row, state, key)


def test_summary_exact_denominators_and_disagreement(frozen, tmp_path):
    data, key, _, path = frozen
    for policy in audit.GROUPS:
        folder = tmp_path / policy
        folder.mkdir()
        (folder / "roster.sha256").write_text(key)
    with pytest.raises(ValueError, match="未完成"):
        audit.summarize(path, tmp_path)
    for row in data.to_dict("records"):
        file, state = audit.checkpoint(tmp_path / row["policy"], row, key)
        runs = [fake_result(row["ads_steps"])]
        runs.extend(fake_result(149) for _ in audit.schedule(row)[1:])
        runs[1:3] = [fake_result(149, True), fake_result(149, True)]
        if row["instance_id"] == audit.SHARED:
            runs[2] = fake_result(149, True, "b")
        state["runs"] = runs
        file.write_text(json.dumps(state))
    report = audit.summarize(path, tmp_path)
    assert report["physical_steps"] == 2182999 - (149 - data.ads_steps).sum()
    assert len(report["policies"]) == 5
    for stats in report["policies"]:
        assert stats["original_pass_rate"] == 1
        assert stats["failure_upper95"] == pytest.approx(0.02951305)
        assert stats["action_pairs"] == 900 + 8 * stats["exhausted"]
    carl, dp, exid = report["policies"][:3]
    assert carl["rescued"] == 0 and carl["classification_agreement_rate"] == 1
    assert carl["replay_agreement_rate"] == pytest.approx(907 / 908)
    assert dp["rescue_rate"] == 0.5
    assert exid["rescue_rate"] == 1 and exid["classification_agreement_rate"] == 0.5
    assert len(pd.read_csv(tmp_path / "audit_cases.csv.gz")) == 803
    assert json.loads((tmp_path / "audit_summary.json").read_text()) == report
    for text in ("1 / 2", "2.95%", "谱系", "物理不可避免"):
        assert text in "".join(report["notes"])


@pytest.mark.parametrize("policy", audit.GROUPS)
def test_action_adapter_reconstructs_archived_evidence(policy, frozen, monkeypatch):
    """原生执行入口仅返回已封存的数组，不构造物理世界。"""
    import io

    from ads.carl.exiD import highway_witness
    from ads.common import expert, lanelet_witness
    from ads.flow_planner.rounD import budgeted_search, observed_witness

    data = frozen[0]
    row = data[data.policy.eq(policy) & data.Q].iloc[0].to_dict()
    trace = audit.archive(row)
    spec = json.loads(row["original"])
    domain = row["domain"]
    saved = trace["original"]
    if domain == "highD":

        def straight(item, factory, candidate, *, purpose):
            assert candidate.lane_id == spec["lane_id"] and candidate.speed == spec["speed"]
            assert purpose == "repair"
            return SimpleNamespace(**saved, success=True, progress=1.0)

        monkeypatch.setattr(expert, "execute_candidate", straight)
    elif domain == "rounD":
        with np.load(io.BytesIO(saved)) as proof:
            world = SimpleNamespace(
                trace=proof["trace"],
                commands=proof["commands"],
                present=proof["present"],
                frame=149,
            )
        monkeypatch.setattr(budgeted_search, "make_world", lambda *_: world)
        monkeypatch.setattr(budgeted_search, "observe", lambda w: w)
        monkeypatch.setattr(observed_witness, "safe", lambda w: w is world)

        def ring(scene, reference, assets, response, prefix, factory, observer):
            wrapped = factory(scene, reference, assets)
            assert isinstance(wrapped, observed_witness.CausalResponseWorld)
            assert observer(wrapped) is world
            assert response.name == spec["name"] and len(prefix) == spec["start"]
            return wrapped, []

        monkeypatch.setattr(observed_witness, "execute", ring)
    else:
        start, record = saved[spec["kind"]]
        world = SimpleNamespace(
            trace=record["states"],
            commands=record["commands"],
            present=record["visible"],
            frame=len(record["commands"]),
            complete=True,
            first_violation=None,
            offroad=np.zeros(2, bool),
            collision_pairs=[],
        )

        def lane(*args):
            prefix, response = args[-2:]
            assert response.kind == spec["kind"] and len(prefix) == start
            return world, []

        if domain == "exiD":
            monkeypatch.setattr(highway_witness, "execute_response", lane)
        else:
            monkeypatch.setattr(lanelet_witness, "execute", lane)
    result = audit.execute_action(domain, trace["entry"], None, None, trace["student"], spec)
    assert result["safe"] and result["signature"] == row["original_signature"]


def test_new_action_can_preserve_class_when_original_fails(frozen, tmp_path):
    data, key, _, _ = frozen
    row = data[data.Q].iloc[0].to_dict()
    _, state = audit.checkpoint(tmp_path, row, key)
    runs = [fake_result(row["ads_steps"])] + [fake_result(149, True) for _ in range(18)]
    runs[2] = fake_result(149, False)
    state["runs"] = runs
    result = audit.outcome(row, state, key)
    assert not result["original_pass"] and result["classification_agreement"]
    assert result["added_pass"] and not result["rescued"]
    assert result["identical_pairs"] == 8
