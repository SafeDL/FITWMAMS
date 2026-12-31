"""P1-2 开发归档及分片契约，仅解码文件和使用测试替身。"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ads.comparison import search_to_handback_conversion as conversion
from tools import colab_runner


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    root = tmp_path_factory.mktemp("index")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            conversion.supply, "initialize", lambda *a: pytest.fail("禁止初始化策略")
        )
        conversion.build_index(root)
    return root / "shard_index.json"


@pytest.fixture(scope="module")
def tasks(index):
    return conversion._read_index(index)[0]["tasks"]


def test_full_pool_and_colab_layout(index, tasks):
    manifest = json.loads(index.read_text())
    assert manifest["anchors"] == {
        "exiD": 1307,
        "rounD": 1761,
        "total": 3068,
        "shared": 103,
    }
    assert len(manifest["receipts"]) == 12
    assert Counter(t["group"] for t in tasks.values() if len(t["owners"]) == 2) == {
        "exiD": 21,
        "rounD": 82,
    }
    assert Counter(
        (o["domain"], o["method"]) for t in tasks.values() for o in t["owners"]
    ) == {
        ("exiD", "cem"): 681,
        ("exiD", "adaptive_default"): 647,
        ("rounD", "cem"): 921,
        ("rounD", "adaptive_default"): 922,
    }
    shards = manifest["shards"]
    assert len(shards) == 24
    assert conversion._layout(dict(reversed(list(tasks.items())))) == shards
    assert Counter(k for s in shards for k in s["instance_ids"]) == Counter(
        tasks.keys()
    )
    remote_shards = colab_runner.build_manifest("p1_2")["shards"]
    for local, remote in zip(shards, remote_shards, strict=True):
        for key in (
            "domain",
            "shard_id",
            "start",
            "stop",
            "q_count",
            "refine_step_cap",
        ):
            assert local[key] == remote[key]
        assert local["refine_step_cap"] == 16_688
        assert len(local["instance_ids"]) == local["q_count"]


def test_reject_missing_or_changed_task(tasks, index, tmp_path):
    missing = tasks.copy()
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError, match="去重锚点不符.*各轮归属"):
        conversion._anchors(missing)
    changed = json.loads(index.read_text())
    changed["shards"][0]["instance_ids"].reverse()
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="摘要"):
        conversion._read_index(path)
    with pytest.raises(ValueError, match="未知分片"):
        conversion.run_shard(index, "p1_2_exiD_10", tmp_path)


@pytest.mark.parametrize("domain", ["exiD", "rounD"])
def test_adapter_preserves_source_and_native_identity(tasks, tmp_path, domain):
    task = next(t for t in tasks.values() if t["group"] == domain)
    raw = pd.read_pickle(task["path"])
    assert {"Q", "outcome_sha256"}.isdisjoint(raw)
    adapted = conversion._adapt(task, tmp_path)
    trace = pd.read_pickle(adapted["path"])
    assert trace["Q"] is True and trace["outcome_sha256"] == task["outcome_sha256"]
    for key in ("states", "commands", "visible"):
        np.testing.assert_array_equal(trace["student"][key], raw["student"][key])
    assert conversion.sha256(Path(task["path"])) == task["archive"]
    for key, bad in (
        ("policy_stream", None),
        ("root_id", ""),
        ("ads_steps", np.nan),
        ("offroad", "False"),
        ("archive", "wrong"),
    ):
        with pytest.raises(ValueError):
            conversion._adapt(dict(task, **{key: bad}), tmp_path)
    local = tmp_path / "changed.pkl"
    raw["Q"] = False
    pd.to_pickle(raw, local)
    with pytest.raises(ValueError, match="冲突字段"):
        conversion._adapt(
            dict(task, path=str(local), archive=conversion.sha256(local)), tmp_path
        )
    del raw["Q"]
    raw["student"]["commands"][0, 0, 0] = np.nan
    pd.to_pickle(raw, local)
    with pytest.raises(ValueError, match="commands"):
        conversion._adapt(
            dict(task, path=str(local), archive=conversion.sha256(local)), tmp_path
        )


def _write_fixture(row, out_root, found):
    """生成与 solve 同列的合成结果，不执行物理步。"""
    key = row["instance_id"]
    folder = conversion.supply.folder(row["group"], out_root) / "cases" / key
    folder.mkdir(parents=True)
    cost = row["ads_steps"] + 149 * (1 + int(found))
    trial = {
        "start": 0,
        "frame": 0,
        "count": 2,
        "mode": "yield",
        "strength": 1.0,
        "steps": 149,
        "replay_steps": 149 if found else 0,
        "qualified": found,
        "returned": 5,
        "energy": 0.125,
        "reason": "safe" if found else "collision",
        "digest": "a" * 64,
        "cumulative": cost,
    }
    pd.DataFrame([trial]).to_csv(folder / "attempts.csv.gz", index=False)
    choices = []
    for arm in conversion.handback.ARMS:
        chosen = found and arm == "minimal"
        choice = {
            "instance_id": key,
            "arm": arm,
            "found": chosen,
            "censored": False,
            "outcome": "qualified" if chosen else "no_verified_response_in_grid",
            "cost": cost,
        }
        if chosen:
            trace = folder / "minimal.npz"
            np.savez(
                trace,
                trace=np.zeros((150, 2, 6)),
                present=np.ones((150, 2), bool),
                commands=np.zeros((149, 2, 2)),
                actions=np.ones((2, 2)),
            )
            choice.update(trial, trace_sha256=conversion.sha256(trace))
        choices.append(choice)
    pd.DataFrame(choices).to_csv(folder / "choices.csv", index=False)


def test_resume_complete_and_restore_all_owners(monkeypatch, tmp_path, tasks):
    # 在一个分片中断一次，另一个分片缺失时禁止进入统计。
    shared = next(t for t in tasks.values() if len(t["owners"]) == 2)
    other = [
        t
        for t in tasks.values()
        if t["group"] == shared["group"]
        and len(t["owners"]) == 1
        and t["run"] == shared["run"]
    ][:2]
    keys = [t["instance_id"] for t in [shared, *other]]
    first, second = "p1_2_test_00", "p1_2_test_01"
    sample = {
        "tasks": {k: tasks[k] for k in keys},
        "shards": [
            {"shard_id": first, "instance_ids": keys[:2], "q_count": 2},
            {"shard_id": second, "instance_ids": keys[2:], "q_count": 1},
        ],
    }
    monkeypatch.setattr(conversion, "_read_index", lambda p: (sample, "locked"))
    calls = []

    def stub(row, out_root):
        assert pd.read_pickle(row["path"])["Q"]
        if len(calls) == 1 and not interrupted:
            raise InterruptedError
        calls.append(row["instance_id"])
        _write_fixture(row, out_root, row["instance_id"] == keys[0])

    monkeypatch.setattr(conversion.supply, "solve", stub)
    interrupted = False
    with pytest.raises(InterruptedError):
        conversion.run_shard(None, first, tmp_path)
    interrupted = True
    checkpoint = tmp_path / f"{first}.json"
    assert len(json.loads(checkpoint.read_bytes())["results"]) == 1
    checkpoint.with_suffix(".json.tmp").write_bytes(b"{")
    rows = conversion.run_shard(None, first, tmp_path)
    assert [r["k_star"] for r in rows] == [2, None]
    assert all(r["nonfinite_count"] == 0 for r in rows)
    assert conversion.run_shard(None, first, tmp_path) == rows
    with pytest.raises(ValueError, match="分片缺失"):
        conversion.summarize(None, tmp_path, tmp_path)
    with monkeypatch.context() as patch:

        def interrupt_manifest(path, payload):
            raise InterruptedError

        patch.setattr(conversion, "_atomic", interrupt_manifest)
        with pytest.raises(InterruptedError):
            conversion.run_shard(None, second, tmp_path / "nested")
    assert not (tmp_path / "nested" / f"{second}.json").exists()
    conversion.run_shard(None, second, tmp_path / "nested")
    assert calls == keys
    tables = conversion.summarize(None, tmp_path, tmp_path)
    stats = tables["conversion_summary"].query("scope_run == 'pooled'")
    assert stats.Q.sum() == 4 and stats.H.tolist() == [1, 1]
    assert stats.K_d_star.tolist() == [1, 1]
    assert stats.H_cells_12.eq(1).all() and stats["H_guidance_cover_1m"].eq(1).all()
    assert stats.H_per_search_step.eq(1 / 450000).all()
    assert stats.H_per_total_step.eq(1 / stats.total_steps).all()
    assert len(tables["coverage_12cells"]) == 4 * 12
    bill = tables["unique_billing"].iloc[0]
    assert (bill.unique_Q, bill.unique_H, bill.owners) == (3, 1, 4)
    assert bill.shared_steps_saved == rows[0]["physical_steps"]
    assert bill.physical_steps == stats.refine_steps.sum() - bill.shared_steps_saved
    data = json.loads(checkpoint.read_bytes())
    data["results"][0]["physical_steps"] = 16689
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="与逐例明细不符"):
        conversion.run_shard(None, first, tmp_path)
    data["results"].pop()
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="分片缺失"):
        conversion.summarize(None, tmp_path, tmp_path)


def test_reject_nonfinite_and_excessive_cost(tasks, tmp_path):
    row = next(iter(tasks.values()))
    _write_fixture(row, tmp_path, True)
    case = (
        conversion.supply.folder(row["group"], tmp_path) / "cases" / row["instance_id"]
    )
    path = case / "attempts.csv.gz"
    attempts = pd.read_csv(path)
    attempts.assign(energy=np.inf).to_csv(path, index=False)
    with pytest.raises(ValueError, match="nonfinite_count=1"):
        conversion._case_result(row, case, 1.0)
    cap = conversion.REFINE_STEP_CAP
    attempts.assign(steps=cap + 1 - row["ads_steps"] - 149, cumulative=cap + 1).to_csv(
        path, index=False
    )
    choices = case / "choices.csv"
    pd.read_csv(choices).assign(cost=cap + 1).to_csv(choices, index=False)
    with pytest.raises(ValueError, match="计费"):
        conversion._case_result(row, case, 1.0)


def test_zero_success_and_zero_gain_prefix(tasks):
    task = next(iter(tasks.values()))
    pool = conversion._owners(
        {task["instance_id"]: task},
        {
            task["instance_id"]: {
                "physical_steps": 500,
                "found_H": False,
                "k_star": None,
                "censored": False,
            }
        },
    ).iloc[:1]
    stats, cells, roster = conversion._summarize_pool(pool, {})
    assert roster.empty and len(cells) == 12
    assert stats["H"] == stats["K_d_star"] == stats["H_cells_12"] == 0
    repeated = pd.concat([pool, pool.assign(instance_id="different")]).assign(
        found_H=True, k_star=1
    )
    shape = pd.read_pickle(task["path"])["shape"]
    stats, _, roster = conversion._summarize_pool(
        repeated, dict.fromkeys(repeated.instance_id, shape)
    )
    assert stats["H"] == 2 and stats["K_d_star"] == 1
    assert roster.marginal_gain.gt(0).all()
