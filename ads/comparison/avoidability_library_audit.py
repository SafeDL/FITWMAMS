"""P1-3 首轮可避免性动作库审计。仅 run-policy 初始化冻结策略与交通世界。"""

import argparse
import fcntl
import gzip
import hashlib
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.stats import beta

from ads.comparison import search_diversity as source
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT

MASTER_SEED = 20260926
ANCHOR = source.SUMMARY.with_name("search_avoidability.csv")
GROUPS = {
    "highD_carl": "carl",
    "highD_dp": "diffusion_planner",
    "exiD_carl": "exiD",
    "rounD_fp": "rounD",
    "inD_vp": "inD",
}
EXHAUSTED = dict(zip(GROUPS, (1, 2, 100, 100, 100), strict=True))
HORIZON = 149
NEW_COUNT = 8
CASE_CAP = (1 + 2 * NEW_COUNT) * HORIZON
ORIGINAL_CAP = 2 * HORIZON
CAPS = {p: (100 + n) * CASE_CAP + 100 * ORIGINAL_CAP for p, n in EXHAUSTED.items()}
TOTAL_CAP = 2_182_999
SHARED = "bc988b01633f8f0825152db117396e9e97d1cf5c60727bbe490ce5b90eef9abf"
NOTES = [
    "highD CaRL 和 Diffusion Planner 耗尽例仅 1 / 2 例，全取，无法达到其他三套策略的总体推断精度。",
    "每套 100 例 Q 即使零失败，单侧 95% Clopper-Pearson 失败率上界仍约 2.95%。种子谱系集中降低有效独立样本量，该界按独立二项假设计算。",
    "未找到替代动作仅表示原协议动作库下未检出，不可解释为物理不可避免。",
    "两套 highD 的 tail_prior 第 1557 次尝试共享一个场景，803 个策略与实例配对对应 802 个不同场景。",
    "新增挽救以任一新增动作双次安全且一致为准。双方向 Q 固定重验首个获采纳的动作，不重判正式 Q。",
    "物理步包含 Base、全部替代动作及其重复执行。中断时尚未提交的执行按 149 步保守计费。",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def freeze(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"拒绝覆盖不同的冻结文件 {path}")
    else:
        atomic(path, data)


def expanded(domain, entry):
    """从第 0 帧介入。参数由初态和地图确定，不访问学生未来。"""
    if domain == "highD":
        event = entry.event
        ego = event.initial_states[0]
        geometry = event.geometry
        lane = geometry.nearest_lane(ego[:2])
        speed = float(np.linalg.norm(ego[2:4]))
        options = [(lane, delta, delay) for delta in (-3, -9) for delay in (0.0, 0.4)]
        for direction in (-1, 1):
            side = geometry.adjacent_lane(lane, direction)
            require(side is not None, "highD 冻结三车道初态不符")
            options.extend((side, delta, 0.0) for delta in (-2, -8))
        actions = [
            {
                "lane_id": int(target),
                "speed": float(np.clip(speed + delta, 0.2 * speed, 45)),
                "longitudinal_start": delay,
            }
            for target, delta, delay in options
        ]
    elif domain == "rounD":
        options = [
            ("yield", 0.85, -1.5),
            ("yield", 0.85, -3.5),
            ("yield", 1.0, -2.0),
            ("yield", 1.0, -4.0),
            ("track", 0.5, 0.0),
            ("track", 0.9, 0.0),
            ("pace", 1.05, 2.0),
            ("pace", 1.2, 2.5),
        ]
        actions = [
            {"name": f"audit_{i}", "family": f, "pace": p, "acceleration": a}
            for i, (f, p, a) in enumerate(options)
        ]
    else:
        require(domain in ("exiD", "inD"), domain)
        actions = [
            {"kind": "yield" if a < 0 else "clear", "preferred": a, "offset": d}
            for a in (-4.0, -2.0, 0.8, 2.0)
            for d in (-0.35, 0.35)
        ]
    require(len(set(map(encode, actions))) == NEW_COUNT, "增配动作发生重复")
    return actions


def original(row, trace):
    if row["domain"] == "highD":
        trial = trace["trials"][-1]
        require(trial["safe"] and trial["steps"] == trial["repeat"] == HORIZON, row["path"])
        return {"start": 0, "lane_id": int(trial["lane"]), "speed": float(trial["speed"])}
    if row["domain"] == "rounD":
        require(digest(trace["original"]) == row["witness_sha256"], row["path"])
        return {"start": int(row["reached_frame"]), "name": row["witness_strategy"]}
    # 早期起点也可能有单个安全动作，必须属于最终采纳的起点与方向。
    for trial in trace["trials"]:
        family = trial["family"]
        if (
            family in trace["original"]
            and trial["safe"]
            and trial["start"] == trace["original"][family][0]
            and 0 < trial["steps"] == trial["replay_steps"] <= HORIZON
        ):
            return {
                "start": int(trial["start"]),
                "kind": family,
                "preferred": float(trial["preferred"]),
                "offset": float(trial["offset"]),
            }
    raise ValueError(f"缺失原动作 {row['path']}")


def archive(row):
    from ads.common.instances import array_hash

    path = PROJECT_ROOT / row["path"]
    require(sha256(path) == row["archive"], f"归档摘要不符 {path}")
    trace = pd.read_pickle(path)
    entry = trace["entry"]
    if row["domain"] == "highD":
        entry.validate()
        instance = entry.instance_hash
        require(
            entry.root_sample_id == row["root_id"]
            and array_hash(entry.event.exogenous_state.as_dict(), {}) == row["exogenous_sha256"]
            and array_hash({"plan": entry.event.soft_reference}, {}) == row["reference_sha256"],
            path,
        )
    else:
        meta = entry[0]
        instance = meta["instance_id"]
        if row["domain"] == "rounD":
            require(
                meta["root_id"] == row["root_id"]
                and meta["physical_key"] == row["root_sha256"]
                and meta["reference_identity"] == row["exogenous_sha256"],
                path,
            )
        else:
            require(
                meta["root_sha256"] == row["root_sha256"]
                and meta["exogenous_sha256"] == row["exogenous_sha256"],
                path,
            )
        require(digest(np.ascontiguousarray(entry[2]).tobytes()) == row["reference_sha256"], path)
    # development 分片仅在 attempts 中记录分类及行为摘要。
    require(
        instance == row["instance_id"]
        and len(trace["student"]["commands"]) == row["ads_steps"]
        and ("original" in trace) == row["Q"]
        and trace.get("Q", row["Q"]) == row["Q"]
        and trace.get("outcome_sha256", row["outcome_sha256"]) == row["outcome_sha256"],
        path,
    )
    return trace


def pool():
    anchors = pd.read_csv(ANCHOR).set_index(["group", "method"], verify_integrity=True)
    summary = source.summary()
    require(set(anchors.index) == set(summary.index), "首轮分组不一致")
    tables, inputs, errors = [], {}, []
    for (group, method), spec in summary.iterrows():
        data, folder, receipt, weight = source.cases(group, method, spec)
        key = group, method
        anchor = anchors.loc[key]
        censored = data.reason.eq("budget_censored")
        require(
            data.reason.eq("executed").equals(~censored)
            and data.Q.equals(data.q_at.notna())
            and (not censored.any() or data.loc[censored, "censored_stage"].eq("witness").all())
            and not data.loc[censored, "Q"].any(),
            f"截尾标记异常 {key}",
        )
        done = data[~censored].copy()
        actual = {
            "F": len(data),
            "Q": int(done.Q.sum()),
            "censored": int(censored.sum()),
            "no_verified_alternative": int((~done.Q).sum()),
        }
        for field in ("domain", "planner", "run", "stream", "physical_steps"):
            actual[field] = spec[field]
        for field, value in actual.items():
            if anchor[field] != value:
                errors.append(f"{key} {field} 封存 {anchor[field]} 实际 {value}")
        rel = folder.relative_to(PROJECT_ROOT)
        inputs[str(rel)] = {name: receipt[name] for name in ("protocol.json", "attempts.csv.gz")}
        inputs[str(rel)].update(
            {k: actual[k] for k in ("F", "Q", "censored", "no_verified_alternative")}
        )
        filenames = [f"traces/{a:06d}.pkl.gz" for a in done.attempt]
        tables.append(
            done.assign(
                group=group,
                method=method,
                domain=spec.domain,
                planner=spec.planner,
                stream=spec.stream,
                weight=weight,
                path=[str(rel / name) for name in filenames],
                archive=[receipt[name] for name in filenames],
            )
        )
    require(not errors, "\n".join(errors))
    return pd.concat(tables, ignore_index=True), inputs


def lineage(rows):
    counts = rows.root_id.value_counts()
    return {
        "n": len(rows),
        "unique_roots": len(counts),
        "top3": counts.head(3).tolist(),
        "max_single_root_share": float(counts.max() / len(rows)),
        "by_method": rows.method.value_counts().to_dict(),
    }


def sample(data):
    """按策略、Q/耗尽分层，在不同物理实例上等概率抽样，重复来源只保留一份。"""
    selected, stats, used = [], {}, set()
    for policy, group in GROUPS.items():
        part = data[data.group == group]
        keys = [
            "Q",
            "outcome_sha256",
            "root_id",
            "root_sha256",
            "reference_sha256",
            "exogenous_sha256",
            "policy_stream",
        ]
        require(
            part.weight.nunique() == 1
            and not part[keys].isna().any().any()
            and part.groupby("instance_id")[keys].nunique().eq(1).all().all(),
            f"{policy} 跨方法物理身份或分类冲突",
        )
        stats[policy] = {}
        for q, label in ((False, "exhausted"), (True, "Q")):
            candidates = part[part.Q == q].sort_values(["method", "attempt"])
            distinct = candidates.drop_duplicates("instance_id").copy()
            distinct["rank"] = [
                digest(f"{MASTER_SEED}/{policy}/{label}/{uid}".encode())
                for uid in distinct.instance_id
            ]
            available = distinct.sort_values("rank")
            if q:
                available = available[~available.instance_id.isin(used)]
            chosen = available.drop_duplicates("outcome_sha256").head(100).assign(policy=policy)
            stats[policy][label] = {
                "source_rows": len(candidates),
                "available": len(distinct),
                "selected": lineage(chosen) if len(chosen) else {},
            }
            expected = 100 if q else EXHAUSTED[policy]
            require(
                len(chosen) == expected,
                f"{policy} {label} 需要 {expected} 实际 {stats[policy][label]}",
            )
            selected.append(chosen)
            used.update(chosen.instance_id)
    return pd.concat(selected, ignore_index=True), stats


def validate(data):
    require(
        len(data) == 803
        and set(data.policy) == set(GROUPS)
        and data.Q.dtype == bool
        and sum(CAPS.values()) == TOTAL_CAP,
        "名单总量或预算不符",
    )
    for policy, group in GROUPS.items():
        rows = data[data.policy == policy]
        require(
            len(rows) == 100 + EXHAUSTED[policy]
            and rows.Q.sum() == 100
            and rows.group.eq(group).all()
            and rows.instance_id.is_unique
            and rows.outcome_sha256.is_unique
            and rows.weight.nunique() == 1,
            f"{policy} 配额或去重异常",
        )
    shared = data[data.instance_id.duplicated(keep=False)]
    require(
        len(shared) == 2
        and shared.instance_id.eq(SHARED).all()
        and set(shared.policy) == {"highD_carl", "highD_dp"}
        and not shared.Q.any()
        and data.drop_duplicates(["root_sha256", "reference_sha256", "exogenous_sha256"]).shape[0]
        == 802,
        "仅允许两套 highD 全取耗尽例共享封存场景",
    )


def build_roster(out_dir):
    data, inputs = pool()
    chosen, stats = sample(data)
    validate(chosen)
    originals, additions, signatures = [], [], []
    for row in chosen.to_dict("records"):
        trace = archive(row)
        action = original(row, trace) if row["Q"] else None
        originals.append(encode(action) if action else "")
        signatures.append(archived_digest(row["domain"], trace, action) if action else "")
        additions.append(encode(expanded(row["domain"], trace["entry"])))
    fields = [
        "policy",
        "group",
        "domain",
        "planner",
        "method",
        "stream",
        "attempt",
        "Q",
        "instance_id",
        "root_id",
        "root_sha256",
        "reference_sha256",
        "exogenous_sha256",
        "outcome_sha256",
        "policy_stream",
        "weight",
        "ads_steps",
        "path",
        "archive",
    ]
    roster = chosen[fields].assign(
        original=originals, original_signature=signatures, additions=additions
    )
    raw = gzip.compress(roster.to_csv(index=False, lineterminator="\n").encode(), mtime=0)
    manifest = {
        "master_seed": MASTER_SEED,
        "roster_sha256": digest(raw),
        "audit_sha256": sha256(Path(__file__)),
        "policies": stats,
        "sampling": "SHA256(master/policy/stratum/instance_id), ascending, run 0",
        "search_avoidability_sha256": sha256(ANCHOR),
        "summary_sha256": sha256(source.SUMMARY),
        "inputs": inputs,
        "policy_caps": CAPS,
        "total_cap": TOTAL_CAP,
        "Q": 500,
        "exhausted": 303,
        "policy_instances": len(roster),
        "unique_scenes": roster.instance_id.nunique(),
        "shared_exhausted": SHARED,
        "notes": NOTES,
    }
    freeze(out_dir / "roster.csv.gz", raw)
    freeze(out_dir / "roster_manifest.json", (encode(manifest) + "\n").encode())
    print(encode(stats))
    print(digest(raw), NOTES[3])
    return manifest


def load_roster(path):
    manifest = json.loads(path.with_name("roster_manifest.json").read_text())
    key = sha256(path)
    require(
        key == manifest["roster_sha256"]
        and manifest["audit_sha256"] == sha256(Path(__file__))
        and manifest["master_seed"] == MASTER_SEED
        and manifest["policy_caps"] == CAPS
        and manifest["total_cap"] == TOTAL_CAP,
        "脚本或冻结名单校验失败",
    )
    data = pd.read_csv(path, keep_default_na=False)
    validate(data)
    return data, key


def evidence(states, commands, visible=None, *, prefix=None, start=0):
    """仅比较实际执行的时段，忽略未使用的缓冲区尾部。"""
    from ads.common.instances import array_hash

    arrays = {"states": states, "commands": commands}
    if visible is not None:
        arrays["visible"] = visible
    require(
        len(states) == len(commands) + 1 and all(np.isfinite(a).all() for a in arrays.values()),
        "物理记录长度异常或非有限",
    )
    if prefix is not None:
        for name, values in arrays.items():
            stop = start + int(name != "commands")
            if np.issubdtype(values.dtype, np.floating):
                ok = np.allclose(values[:stop], prefix[name][:stop], rtol=1e-4, atol=1e-4)
            else:
                ok = np.array_equal(values[:stop], prefix[name][:stop])
            require(ok, f"已到达前缀改变 {name}")
    return array_hash(arrays, {})


def archived_digest(domain, trace, spec):
    saved = trace["original"]
    if domain == "highD":
        return evidence(saved["states"], saved["controls"])
    if domain == "rounD":
        with np.load(io.BytesIO(saved), allow_pickle=False) as record:
            return evidence(record["trace"], record["commands"], record["present"])
    start, record = saved[spec["kind"]]
    require(start == spec["start"], "原动作起点不符")
    return evidence(record["states"], record["commands"], record["visible"])


def ring_response(spec):
    from ads.flow_planner.rounD import observed_witness as ring

    if "family" in spec:
        return ring.Response(**spec)
    choices = (*ring.strategies("rear"), ring.GAP_PACE, ring.GAP_YIELD)
    return next(choice for choice in choices if choice.name == spec["name"])


def execute_action(domain, item, assets, factory, student, spec):
    """用原生跟踪器执行一次，控制器只接收已到达的前缀。"""
    action = spec.copy()
    start = action.pop("start", 0)
    require(0 <= start < len(student["commands"]), "介入时刻超出已到达前缀")
    decisions = None
    if domain == "highD":
        from ads.common.expert import Candidate, execute_candidate

        require(start == 0, "直道仅支持初态介入")
        result = execute_candidate(item, factory, Candidate(**action), purpose=item.purpose)
        steps = len(result.controls)
        safe = result.success and result.progress > 0 and steps == HORIZON
        signature = evidence(result.states, result.controls, prefix=student)
    else:
        prefix = student["commands"][:start, 0]
        if domain == "rounD":
            from ads.flow_planner.rounD import budgeted_search as base
            from ads.flow_planner.rounD import observed_witness as ring

            # 与 observed_witness.solve 一致，邻车路线从当前观测重建。
            def causal(*args):
                return ring.CausalResponseWorld(base.make_world(*args))

            wrapped, _ = ring.execute(
                item[1],
                item[2],
                assets,
                ring_response(action),
                prefix,
                causal,
                lambda world: base.observe(world.actual),
            )
            world = wrapped.actual
            safe = ring.safe(world)
        else:
            from ads.common import lanelet_witness as lane

            response = lane.Response(**action)
            if domain == "exiD":
                from ads.carl.exiD.highway_witness import execute_response

                world, decisions = execute_response(item, assets, prefix, response)
            else:
                from ads.flow_planner.rounD.gate_a_adapters import NativeTracker

                world, _ = lane.execute(item, assets, NativeTracker, prefix, response)
            safe = lane.verified_world(world)
            if response.kind == "geometry":
                safe = safe and world.frame - start >= lane.DECISION_FRAMES
        steps = world.frame
        signature = evidence(
            world.trace[: steps + 1],
            world.commands[:steps],
            world.present[: steps + 1],
            prefix=student,
            start=start,
        )
    record = {"steps": int(steps), "safe": bool(safe), "signature": signature}
    if decisions is not None:
        record["decisions_sha256"] = digest(encode(decisions).encode())
    return record


def replay_base(row, item, assets, factory, policy, student):
    """按供材交还的 Base 时钟重放一次，核对归档状态、在场掩码和控制。"""
    from ads.common import handback_lqr
    from ads.common.randomness import PolicyRandomContext

    domain = row["domain"]
    context = PolicyRandomContext(row["planner"], MASTER_SEED, "development", row["instance_id"])
    if domain == "highD":
        from ads.comparison.highD.handback import Experiment

        experiment = Experiment(item, factory, policy.model)
        context = experiment.context
        data = experiment.base.trace
        states, commands = data["trace"], data["commands"]
        visible = np.broadcast_to(item.event.valid, states.shape[:2])
    else:
        if domain == "exiD":
            from ads.carl.exiD.handback import Experiment

            world = Experiment(item, assets, policy).base
        else:
            experiment = handback_lqr.Experiment(item, assets, policy)
            world, context = experiment.base, experiment.context
        states = world.trace[: world.frame + 1]
        commands = world.commands[: world.frame]
        visible = world.present[: world.frame + 1]
    require(
        context.identity == row["policy_stream"] and len(commands) == row["ads_steps"],
        "Base 随机流或失效时刻不符",
    )
    signature = evidence(states, commands, visible, prefix=student, start=len(commands))
    return {"steps": len(commands), "safe": False, "signature": signature}


@contextmanager
def executor(policy):
    import torch
    from threadpoolctl import threadpool_limits

    from ads.common.counterfactual_world import integrated_world
    from ads.comparison import closed_loop_supply as supply
    from ads.comparison.highD.discovery import StraightMeter
    from ads.comparison.physical_budget import Meter
    from ads.comparison.prior_controls import decode

    require(torch.cuda.is_available(), "run-policy 需要空闲 GPU")
    evaluator, assets = supply.initialize(GROUPS[policy])
    domain = evaluator.domain
    with (
        threadpool_limits(limits=1, user_api="blas"),
        supply.typed_inputs(),
        integrated_world(domain) as factory,
    ):

        def prepare(row):
            require(row["weight"] == evaluator.weight and row["domain"] == domain, "冻结策略不符")
            trace = archive(row)
            item = decode(domain, trace["entry"], evaluator.obs)
            student = trace["student"]
            require(encode(expanded(domain, item)) == row["additions"], "增配库改变")

            def run(action):
                if domain == "highD":
                    meter = StraightMeter(HORIZON)
                    meter.stage = "ads" if action is None else "witness"
                    monitor = meter.track()
                else:
                    meter = Meter(HORIZON)
                    cls = supply.ring.World if domain == "rounD" else supply.lane.CurvedWorld
                    monitor = meter.monitor(cls)
                with monitor:
                    if action is None:
                        result = replay_base(row, item, assets, factory, evaluator.policy, student)
                    else:
                        result = execute_action(domain, item, assets, factory, student, action)
                require(sum(meter.paid.values()) == result["steps"], "HighwayEnv 计量不符")
                return result

            return run

        yield prepare


def schedule(row):
    actions = json.loads(row["additions"])
    require(
        len(actions) == NEW_COUNT
        and len(set(map(encode, actions))) == NEW_COUNT
        and bool(row["original"]) == row["Q"],
        "动作名单不符",
    )
    if row["Q"]:
        actions.insert(0, json.loads(row["original"]))
    return [None, *(action for action in actions for _ in range(2))]


def check_state(row, state, key, *, complete=False):
    runs = state["runs"]
    expected = len(schedule(row))
    require(
        state["roster_sha256"] == key
        and state["policy"] == row["policy"]
        and state["instance_id"] == row["instance_id"]
        and state["archive"] == row["archive"]
        and type(state["pending"]) is bool
        and type(state["interrupted"]) is int
        and state["interrupted"] >= 0
        and len(runs) + state["pending"] <= expected,
        "分片与冻结名单不符",
    )
    if complete:
        require(len(runs) == expected and not state["pending"], f"复验未完成 {row['instance_id']}")
    for r in runs:
        require(
            type(r["steps"]) is int
            and 0 < r["steps"] <= HORIZON
            and type(r["safe"]) is bool
            and len(r["signature"]) == 64,
            "无效复验记录",
        )
    if runs:
        require(runs[0]["steps"] == row["ads_steps"] and not runs[0]["safe"], "Base 记录不符")
    paid = sum(r["steps"] for r in runs)
    require(paid <= CASE_CAP + ORIGINAL_CAP * row["Q"], "逐例超支")
    return paid + (state["interrupted"] + state["pending"]) * HORIZON


def checkpoint(folder, row, key):
    path = folder / f"{row['instance_id']}.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        state = {
            "policy": row["policy"],
            "instance_id": row["instance_id"],
            "archive": row["archive"],
            "roster_sha256": key,
            "pending": False,
            "interrupted": 0,
            "runs": [],
        }
    return path, state


def run_policy(roster, policy, out_dir):
    data, key = load_roster(roster)
    rows = data[data.policy == policy].to_dict("records")
    folder = out_dir / policy
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(folder / "roster.sha256", key.encode())
        jobs = [(r, *checkpoint(folder, r, key)) for r in rows]
        paid = sum(check_state(r, state, key) for r, _, state in jobs)
        require(paid <= CAPS[policy], "断点已超预算")
        todo = [(r, path, s) for r, path, s in jobs if len(s["runs"]) < len(schedule(r))]
        if todo:
            with executor(policy) as prepare:
                for row, path, state in todo:
                    run = prepare(row)
                    # 异常退出时未提交的单次执行按满窗扣费，不退还已消耗的物理步。
                    if state["pending"]:
                        state["interrupted"] += 1
                    for action in schedule(row)[len(state["runs"]) :]:
                        require(paid + HORIZON <= CAPS[policy], "策略预算不足以启动下一次复验")
                        state["pending"] = True
                        atomic(path, encode(state).encode())
                        result = run(action)
                        state["runs"].append(result)
                        state["pending"] = False
                        check_state(row, state, key)
                        paid += result["steps"]
                        atomic(path, encode(state).encode())
                    print(policy, row["instance_id"], paid, flush=True)
        print(policy, "physical_steps", paid, "cap", CAPS[policy])


def cp_upper(events, n):
    require(0 <= events <= n and n > 0, "二项计数异常")
    return 1.0 if events == n else float(beta.ppf(0.95, events + 1, n - events))


def outcome(row, state, key):
    paid = check_state(row, state, key, complete=True)
    runs = state["runs"]
    pairs = list(zip(runs[1::2], runs[2::2], strict=True))
    same = [first == second for first, second in pairs]
    passed = [equal and first["safe"] for equal, (first, _) in zip(same, pairs, strict=True)]
    q = row["Q"]
    original_ok = bool(q and passed[0])
    new_ok = any(passed[int(q) :])
    return {
        "policy": row["policy"],
        "instance_id": row["instance_id"],
        "Q": q,
        "root_id": row["root_id"],
        "original_pass": original_ok,
        "archived_match": bool(
            q and original_ok and runs[1]["signature"] == row["original_signature"]
        ),
        "added_pass": new_ok,
        "rescued": not q and new_ok,
        "classification_agreement": (original_ok or new_ok) == q,
        "identical_pairs": sum(same),
        "action_pairs": len(pairs),
        "interrupted": state["interrupted"],
        "physical_steps": paid,
    }


def statistics(rows):
    q = rows[rows.Q]
    exhausted = rows[~rows.Q]
    passed = int(q.original_pass.sum())
    rescued = int(exhausted.rescued.sum())
    identical = int(rows.identical_pairs.sum())
    pairs = int(rows.action_pairs.sum())
    agree = int(rows.classification_agreement.sum())
    return {
        "Q": len(q),
        "exhausted": len(exhausted),
        "original_pass": passed,
        "original_pass_rate": passed / len(q),
        "archived_match": int(q.archived_match.sum()),
        "archived_match_rate": float(q.archived_match.mean()),
        "added_pass_Q": int(q.added_pass.sum()),
        "added_pass_rate_Q": float(q.added_pass.mean()),
        "failure_upper95": cp_upper(len(q) - passed, len(q)),
        "rescued": rescued,
        "rescue_rate": rescued / len(exhausted),
        "rescue_upper95": cp_upper(rescued, len(exhausted)),
        "class_agree": agree,
        "classification_agreement_rate": agree / len(rows),
        "disagreement_upper95": cp_upper(len(rows) - agree, len(rows)),
        "identical_pairs": identical,
        "action_pairs": pairs,
        "replay_agreement_rate": identical / pairs,
        "interrupted": int(rows.interrupted.sum()),
        "physical_steps": int(rows.physical_steps.sum()),
    }


def summarize(roster, out_dir):
    data, key = load_roster(roster)
    summaries, cases = [], []
    for policy, cap in CAPS.items():
        folder = out_dir / policy
        require((folder / "roster.sha256").read_text() == key, f"{policy} 名单不符")
        records = [
            outcome(r, checkpoint(folder, r, key)[1], key)
            for r in data[data.policy == policy].to_dict("records")
        ]
        stats = statistics(pd.DataFrame(records))
        require(stats["physical_steps"] <= cap, f"{policy} 超出预算")
        summaries.append(dict(policy=policy, **stats, cap=cap))
        cases.extend(records)
    total = sum(s["physical_steps"] for s in summaries)
    require(total <= TOTAL_CAP, "总步数超出预算")
    summary = pd.DataFrame(summaries)
    report = {
        "roster_sha256": key,
        "policy_instances": len(cases),
        "unique_scenes": data.instance_id.nunique(),
        "policies": summaries,
        "physical_steps": total,
        "total_cap": TOTAL_CAP,
        "notes": NOTES,
        "rates": "原动作通过要求双次安全且执行一致。分类一致比较原标签与原动作重验或新增动作通过的并集。双次一致按动作对计，包含失败对。",
    }
    atomic(
        out_dir / "audit_cases.csv.gz",
        gzip.compress(pd.DataFrame(cases).to_csv(index=False).encode(), mtime=0),
    )
    atomic(out_dir / "audit_summary.csv", summary.to_csv(index=False).encode())
    atomic(out_dir / "audit_summary.json", (encode(report) + "\n").encode())
    print(summary.to_string(index=False), *NOTES, sep="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build-roster", "run-policy", "summarize"):
        command = sub.add_parser(name)
        command.add_argument("--out-dir", required=True, type=Path)
        if name != "build-roster":
            command.add_argument("--roster", required=True, type=Path)
        if name == "run-policy":
            command.add_argument("--policy", required=True, choices=GROUPS)
    args = parser.parse_args(argv)
    if args.command == "build-roster":
        build_roster(args.out_dir)
    elif args.command == "run-policy":
        run_policy(args.roster, args.policy, args.out_dir)
    else:
        summarize(args.roster, args.out_dir)


if __name__ == "__main__":
    main()
