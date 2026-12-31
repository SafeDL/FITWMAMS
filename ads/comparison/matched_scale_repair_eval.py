"""P0-7 / P1-1 补充材料独立验证表。每项研究共用一个 pool-dir 和一个评测目录。"""

import argparse
import json
import math
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.common import counterfactual_world as traffic
from ads.common.randomness import PolicyRandomContext
from ads.comparison import acceptance_intake as intake
from ads.comparison import closed_loop_acceptance as stage
from ads.comparison import frozen_exclusions as exclusions
from ads.comparison import natural_repair_training as training
from ads.comparison import submission_audit as audit
from ads.comparison.highD import support306_retrain as support
from ads.comparison.protocol import SEED, freeze, seed, sha256

MASTER_SEED = 20260926
ROUND = "rounD_keep_verify"
GROUPS = {ROUND: "rounD", support.STUDY: "carl"}
ARMS = {
    ROUND: (*audit.CONTROLS, "keep_verify", "463"),
    support.STUDY: (*audit.CONTROLS, "348", "306"),
}
NOTICE = (
    "补充材料独立验证表。严禁与正文表 VI 跨池混拼、合并分母或择优替换。"
    "不纳入正文 20 项 Holm 检验族。样本规模一致，功效取决于不一致事件数。"
    "未检出显著差异不能推断等效。零重叠仅针对可核验冻结身份集合和本研究两池。"
)
FIELDS = (
    "proposal_index",
    *intake.IDENTITIES,
    "policy_stream",
    "risk",
    "risk_band",
    "risk_band_raw",
)


def domain_of(study):
    return audit.GROUPS[GROUPS[study]][0]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_batch(path, value):
    pending = path.with_suffix(".pending.gz")
    pd.to_pickle(value, pending, compression={"method": "gzip", "compresslevel": 1})
    os.replace(pending, path)


def write_csv(path, rows):
    pending = path.with_suffix(".pending" + path.suffix)
    pd.DataFrame(rows).to_csv(pending, index=False)
    os.replace(pending, path)


def protocol(study, target, width, frozen, gpu_family):
    domain = domain_of(study)
    flow = Path("results/normalizing_flow") / domain
    diffusion = Path("results/diffusion") / domain
    assets = (
        [
            flow / "checkpoints/scenario_flow.pt",
            flow / "natural/checkpoints/scenario_flow.pt",
            diffusion / "checkpoints/best_background_diffusion.pt",
        ]
        if domain == "highD"
        else [flow / f"{p}_staged_flow.pt" for p in audit.PRIORS]
        + [diffusion / "reference_diffusion.pt"]
    )
    world = audit.WORLD / domain / "handover_deepening"
    selection = audit.BENCH / "upgrades/seam_lambda_selection.csv"
    chosen = pd.read_csv(selection)
    (style,) = chosen.loc[chosen.selected, "lambda_seam"].unique()
    assets.extend(
        [
            selection,
            world / f"seam_smooth/style_{style:.2f}.pt",
            world / "dual_scale/predictor.pt",
            world / "dual_scale/calibration.json",
            world / "integrated/calibration_curvature_dual_scale.json",
        ]
    )
    modules = (
        intake,
        intake.controls,
        intake.controls.high,
        intake.controls.curves,
        exclusions,
        stage,
        stage.native,
        traffic,
        traffic.fin,
        traffic.upgrades,
        training,
        training.high,
        training.ring,
        audit,
        support,
    )
    files = [Path(__file__), *(Path(m.__file__) for m in modules), *assets]
    if SEED != MASTER_SEED or stage.native.MODE != "final_test":
        raise ValueError("主种子或部署模式不符")
    return dict(
        study=study,
        domain=domain,
        group=GROUPS[study],
        master=SEED,
        purpose="final_test",
        shield=False,
        world=stage.WORLD,
        hz=25,
        target=target,
        batch_size=width,
        streams={p: seed("matched_scale_repair_pool", study, domain, p) for p in audit.PRIORS},
        gpu_family=gpu_family,
        torch=str(torch.__version__),
        arms=list(ARMS[study]),
        primary=" vs ".join(reversed(ARMS[study][-2:])),
        endpoints=list(audit.ENDPOINTS),
        max_ads_steps=target * 2 * 4 * 149,
        notice=NOTICE,
        exclusions_sha256=frozen.manifest["domains"][domain]["sha256"],
        evt=list(traffic._limits(domain)),
        files={str(p.absolute().relative_to(Path.cwd())): sha256(p) for p in files},
    )


def source_for(domain, prior, stream):
    if domain == "highD":
        return intake.controls.high.source(stream, prior, "final_test")[0]
    return intake.controls.curves.source(domain, prior, stream)


def identities(row):
    return {row[k] for k in (*intake.IDENTITIES, "policy_stream")}


def register(row, domain, frozen, seen):
    ids = identities(row)
    if (
        any(not isinstance(v, str) or not v.strip() for v in ids)
        or not math.isfinite(row["risk"])
        or row["overlap_count"] != 0
        or exclusions.overlaps(row, frozen)
        or ids & seen
    ):
        raise ValueError("准入身份重叠、缺失或风险无效")
    algorithm, key = (
        ("carl", row["instance_id"]) if domain == "highD" else ("diffusion_planner", row["root_id"])
    )
    expected = PolicyRandomContext(algorithm, SEED, "final_test", key).identity
    bands = traffic.classify_risk_band(domain, row["risk"])
    if expected != row["policy_stream"] or any(row[k] != v for k, v in bands.items()):
        raise ValueError("策略随机流或风险档不符")
    seen.update(ids)


def draw_batch(src, domain, count, frozen, seen):
    high = domain == "highD"
    rows, items, steps = [], [], 0
    start = perf_counter()
    while len(items) < count:
        # 沿用原批量生成、准入和计费。仅对身份冲突留下的空位继续顺序抽取。
        with patch.object(intake, "BATCH", count - len(items)):
            proposals, values, state, paid = (intake.straight if high else intake.curved)(src)
        steps += paid
        for row, value in zip((r for r in proposals if r["admitted"]), values, strict=True):
            if high:
                row["policy_stream"] = PolicyRandomContext(
                    "carl", SEED, "final_test", row["instance_id"]
                ).identity
            if exclusions.overlaps(row, frozen) or identities(row) & seen:
                row.update(admitted=False, reason="identity_overlap")
                continue
            row.update(overlap_count=0, **traffic.classify_risk_band(domain, row["risk"]))
            register(row, domain, frozen, seen)
            items.append(value)
        rows.extend(proposals)
    return rows, items, state, steps, perf_counter() - start


def check_items(domain, records, items):
    for row, item in zip(records, items, strict=True):
        if domain == "highD":
            high = intake.controls.high
            actual = (
                item.root_sample_id,
                high.physical(item),
                high.array_hash(item.event.exogenous_state.as_dict(), {}),
                item.instance_hash,
            )
            if item.purpose != "final_test":
                raise ValueError("highD 用途不符")
        else:
            meta = item[0]
            actual = (
                meta["root_id"],
                meta["physical_key"],
                meta["reference_identity"],
                meta["instance_id"],
            )
            if (meta["policy_mode"], meta["policy_seed"], meta["policy_random_id"]) != (
                "final_test",
                SEED,
                row["root_id"],
            ):
                raise ValueError("rounD 策略流配置不符")
        if actual != tuple(row[k] for k in intake.IDENTITIES):
            raise ValueError("输入实例身份与准入清单不符")


def read_pool(root, prior, spec, frozen, seen):
    folder = root / prior
    seal = read(folder / "seal.json")
    if (
        seal["protocol"] != sha256(root / "protocol.json")
        or seal["prior"] != prior
        or seal["admission"] != sha256(folder / "admission.csv.gz")
        or seal["cost"] != sha256(folder / "cost.csv")
    ):
        raise ValueError("准入清单或批次计费摘要不符")
    costs = pd.read_csv(folder / "cost.csv", dtype={"sha256": str})
    check_prefix(folder, math.ceil(spec["target"] / spec["batch_size"]))
    data = pd.read_csv(
        folder / "admission.csv.gz",
        float_precision="round_trip",
        dtype=dict.fromkeys(exclusions.FIELDS, str),
        low_memory=False,
    )
    bank = data[data.admitted]
    width = spec["batch_size"]
    if (
        len(bank) != spec["target"]
        or data.proposal_index.tolist() != list(range(len(data)))
        or costs.batch.tolist() != list(range(math.ceil(spec["target"] / width)))
        or data.groupby("batch").size().tolist() != costs.proposed.tolist()
        or bank.groupby("batch").size().tolist() != costs.admitted.tolist()
        or not costs.gpu_family.fillna("").astype(str).str.strip().ne("").all()
        or not np.isfinite(costs[["wall_s", "background_steps"]]).all().all()
        or costs.wall_s.lt(0).any()
        or costs.background_steps.lt(0).any()
        or costs.overlap_count.any()
        or bank.batch.tolist() != list(np.arange(len(bank)) // width)
    ):
        raise ValueError("准入规模或批次顺序不符")
    for row in bank.to_dict("records"):
        register(row, spec["domain"], frozen, seen)
    return bank, costs


def check_prefix(folder, batches, allow_gaps=False):
    paths = sorted(folder.glob("*.pkl.gz"), key=lambda p: p.name)
    if allow_gaps:
        ids = []
        for path in paths:
            stem = path.name[: -len(".pkl.gz")]
            if not (
                stem.isdigit()
                and len(stem) == 3
                and 0 <= int(stem) < batches
                and path.name == f"{int(stem):03d}.pkl.gz"
            ):
                raise ValueError(f"断点分片命名或编号无效 {path}")
            ids.append(int(stem))
        if len(ids) != len(set(ids)) or (
            (folder / "seal.json").exists() and len(ids) != batches
        ):
            raise ValueError(f"断点分片重复或未满额 {folder}")
        return
    if (
        len(paths) > batches
        or any(path.name != f"{i:03d}.pkl.gz" for i, path in enumerate(paths))
        or ((folder / "seal.json").exists() and len(paths) != batches)
    ):
        raise ValueError(f"断点分片缺批或超出预算 {folder}")


def admit(study, prior, target, batch_size, out_dir):
    support.check_output(out_dir, study)
    if not 0 < target <= intake.CORE or not 0 < batch_size <= 50:
        raise ValueError("准入规模或批宽无效")
    if out_dir.resolve().is_relative_to(support.ROOT.resolve()) and (target, batch_size) != (
        5000,
        50,
    ):
        raise ValueError("正式目录仅允许 5000 例、批宽 50，冒烟请用独立目录")
    domain = domain_of(study)
    with exclusions.use_frozen_exclusions(domain) as frozen:
        spec = protocol(study, target, batch_size, frozen, torch.cuda.get_device_name())
        lock = out_dir / "protocol.json"
        freeze(lock, spec)
        folder = out_dir / prior
        folder.mkdir(parents=True, exist_ok=True)
        check_prefix(folder, math.ceil(target / batch_size))
        seen = set()
        other = next(p for p in audit.PRIORS if p != prior)
        if (out_dir / other / "seal.json").exists():
            read_pool(out_dir, other, spec, frozen, seen)
        elif list((out_dir / other).glob("*.pkl.gz")):
            raise ValueError(f"请先续完 {other} 池")
        src = None
        records, costs = [], []
        for b, offset in enumerate(range(0, target, batch_size)):
            count = min(batch_size, target - offset)
            path = folder / f"{b:03d}.pkl.gz"
            header = dict(protocol=sha256(lock), prior=prior, batch=b)
            cached = path.exists()
            if cached:
                saved, payload = pd.read_pickle(path)
                if saved != header:
                    raise ValueError(f"准入批次协议不符 {path}")
            else:
                if src is None:
                    src = source_for(domain, prior, spec["streams"][prior])
                    if b:
                        if domain == "highD":
                            src.index = state
                        else:
                            src.draws, src.rng.bit_generator.state = state
                payload = draw_batch(src, domain, count, frozen, seen)
            rows, items, state, steps, wall = payload
            admitted = [r for r in rows if r["admitted"]]
            stop = state if domain == "highD" else state[0]
            if (
                len(items) != count
                or steps < 0
                or not math.isfinite(wall)
                or wall < 0
                or [r["proposal_index"] for r in rows] != list(range(len(records), stop))
            ):
                raise ValueError(f"准入批次不完整 {path}")
            check_items(domain, admitted, items)
            if cached:
                for row in admitted:
                    register(row, domain, frozen, seen)
            else:
                write_batch(path, (header, payload))
            records.extend(dict(batch=b, **r) for r in rows)
            costs.append(
                dict(
                    batch=b,
                    proposed=len(rows),
                    admitted=count,
                    background_steps=steps,
                    wall_s=wall,
                    overlap_count=0,
                    gpu_family=spec["gpu_family"],
                    sha256=sha256(path),
                )
            )
            print(study, prior, b, len(records), steps, flush=True)
        if not (folder / "seal.json").exists():
            write_csv(folder / "cost.csv", costs)
            write_csv(folder / "admission.csv.gz", records)
        freeze(
            folder / "seal.json",
            dict(
                protocol=sha256(lock),
                prior=prior,
                cost=sha256(folder / "cost.csv"),
                admission=sha256(folder / "admission.csv.gz"),
            ),
        )
        if pd.read_csv(folder / "cost.csv").sha256.tolist() != [c["sha256"] for c in costs]:
            raise ValueError("已封存输入批次摘要不符")


def weights(study, support306_weights):
    group = GROUPS[study]
    base, keep, _ = audit._model_files(group)
    result = {"Base": sha256(base), audit.KEEP: sha256(keep)}
    if (
        result["Base"] != read(audit.QUOTA / "natural_design.json")["weights"][group]
        or result[audit.KEEP] != stage.NATURAL_SHA256[group]
    ):
        raise ValueError("基线权重与冻结记录不符")
    if (study == support.STUDY) != (support306_weights is not None):
        raise ValueError("仅 highD_support306 必须指定 --support306-weights")
    for arm in ARMS[study][2:]:
        name = training.KEEP_VERIFY if arm == "keep_verify" else audit.MAIN
        if arm == "306":
            path = support306_weights
            receipt = read(path.parent / "receipt.json")
            lock = path.parent / "protocol.json"
            spec = read(lock)
            if not str(receipt.get("gpu_family", "")).strip():
                raise ValueError("306 重训缺少 gpu_family 溯源记录")
            if (
                any(receipt[k] != v or spec[k] != v for k, v in support.RECIPE.items())
                or spec["base_sha256"] != result["Base"]
                or receipt["roster_sha256"] != spec["roster_sha256"]
                or receipt["correction_draws"] != 2000
                or receipt["keep_draws"] != 4000
            ):
                raise ValueError("306 重训协议不符")
        else:
            root = training.train_dir(group)
            path = root / name / "weights.pth"
            receipt = read(path.parent / "receipt.json")
            lock = root / "protocol.json"
            expected = 0 if name == training.KEEP_VERIFY else int(arm)
            if (
                receipt["candidate"] != name
                or receipt["selected"] != expected
                or receipt["updates"] != (400 if study == ROUND else 250)
            ):
                raise ValueError(f"原权重来源不符 {arm}")
        digest = sha256(path)
        if (
            receipt["protocol"] != sha256(lock)
            or receipt["group"] != group
            or receipt["shield"]
            or not receipt["all_finite"]
            or receipt["weight"] != digest
            or receipt["weight_sha256"] != digest
        ):
            raise ValueError(f"权重摘要或回执不符 {arm}")
        result[arm] = digest
    if len(set(result.values())) != 4:
        raise ValueError("四权重重复")
    return result


class PairedExecutor(stage.Executor):
    def __init__(self, domain, factory, agents):
        self.domain, self.factory, self.agents = domain, factory, agents
        self.obs = self.assets = None


@contextmanager
def executor(study, support306_weights):
    domain, group = domain_of(study), GROUPS[study]
    agents = {}
    with stage.supply.typed_inputs(), traffic.integrated_world(
        domain
    ) as factory, ExitStack() as stack:
        for arm in ARMS[study]:
            if arm in audit.CONTROLS:
                agent = stage.models.policy(group, arm)
            elif arm == "306":
                agent = training.high.policy("carl", support306_weights)
            else:
                name = training.KEEP_VERIFY if arm == "keep_verify" else audit.MAIN
                agent = training.load_policy(group, name)
            stack.enter_context(traffic.flow_decoder_graph(domain, agent))
            agents[arm] = agent
        yield PairedExecutor(domain, factory, agents)


def open_pools(study, pool_dir, gpu_family=None):
    spec = read(pool_dir / "protocol.json")
    frozen = exclusions.load_exclusions(domain_of(study))
    expected = protocol(
        study, spec["target"], spec["batch_size"], frozen, spec["gpu_family"]
    )
    # 务实复现：允许跨 GPU 族与不同 CUDA/PyTorch 构建继续或混跑同一冻结池，保留原池协议溯源。
    expected["torch"] = spec["torch"]
    # 调度包装器自身变动（如 --batch-mod / 混卡告警）不作废已冻结池；其余全部仿真/模型/排除集摘要仍严格校验。
    self_key = "ads/comparison/matched_scale_repair_eval.py"
    if self_key in spec.get("files", {}) and self_key in expected.get("files", {}):
        expected["files"][self_key] = spec["files"][self_key]
    if spec != expected:
        raise ValueError("研究、代码、生成权重、冻结排除集或 GPU 族不同")
    seen = set()
    pools = {p: read_pool(pool_dir, p, spec, frozen, seen) for p in audit.PRIORS}
    return spec, pools


def evaluation_spec(pool_dir, spec, digests):
    if set(digests) != set(spec["arms"]) or len(set(digests.values())) != 4:
        raise ValueError("必须完整冻结四权重")
    seals = {p: sha256(pool_dir / p / "seal.json") for p in audit.PRIORS}
    return {**spec, "weights": digests, "pools": seals}


def jobs(spec, prior, pool_dir, out_dir, pool):
    bank, costs = pool
    for cost, (b, part) in zip(costs.itertuples(), bank.groupby("batch"), strict=True):
        src = pool_dir / prior / f"{b:03d}.pkl.gz"
        dest = out_dir / prior / src.name
        if cost.batch != b or sha256(src) != cost.sha256:
            raise ValueError(f"输入分片摘要或批号不符 {src}")
        records = tuple(part[list(FIELDS)].to_dict("records"))
        header = dict(
            protocol=sha256(out_dir / "protocol.json"),
            prior=prior,
            batch=b,
            input_sha256=cost.sha256,
            gpu_family=spec["gpu_family"],
        )
        tasks = [
            stage.Job(spec["group"], arm, spec["weights"][arm], src, cost.sha256, dest, records)
            for arm in spec["arms"]
        ]
        yield header, tasks


def nonfinite_count(row):
    # 无逼近车辆时 min_ttc=+inf 是原生哨兵，沿用投稿统计的有限 TTC 子集。
    return sum(
        not math.isfinite(v)
        for k, v in row.items()
        if isinstance(v, (float, np.floating)) and not (k == "min_ttc" and v == np.inf)
    )


def check_results(header, tasks, results):
    if len(results) != len(tasks):
        raise ValueError("四权重结果不完整")
    for task, rows in zip(tasks, results, strict=True):
        stage._validate(task, rows)
        for row in rows:
            if (
                not str(row.get("gpu_family", "")).strip()
                or row["ads_steps"] != row["steps"]
                or row["nonfinite_count"]
                or nonfinite_count(row)
            ):
                raise ValueError("GPU 族溯源、计费或有限性检查失败")


def read_results(header, tasks):
    saved, results = pd.read_pickle(tasks[0].dest)
    saved_core = {k: v for k, v in saved.items() if k != "gpu_family"}
    header_core = {k: v for k, v in header.items() if k != "gpu_family"}
    if saved_core != header_core:
        raise ValueError(f"评测分片与冻结输入不符 {tasks[0].dest}")
    header["gpu_family"] = saved["gpu_family"]
    check_results(header, tasks, results)
    return results


def evaluate_batch(engine, header, tasks):
    actual_gpu = torch.cuda.get_device_name()
    header["gpu_family"] = actual_gpu
    results = []
    for task in tasks:
        # 四个策略各自从相同字节重新解码，任何可变仿真状态均不跨臂复用。
        _, (_, items, *_) = pd.read_pickle(task.source)
        check_items(engine.domain, task.records, items)
        rows = stage._run(task, engine, items)
        for row in rows:
            row.update(
                ads_steps=row["steps"],
                gpu_family=actual_gpu,
                nonfinite_count=nonfinite_count(row),
            )
        results.append(rows)
    check_results(header, tasks, results)
    write_batch(tasks[0].dest, (dict(header), results))
    return results


def batch_cost(header, tasks, results):
    return dict(
        batch=header["batch"],
        gpu_family=header["gpu_family"],
        input_sha256=header["input_sha256"],
        sha256=sha256(tasks[0].dest),
        ads_steps=sum(int(r["ads_steps"]) for rows in results for r in rows),
        nonfinite_count=sum(r["nonfinite_count"] for rows in results for r in rows),
        wall_s=sum(r["batch_share_s"] for rows in results for r in rows),
    )


def eval_weights(study, prior, pool_dir, out_dir, support306_weights=None, batch_mod="0/1"):
    support.check_output(out_dir, study)
    parts = str(batch_mod).split("/")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"--batch-mod 格式应为 K/M，收到 {batch_mod!r}")
    shard_idx, shard_total = int(parts[0]), int(parts[1])
    if shard_total < 1 or not (0 <= shard_idx < shard_total):
        raise ValueError(f"--batch-mod 范围无效：{batch_mod!r}")
    if pool_dir.resolve() == out_dir.resolve():
        raise ValueError("输入池和评测输出必须分开")
    spec, pools = open_pools(study, pool_dir, torch.cuda.get_device_name())
    if out_dir.resolve().is_relative_to(support.ROOT.resolve()) and (
        spec["target"],
        spec["batch_size"],
    ) != (5000, 50):
        raise ValueError("冒烟结果不得写入正式目录")
    spec = evaluation_spec(pool_dir, spec, weights(study, support306_weights))
    lock = out_dir / "protocol.json"
    freeze(lock, spec)
    folder = out_dir / prior
    folder.mkdir(parents=True, exist_ok=True)
    check_prefix(folder, len(pools[prior][1]), allow_gaps=shard_total > 1)
    costs = []
    with ExitStack() as stack:
        engine = None
        for header, tasks in jobs(spec, prior, pool_dir, out_dir, pools[prior]):
            if shard_total > 1 and header["batch"] % shard_total != shard_idx:
                continue
            if tasks[0].dest.exists():
                results = read_results(header, tasks)
            else:
                if engine is None:
                    engine = stack.enter_context(executor(study, support306_weights))
                results = evaluate_batch(engine, header, tasks)
            cost = batch_cost(header, tasks, results)
            costs.append(cost)
            print(study, prior, cost, flush=True)
    if shard_total > 1:
        return
    ledger = folder / "cost.csv"
    if not (folder / "seal.json").exists():
        write_csv(ledger, costs)
    if pd.read_csv(ledger).sha256.tolist() != [r["sha256"] for r in costs]:
        raise ValueError("已封存评测批次摘要不符")
    freeze(folder / "seal.json", dict(protocol=sha256(lock), prior=prior, cost=sha256(ledger)))


def paired_statistics(study, prior, data):
    arms = ARMS[study]
    by_arm = {
        a: data[data.policy.eq(a)].set_index("instance_id", verify_integrity=True) for a in arms
    }
    right = by_arm[arms[-1]]
    if right.empty or len(data) != 4 * len(right):
        raise ValueError("缺少配对结果")
    for control in reversed(arms[:-1]):
        left = by_arm[control]
        keys = [k for k in FIELDS if k != "instance_id"]
        if not left[keys].equals(right[keys]) or not left.policy_stream.is_unique:
            raise ValueError("场景、顺序或策略随机流不一致")
        valid, invalid, truncated = audit._valid(left, right)
        diagnostics = audit._diagnostics(left, right, valid)
        for endpoint in audit.ENDPOINTS:
            stats = audit._paired(left, right, endpoint, valid)
            yield dict(
                table=NOTICE,
                study=study,
                prior=prior,
                control=control,
                policy=arms[-1],
                primary=control == arms[-2],
                endpoint=endpoint,
                invalid=invalid,
                truncated=truncated,
                **stats,
                **diagnostics,
            )


def summarize(study, pool_dir, out_dir):
    support.check_output(out_dir, study)
    spec, pools = open_pools(study, pool_dir)
    lock = out_dir / "protocol.json"
    saved = read(lock)
    if (
        spec["target"] != intake.CORE
        or spec["batch_size"] != intake.BATCH
        or saved != evaluation_spec(pool_dir, spec, saved["weights"])
    ):
        raise ValueError("禁止缩小规模或跨池汇总")
    stats, totals = [], []
    for prior, pool in pools.items():
        folder = out_dir / prior
        ledger = folder / "cost.csv"
        if read(folder / "seal.json") != dict(
            protocol=sha256(lock), prior=prior, cost=sha256(ledger)
        ):
            raise ValueError("评测清单未封存或已改变")
        check_prefix(folder, len(pool[1]))
        rows, costs = [], []
        for header, tasks in jobs(saved, prior, pool_dir, out_dir, pool):
            results = read_results(header, tasks)
            costs.append(batch_cost(header, tasks, results))
            rows.extend(r for arm in results for r in arm)
        pd.testing.assert_frame_equal(
            pd.read_csv(ledger, float_precision="round_trip"), pd.DataFrame(costs), check_exact=True
        )
        data = pd.DataFrame(rows)
        stats.extend(paired_statistics(study, prior, data))
        intake_cost = pool[1]
        used_gpus = sorted({str(c["gpu_family"]) for c in costs} | set(intake_cost.gpu_family.astype(str)))
        gpu_summary = used_gpus[0] if len(used_gpus) == 1 else "+".join(used_gpus)
        totals.append(
            dict(
                study=study,
                prior=prior,
                gpu_family=gpu_summary,
                proposed=intake_cost.proposed.sum(),
                admitted=len(pool[0]),
                overlap_count=intake_cost.overlap_count.sum(),
                background_steps=intake_cost.background_steps.sum(),
                admission_wall_s=intake_cost.wall_s.sum(),
                ads_steps=data.ads_steps.sum(),
                ads_wall_s=data.batch_share_s.sum(),
                nonfinite_count=data.nonfinite_count.sum(),
            )
        )
    if sum(row["ads_steps"] for row in totals) > spec["max_ads_steps"]:
        raise ValueError("超出预登记执行上限")
    write_csv(out_dir / "supplementary_paired.csv", stats)
    write_csv(out_dir / "cost.csv", totals)
    print(NOTICE, spec["primary"], out_dir, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("admit", "eval-weights", "summarize"):
        sub = commands.add_parser(command)
        sub.add_argument("--study", choices=GROUPS, required=True)
        sub.add_argument("--out-dir", type=Path)
        if command != "summarize":
            sub.add_argument("--prior", choices=audit.PRIORS, required=True)
        if command == "admit":
            sub.add_argument("--target", type=int, default=intake.CORE)
            sub.add_argument("--batch-size", type=int, default=intake.BATCH)
        else:
            sub.add_argument("--pool-dir", type=Path)
        if command == "eval-weights":
            sub.add_argument("--support306-weights", type=Path)
            sub.add_argument("--batch-mod", default="0/1")
    args = vars(parser.parse_args())
    command = args.pop("command")
    root = support.ROOT / args["study"]
    args["out_dir"] = args["out_dir"] or root / ("pool" if command == "admit" else "evaluation")
    if command != "admit":
        args["pool_dir"] = args["pool_dir"] or root / "pool"
    if command != "summarize":
        stage.init_worker()
    {"admit": admit, "eval-weights": eval_weights, "summarize": summarize}[command](**args)


if __name__ == "__main__":
    main()
