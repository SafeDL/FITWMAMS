"""在逐步耦合反事实移交供材上，用冻结的保持流和各策略原生训练器等步微调。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback_training as exid
from ads.carl.exiD.highway_base import read
from ads.carl.repair_protocol import native_manifest
from ads.common import counterfactual_world
from ads.common import handback_fit as fit
from ads.common import handback_plan as plan
from ads.comparison import closed_loop_supply as supply
from ads.comparison.highD import handback_training as high
from ads.comparison.protocol import ADS, SEED, freeze, sha256
from ads.flow_planner.rounD import handback_training as ring
from ads.vector_planner.inD import handback_training as urban

GROUPS = supply.GROUPS
CANDIDATES = supply.CANDIDATES
MATCHED = "matched_keep"
MATCHED_GROUPS = ("rounD", "inD")
TRAINERS = {"highD": high, "exiD": exid, "rounD": ring, "inD": urban}
UPDATES = {
    "highD": high.keep.STEPS,
    "exiD": exid.UPDATES,
    "rounD": ring.UPDATES,
    "inD": urban.UPDATES,
}


def training(group, out_root=ADS):
    return supply.folder(group, out_root).parent / "training"


def _high_retention(planner):
    base = high.keep.ROOT
    config = base / planner / "training.json"
    index = base / planner / "qualification.csv"
    roots = supply.read_csv(base / "roots.csv")
    selected = supply.read_csv(index)
    data = roots.merge(selected, on=["root", "instance", "batch"], validate="1:1")
    record = json.loads(config.read_text())
    assert len(data) == len(roots) == len(selected) == high.keep.COUNT
    assert sha256(index) == record["qualification"]
    assert record["master"] == SEED and not record["shield"]
    assert data.keep.sum() == record["eligible_roots"]
    return (
        "冻结自然先验安全轨迹与原生保持抽样序列",
        supply.identities(data[data.keep]),
        [config, index, base / "roots.csv"],
    )


def _exid_retention():
    base = exid.REPAIR
    stream = base / "keep_stream.json"
    roster = base / "recorded_keep/roster.json"
    manifest = native_manifest()
    schedule = read(stream)
    draws = schedule["draws"]
    assert schedule["seed"] == SEED and len(draws) == exid.UPDATES
    generated = {Path(f).parent.name for d in draws for f in d["generated"]}
    recorded = {f for d in draws for f in d["recorded"]}
    native = {i for d in draws for i in d["native"]}
    replay = read(manifest)["scenes"]["replay"]
    selected = {r["file"]: r["instance_id"] for r in read(roster)["selected"]}
    identities = {selected[f] for f in recorded}
    identities.update(Path(replay[i]["path"]).stem for i in native)
    used = []
    for path in (base / "keep").glob("topology_*/draw_*.json"):
        row = json.loads(path.read_text())
        if row.get("instance_id") in generated:
            assert row["verified"] and not row["collision"] and not row["offroad"]
            used.append(row)
    assert generated and {r["instance_id"] for r in used} == generated
    identities.update(supply.identities(pd.DataFrame(used)))
    return (
        "原生回放、实录保持与安全自然生成保持流，仅取冻结抽样表中的样本",
        identities,
        [base / "paired_training.json", stream, roster, manifest],
    )


def _ring_retention():
    schedule = ring.native.schedule()
    updates = schedule["updates"]
    ids = {
        schedule["rows"][i]["instance_id"]
        for step in updates
        for i in step["free_flow"] + step["critical"]
    }
    manifest = ring.joint.TRAINING / "materials.json"
    rows = [
        r for r in json.loads(manifest.read_text())["cases"] if r["instance_id"] in ids
    ]
    assert ids and ids == {r["instance_id"] for r in rows}
    assert all(r["family"] == "keep" and r["source"] == "natural" for r in rows)
    identities = supply.identities(
        pd.DataFrame(rows).rename(columns={"physics": "physical_key"})
    )
    replay = ring.native.CACHE / "inputs.csv"
    inputs = supply.read_csv(replay, usecols=["instance_id", "purpose"])
    assert set(inputs.instance_id) == {k for step in updates for k in step["native"]}
    assert inputs.purpose.eq("replay").all()
    identities.update(inputs.instance_id)
    return (
        "冻结的自然驾驶自由流和临界样本与 nuPlan 训练回放，原生 200 批循环五次",
        identities,
        [
            manifest,
            ring.joint.PROTOCOL,
            ring.joint.BATCHES,
            ring.joint.KEEP_RECEIPT,
            ring.joint.KEEP_RECEIPT.parent / "training_protocol.json",
            ring.native.CACHE / "protocol.json",
            replay,
        ],
    )


def _urban_retention():
    base = urban.train.train.OUT
    files = [
        urban.PROTOCOL,
        base / "input_receipt.json",
        base / "training_examples.csv",
    ]
    identities = supply.identities(supply.read_csv(files[-1]))
    for folder, name, prior in (
        (urban.train.materials.KEEP, "natural", "natural"),
        (urban.train.materials.TAIL_KEEP, "tail_safe", "tail"),
    ):
        files.extend(
            [
                folder / "materials.json",
                folder / "panel.json",
                folder / f"{name}_anchors.csv",
            ]
        )
        anchors = supply.read_csv(files[-1])
        panel = pd.DataFrame(urban.train.data.read(files[-2])["panels"][prior])
        selected = panel[panel.instance_id.isin(anchors.instance_id)]
        assert len(selected) == anchors.instance_id.nunique() > 0
        identities.update(supply.identities(selected))
    return "实录训练、自然先验与安全长尾三路冻结保持库", identities, files


def retention_source(group, out_root=ADS):
    """核验保持库身份，包括未入选的已准入供材及同域其他策略的供材。"""
    domain, planner = GROUPS[group]
    if domain == "highD":
        description, ids, files = _high_retention(planner)
    elif domain == "exiD":
        description, ids, files = _exid_retention()
    elif domain == "rounD":
        description, ids, files = _ring_retention()
    else:
        description, ids, files = _urban_retention()
    assert ids
    # 历史总库本身含保持库，逐项审计冻结测试、开发和供材身份。
    sources = {k: v for k, v in supply.reservations(domain).items() if k != "history"}
    admitted = set()
    for path in (Path(out_root) / domain).glob(
        "*/closed_loop/supply/discovery/*/attempts.csv.gz"
    ):
        rows = supply.read_csv(
            path, usecols=lambda k: k in (*supply.IDENTITIES, "admitted")
        )
        admitted.update(supply.identities(rows[rows.admitted]))
    if not admitted:
        raise ValueError(f"{domain} 无可核对的供材准入记录")
    sources["supply"] = admitted
    overlap = {k: len(ids & values) for k, values in sources.items()}
    if any(overlap.values()):
        raise ValueError(f"{group} 保持库与隔离身份重叠 {overlap}")
    return {
        "source": description,
        "files": {str(f): sha256(f) for f in files},
        "identities": len(ids),
        "identity_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "overlap": overlap,
    }


def roster(group, out_root=ADS):
    root = supply.folder(group, out_root)
    spec = json.loads((root / "protocol.json").read_text())
    population, mode = supply.population(group, out_root)
    assert spec["world"] == "M2-Final" and spec["group"] == group and not spec["shield"]
    assert spec["pool_mode"] == mode
    for name in ("choices.csv.gz", "roster.csv", "capacity.csv"):
        assert spec[name.split(".")[0] + "_sha256"] == sha256(root / name)
    table = supply.read_csv(root / "roster.csv")
    capacity = supply.read_csv(root / "capacity.csv").set_index(
        "candidate", verify_integrity=True
    )
    assert set(capacity.index) == set(CANDIDATES)
    assert (
        table.found.eq(True).all()
        and table.candidate.map(CANDIDATES).eq(table.arm).all()
    )
    assert not table.duplicated(["candidate", "instance_id"]).any()
    keys = [
        "instance_id",
        "root_id",
        "root_sha256",
        "exogenous_sha256",
        "outcome_sha256",
        "path",
        "archive",
        "policy_stream",
    ]
    assert len(table.merge(population[keys], on=keys, validate="m:1")) == len(table)
    for candidate in CANDIDATES:
        part = table[table.candidate.eq(candidate)]
        assert len(part) == capacity.loc[candidate, "selected"]
        assert part.root_id.nunique() == capacity.loc[candidate, "unique_roots"]
    return table


def runtime(group):
    domain, _ = GROUPS[group]
    if domain == "highD":
        return None, None, None
    if domain == "rounD":
        return None, ring.joint.world_setup()[0], None
    if domain == "exiD":
        obs = exid.search.Observations(domain, exid.search.WORLD)
        adapter = exid.search.CaRLLanelet(
            "cpu", checkpoint=exid.search.frozen_weights()
        )
        return obs, exid.search.world_assets(obs), adapter
    obs = urban.train.data.Observations(domain, urban.train.data.WORLD)
    return obs, urban.train.world_assets(obs), None


def pool(group, table, obs, assets, adapter, out_root=ADS):
    domain, planner = GROUPS[group]
    root = supply.folder(group, out_root)
    examples = []
    for row in table.assign(group=group).to_dict("records"):
        assert (
            Path(row["path"]).resolve().is_relative_to((root / "discovery").resolve())
        )
        item, _ = supply.load_item(row, obs)
        path = root / "cases" / row["instance_id"] / (row["arm"] + ".npz")
        assert row["found"] and row["trace_sha256"] == sha256(path)
        if domain == "exiD":
            sample = exid.material(item, path, row, adapter, assets)
        else:
            with np.load(path, allow_pickle=False) as trace:
                data = dict(trace)
            sample = (
                high.material(item, planner, row, data)
                if domain == "highD"
                else plan.material(item, row, data, assets)
            )
        examples.append(sample)
    return examples


def _check_draws(domain, samples):
    batch = TRAINERS[domain].BATCH
    count = UPDATES[domain] * batch
    draws = (
        exid.draws(samples)
        if domain == "exiD"
        else fit.draws(samples, batch, UPDATES[domain])
    )
    assert sum(1 for _ in draws) == count
    return count


def dry_case(group, row, out_root):
    """单例冒烟只检验特征、原生抽样与隔离，不写正式协议和权重。"""
    domain, _ = GROUPS[group]
    torch.set_num_threads(1)
    source = retention_source(group, out_root)
    with supply.typed_inputs(), counterfactual_world.integrated_world(domain):
        samples = pool(group, pd.DataFrame([row]), *runtime(group), out_root)
    data, count = samples[0]
    return {
        "group": group,
        "arm": row["arm"],
        "frames": len(data["actor"] if domain == "exiD" else data),
        "corrections": count,
        "draws": _check_draws(domain, samples),
        "overlap": source["overlap"],
    }


def _protocol(group, out_root):
    domain, planner = GROUPS[group]
    root = supply.folder(group, out_root)
    if domain == "highD":
        base = high.keep.joint.high.paths(planner)["official"]
    elif domain == "exiD":
        base = exid.search.frozen_weights()
    elif domain == "inD":
        base = urban.train.search.frozen_base()
    else:
        base = ring.released.MODEL
    weight = sha256(base)
    if weight != json.loads((root / "protocol.json").read_text())["weight"]:
        raise ValueError(f"{group} 训练初始权重和供材学生权重不一致")
    modules = (
        fit,
        plan,
        TRAINERS[domain],
        {
            "highD": high.keep,
            "exiD": exid.train,
            "rounD": ring.joint,
            "inD": urban.train,
        }[domain],
    )
    files = [
        Path(__file__),
        Path(supply.__file__),
        root / "protocol.json",
        root / "roster.csv",
    ]
    files.extend(Path(m.__file__) for m in modules)
    return {
        "master": SEED,
        "group": group,
        "domain": domain,
        "planner": planner,
        "world": "M2-Final",
        "shield": False,
        "base_sha256": weight,
        "updates": UPDATES[domain],
        "batch": TRAINERS[domain].BATCH,
        "candidates": CANDIDATES,
        "files": {str(f): sha256(f) for f in files},
        "retention_source": retention_source(group, out_root),
        "loss": "每个原生决策首次执行限幅指令，交还后安全段权重 0.25",
        "final_loss": "tail_loss" if domain == "inD" else "correction",
    }


def _retention(domain, planner, dry_run):
    if domain == "exiD":
        return exid.inputs()
    if domain == "inD":
        return urban.retention()
    # 两个原生训练器自行创建流。干燥核验单独加载一次以检查冻结库及其摘要。
    if dry_run:
        stream = high.retention(planner) if domain == "highD" else ring.retention()
        if sum(1 for _ in stream) != UPDATES[domain]:
            raise ValueError(f"{domain} 保持流更新步数不一致")
    return None


def _result(group, name, table, out_root, *, seal=False):
    domain, planner = GROUPS[group]
    dest = training(group, out_root) / name
    if not fit.complete(dest):
        raise ValueError(f"缺少完整权重回执 {dest}")
    receipt = json.loads((dest / "receipt.json").read_text())
    assert receipt["updates"] == UPDATES[domain]
    curve = dest / "curve.csv"
    # 原生训练器先写 updates.csv 再签发回执，允许在此间断点恢复。
    if seal and not curve.exists():
        (dest / "updates.csv").replace(curve)
    log = supply.read_csv(curve)
    assert log["update"].tolist() == list(range(1, UPDATES[domain] + 1))
    assert log.seconds.is_monotonic_increasing
    state = torch.load(dest / "weights.pth", map_location="cpu", weights_only=True)
    finite = np.isfinite(log.to_numpy(dtype=float)).all() and all(
        torch.isfinite(x).all().item() for x in state.values()
    )
    if not finite:
        raise FloatingPointError(f"{dest} 训练曲线或权重含非有限值")
    result = {
        "group": group,
        "domain": domain,
        "planner": planner,
        "candidate": name,
        "weight_sha256": receipt["weight"],
        "updates": receipt["updates"],
        "selected": len(table),
        "unique_roots": table.root_id.nunique(),
        "train_seconds": float(log.seconds.iloc[-1]),
        "final_loss": float(
            log["tail_loss" if domain == "inD" else "correction"].iloc[-1]
        ),
        "all_finite": True,
    }
    fields = {
        **result,
        "curve_sha256": sha256(curve),
    }
    if name == MATCHED:
        assert log["tail_loss" if domain == "inD" else "correction"].eq(0).all()
        draws = dest / "draws.csv"
        if seal and draws.exists():
            assert supply.read_csv(draws).empty
            draws.unlink()
        fields.update(
            master=SEED, correction_samples=0, trainer_sha256=sha256(Path(__file__))
        )
    else:
        fields["draws_sha256"] = sha256(dest / "draws.csv")
    if seal:
        supply._extend_protocol(dest / "receipt.json", fields)
    elif any(receipt[k] != value for k, value in fields.items()):
        raise ValueError(f"{dest} 训练统计或摘要与回执不符")
    return result


def matched_keep(group, out_root=ADS):
    """复用已封存的保持日程，单独签发无失效纠正对照回执。"""
    if group not in MATCHED_GROUPS:
        raise ValueError(group)
    torch.set_num_threads(1)
    root = training(group, out_root)
    dest = root / MATCHED
    sealed = json.loads((root / "protocol.json").read_text())
    current = _protocol(group, out_root)
    # 训练入口已增加独立子命令。原生训练器、保持流与所有其他冻结字段仍逐项比对。
    for spec in (sealed, current):
        del spec["files"][str(Path(__file__))]
    assert current == sealed
    summary = supply.read_csv(
        Path(out_root) / "dataset_comparison/closed_loop/training_summary.csv"
    )
    assert len(summary) == len(GROUPS) * len(CANDIDATES)
    if not fit.complete(dest):
        with supply.typed_inputs(), counterfactual_world.integrated_world(group):
            assets = runtime(group)[1]
            if group == "rounD":
                ring.train(dest, None, assets)
            else:
                urban.train_arm(dest, None, assets, urban.retention())
    result = _result(
        group, MATCHED, pd.DataFrame(columns=["root_id"]), out_root, seal=True
    )
    assert result["weight_sha256"] not in {
        *summary.weight_sha256,
        sealed["base_sha256"],
    }
    return result


def train(group, candidate=None, dry_run=False, out_root=ADS):
    torch.set_num_threads(1)
    domain, planner = GROUPS[group]
    root = training(group, out_root)
    table = roster(group, out_root)
    if table.empty or (candidate and not table.candidate.eq(candidate).any()):
        raise ValueError(f"{group} 的指定训练范围无合格监督")
    config = _protocol(group, out_root)
    if not dry_run:
        freeze(root / "protocol.json", config)
    results = []
    inputs = None
    for name in [candidate] if candidate else CANDIDATES:
        selected = table[table.candidate.eq(name)]
        if selected.empty:
            print(group, name, "无合格监督，跳过该候选", flush=True)
            continue
        dest = root / name
        if dry_run or not fit.complete(dest):
            with supply.typed_inputs(), counterfactual_world.integrated_world(domain):
                if inputs is None:
                    inputs = runtime(group)
                    keep = _retention(domain, planner, dry_run)
                samples = pool(group, selected, *inputs, out_root)
            if dry_run:
                count = _check_draws(domain, samples)
                print(group, name, "干燥核验通过", len(samples), count, flush=True)
                continue
            assets = inputs[1]
            with supply.typed_inputs():
                if domain == "highD":
                    high.train(planner, dest, samples)
                elif domain == "exiD":
                    exid.fit(root, name, samples, assets, keep)
                elif domain == "rounD":
                    ring.train(dest, samples, assets)
                else:
                    urban.train_arm(dest, samples, assets, keep)
        result = _result(group, name, selected, out_root, seal=True)
        print(result, flush=True)
        results.append(result)
    return results


def summarize(out_root=ADS):
    torch.set_num_threads(1)
    rows = []
    for group in GROUPS:
        table = roster(group, out_root)
        assert json.loads(
            (training(group, out_root) / "protocol.json").read_text()
        ) == _protocol(group, out_root)
        for name in CANDIDATES:
            selected = table[table.candidate.eq(name)]
            assert not selected.empty
            rows.append(_result(group, name, selected, out_root))
    result = pd.DataFrame(rows)
    assert len(result) == len(GROUPS) * len(CANDIDATES)
    assert not result.duplicated(["group", "candidate"]).any()
    dest = Path(out_root) / "dataset_comparison/closed_loop"
    dest.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest / "training_summary.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", default="train", choices=("train", "summarize", MATCHED)
    )
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--candidate", choices=CANDIDATES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out-root", type=Path, default=ADS)
    args = parser.parse_args()
    if args.action == MATCHED:
        if (
            args.candidate
            or args.dry_run
            or (args.group and args.group not in MATCHED_GROUPS)
        ):
            parser.error("保持对照仅适用于 rounD 和 inD")
        for group in [args.group] if args.group else MATCHED_GROUPS:
            print(matched_keep(group, args.out_root), flush=True)
    elif args.action == "summarize":
        if args.group or args.candidate or args.dry_run:
            parser.error("汇总须覆盖全部策略和全部候选")
        print(summarize(args.out_root).to_string(index=False))
    else:
        for group in [args.group] if args.group else GROUPS:
            train(group, args.candidate, args.dry_run, args.out_root)


if __name__ == "__main__":
    main()
