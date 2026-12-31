"""P1-1 仅在 highD CaRL 观测支持内重选交还示范，沿用原末次更新配方。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from ads.comparison import closed_loop_supply as supply
from ads.comparison import natural_repair_selection as selection
from ads.comparison import natural_repair_training as training
from ads.comparison import quota_scale, submission_audit
from ads.comparison.highD import handback_training as high
from ads.comparison.protocol import SEED, TABLES, freeze, sha256

MASTER_SEED = 20260926
STUDY = "highD_support306"
ROOT = TABLES / "closed_loop/matched_scale_repair_verification"
RECIPE = dict(
    master=MASTER_SEED,
    updates=250,
    correction_batch=8,
    keep_batch=16,
    selected=306,
    checkpoint="last",
    shield=False,
    candidate="support306",
)
BOUNDARY = (
    "容量、归集顺序与平均重复暴露同时改变，只检验支持内重选与重训配方的整体稳健性，"
    "不能单独归因于移除超支持样本。"
)


def check_output(path, study):
    dest = path.resolve()
    if "acceptance" in dest.parts or (
        dest.is_relative_to(Path("results").resolve())
        and not dest.is_relative_to(ROOT.resolve() / study)
    ):
        raise ValueError(f"拒绝写入封存或其他研究目录 {dest}")


def select_support306():
    root = supply.folder("carl")
    original = selection.selection_dir("carl")
    seal = json.loads((original / "protocol.json").read_text())
    if (
        sha256(root / "protocol.json") != seal["supply_protocol_sha256"]
        or sha256(root / "choices.csv.gz") != seal["choices_sha256"]
    ):
        raise ValueError("供材或交还结果与原归集协议不符")
    with supply.typed_inputs():
        pool, mode = selection._load_sealed_pool("carl")
        choices = supply.read_csv(root / "choices.csv.gz")
    old = selection.load_roster("carl", selection.MAIN_CANDIDATE)
    limits = quota_scale.scales("highD")["evt"]
    submission_audit._check_bands(pool, limits)
    eligible = choices.loc[choices.arm.eq("minimal") & choices.found, "instance_id"]
    supported = pool[pool.risk.le(limits[2]) & pool.instance_id.isin(eligible)]
    roster, capacity = selection._select_one(
        "carl", supported, choices, RECIPE["candidate"], "minimal"
    )
    prior = pool.set_index("instance_id", verify_integrity=True).loc[old.instance_id]
    outside = prior.risk.gt(limits[2])
    kept = prior.index[~outside]
    moved = int((kept != roster.instance_id.to_numpy()).sum()) if len(kept) == len(roster) else None
    counts = (
        len(old),
        len(supported),
        len(roster),
        int(outside.sum()),
        int(prior.risk.ge(limits[3]).sum()),
        moved,
    )
    if (
        SEED != MASTER_SEED
        or mode != "witnessed_Q"
        or counts != (348, 933, 306, 42, 36, 211)
        or set(kept) != set(roster.instance_id)
        or not roster.marginal_gain.gt(0).all()
        or old.selection_rank.tolist() != list(range(348))
    ):
        raise ValueError(f"支持内重饱和与预登记集合或顺序不符 {counts}")
    return roster, dict(
        **capacity,
        original_selected=len(old),
        removed_above_m_obs=counts[3],
        removed_oos=counts[4],
        positions_changed=moved,
        m_obs=limits[2],
        fitted_endpoint=limits[3],
        original_mean_exposure=2000 / len(old),
        original_roster_sha256=sha256(original / "roster.csv"),
        supply_protocol_sha256=seal["supply_protocol_sha256"],
        master=MASTER_SEED,
        attribution=BOUNDARY,
    )


def write_selection(out_dir):
    check_output(out_dir, STUDY)
    roster, info = select_support306()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "roster.csv"
    data = roster.to_csv(index=False).encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"拒绝覆盖已有名单 {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    info["roster_sha256"] = sha256(path)
    freeze(out_dir / "selection.json", info)
    return info


def draw_statistics(dest, pool):
    draws = pd.read_csv(dest / "draws.csv")
    expected = list(training.fit.draws(pool, 8, 250))
    if list(draws.itertuples(index=False, name=None)) != expected:
        raise ValueError("纠正抽取序列与冻结配方不符")
    counts = np.bincount(draws.case, minlength=len(pool))
    return dict(
        correction_draws=len(draws),
        keep_draws=250 * 16,
        post_draws=int(draws.post.ge(0).sum()),
        mean_exposure=float(counts.mean()),
        min_exposure=int(counts.min()),
        max_exposure=int(counts.max()),
        draws_sha256=sha256(dest / "draws.csv"),
    )


def train(roster_path, out_dir):
    check_output(out_dir, STUDY)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"训练输出目录须为空 {out_dir}")
    if (SEED, high.keep.STEPS, high.BATCH, high.keep.BATCH) != (MASTER_SEED, 250, 8, 16):
        raise ValueError("原训练配方已改变")
    table, info = select_support306()
    if roster_path.read_bytes() != table.to_csv(index=False).encode():
        raise ValueError("必须使用支持内重饱和的完整有序名单")
    base = sha256(high.keep.joint.high.paths("carl")["official"])
    if base != json.loads((supply.folder("carl") / "protocol.json").read_text())["weight"]:
        raise ValueError("CaRL Base 摘要不符")
    spec = dict(
        **RECIPE,
        keep_protocol_sha256=sha256(high.keep.ROOT / "carl/training.json"),
        gpu_family=torch.cuda.get_device_name(),
        base_sha256=base,
        roster_sha256=sha256(roster_path),
        selection=info,
        source={
            Path(p).name: sha256(Path(p))
            for p in (
                __file__,
                selection.__file__,
                training.__file__,
                high.__file__,
                high.keep.__file__,
                training.fit.__file__,
            )
        },
    )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # 原训练器要求协议位于候选目录的上一级。隔离暂存，验收后整体发布。
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        dest = Path(tmp) / "support306"
        freeze(dest.parent / "protocol.json", spec)
        with supply.typed_inputs(), training.counterfactual_world.integrated_world("highD"):
            pool = training.load_multistep_pool(
                "carl", table, *training.legacy_training.runtime("carl")
            )
            high.train("carl", dest, pool)
        if (
            len(pool) != RECIPE["selected"]
            or not training.fit.complete(dest)
            or pd.read_csv(dest / "updates.csv")["update"].tolist() != list(range(1, 251))
        ):
            raise ValueError("训练未完成")
        training._seal_result("carl", "support306", table, dest)
        supply._extend_protocol(
            dest / "receipt.json",
            {
                **RECIPE,
                **draw_statistics(dest, pool),
                "roster_sha256": spec["roster_sha256"],
                "gpu_family": spec["gpu_family"],
                "original_mean_exposure": info["original_mean_exposure"],
                "attribution": BOUNDARY,
            },
        )
        (dest.parent / "protocol.json").rename(dest / "protocol.json")
        dest.rename(out_dir)
    return json.loads((out_dir / "receipt.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("select-support306", "train"):
        sub = commands.add_parser(name)
        sub.add_argument("--out-dir", type=Path, required=True)
        if name == "train":
            sub.add_argument("--roster", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = (
        write_selection(args.out_dir)
        if args.command == "select-support306"
        else train(args.roster, args.out_dir)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
