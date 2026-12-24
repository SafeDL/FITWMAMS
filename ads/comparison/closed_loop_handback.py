"""在隔离开发流上复验短时纠正，用相同更新预算比较两种训练支撑集。"""

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback as native
from ads.carl.exiD import handback_training as training
from ads.carl.exiD import highway_search as search
from ads.carl.exiD import highway_training as train
from ads.common import anchored_handback as anchored
from ads.common import counterfactual_world as traffic
from ads.common import handback_fit
from ads.common.constraints import constrain_step, flatten_gradients
from ads.common.cross_domain_evaluate import assess_final_world
from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_discovery_report as report
from ads.comparison import prior_controls, route_challenge
from ads.comparison.protocol import ADS, SEED, TABLES, freeze, seed, sha256

DOMAIN = "exiD"
ROOT = ADS / DOMAIN / "carl/closed_loop"
OUT = ROOT / "handback"
REPORT = TABLES / "closed_loop"
ROSTER = ADS / DOMAIN / "challenge/selection.csv"
UPDATES = 250
BATCH = 12
LEARNING_RATE = 1e-5
CORRECTION_WEIGHT = 0.25
SEAM_WEIGHT = 0.25
SEAM = "minimal_k_star_seam"
SUPERVISIONS = anchored.SUPERVISIONS
TRACKS = {"full_coverage": (*SUPERVISIONS, SEAM), "common_support": SUPERVISIONS}
IDENTITIES = {
    "instance_id": str,
    "root_id": str,
    "outcome_sha256": str,
    "root_sha256": str,
    "exogenous_sha256": str,
    "policy_stream": str,
}
MODES = ("anchored", "unanchored")


def development():
    panel = pd.read_csv(ROSTER)
    route_challenge.disjoint(DOMAIN, panel)
    items = list(route_challenge.entries(DOMAIN))
    identities = {
        (meta["instance_id"], meta["root_sha256"], meta["exogenous_sha256"])
        for meta, *_ in items
    }
    assert len(identities) == len(items) == len(panel) == 448
    assert identities == set(zip(panel.instance, panel.root, panel.exogenous))
    return panel, items


def collect_failures(panel):
    tables = []
    receipts = {}
    for run, method in product(range(discovery.ROUNDS), discovery.METHODS):
        folder = discovery.folder(ADS, DOMAIN, "development", run, method)
        file = folder / "receipt.json"
        signed = json.loads(file.read_text())
        receipts[str(file)] = sha256(file)
        protocol, data = report.read(folder)
        assert protocol["weight"] == search.CHECKPOINT
        assert protocol["domain"] == DOMAIN and protocol["run"] == run
        assert protocol["method"] == method and protocol["stage"] == "development"
        cols = [
            *IDENTITIES,
            "ads_steps",
            "collision",
            "offroad",
            "t_breach",
            "attempt",
            "Q_hb",
        ]
        cases = data.loc[data.F & data.new_failure, cols].copy()
        assert cases.outcome_sha256.notna().all() and cases.outcome_sha256.is_unique
        cases["Q_hb"] = cases.Q_hb.eq(True)
        cases["method"] = method
        cases["run"] = run
        traces = [f"traces/{i:06}.pkl.gz" for i in cases.attempt]
        cases["path"] = [str(folder / name) for name in traces]
        cases["archive"] = [signed[name] for name in traces]
        tables.append(cases)
    cases = pd.concat(tables, ignore_index=True)
    for key, reserved in (
        ("instance_id", "instance"),
        ("root_sha256", "root"),
        ("exogenous_sha256", "exogenous"),
    ):
        assert set(cases[key]).isdisjoint(panel[reserved])
    assert (
        cases.groupby("instance_id")[["outcome_sha256", "t_breach", "policy_stream"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    # 同一行为只复验一次，优先保留确实通过在线交还的实例。
    cases = cases.sort_values("Q_hb", ascending=False, kind="stable").drop_duplicates(
        "outcome_sha256"
    )
    assert cases.instance_id.is_unique
    return cases, receipts


def load_item(row, obs):
    path = Path(row["path"])
    assert sha256(path) == row["archive"]
    entry = pd.read_pickle(path)["entry"]
    item = prior_controls.decode(DOMAIN, entry, obs)
    meta = item[0]
    assert all(
        meta[k] == row[k] for k in ("instance_id", "root_sha256", "exogenous_sha256")
    )
    context = native.PolicyRandomContext(
        "carl", SEED, "development", row["instance_id"]
    )
    assert context.identity == row["policy_stream"]
    return item


@lru_cache(maxsize=1)
def runtime():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    obs = search.Observations(DOMAIN, search.WORLD)
    return (
        obs,
        search.world_assets(obs),
        search.CaRLLanelet("cuda", checkpoint=search.frozen_weights()),
    )


def signature(world):
    prefix = np.ascontiguousarray(world.trace[: world.frame + 1].round(5))
    return hashlib.sha256(prefix.tobytes()).hexdigest()


def solve(task):
    row, mode = task
    folder = OUT / "cases" / mode / row["instance_id"]
    finished = folder / "choices.csv"
    if finished.exists():
        return
    folder.mkdir(exist_ok=True, parents=True)
    obs, assets, policy = runtime()
    with traffic.integrated_world(DOMAIN):
        experiment = native.Experiment(load_item(row, obs), assets, policy)
        base = experiment.base
        assert base.frame == row["ads_steps"] and base.first_violation == base.frame
        assert row["outcome_sha256"] == signature(base)
        assert row["collision"] == (base.first_contact_frame[0] >= 0)
        assert row["offroad"] == bool(base.offroad[0])
        anchor = int(row["t_breach"]) if mode == "anchored" else None
        grid = anchored.AnchoredStudy(
            native.FRAMES, base.frame, experiment.execute, anchor_frame=anchor
        ).run()
    pd.DataFrame(grid.records.values()).to_csv(folder / "attempts.csv.gz", index=False)
    choices = []
    for name in SUPERVISIONS:
        result = {
            "instance_id": row["instance_id"],
            "mode_selection": mode,
            "supervision": name,
            "found": name in grid.winners,
            "failure_reason": grid.reason(name),
            "physical_steps": grid.cost,
            "censored": grid.censored,
        }
        if name in grid.winners:
            _, spec, data = grid.winners[name]
            result.update(grid.records[spec])
            if name == "minimal_k_star":
                result.update({"safe_without_" + k: v for k, v in grid.audit.items()})
            if mode == "anchored" and row["Q_hb"]:
                path = folder / (name + ".npz")
                np.savez_compressed(path, **data)
                result["trace_sha256"] = sha256(path)
        choices.append(result)
    pending = finished.with_suffix(".pending")
    pd.DataFrame(choices).to_csv(pending, index=False)
    pending.replace(finished)


def compare_anchors(cases, workers):
    with get_context("spawn").Pool(workers) as pool:
        tasks = product(cases.to_dict("records"), MODES)
        for count, _ in enumerate(pool.imap_unordered(solve, tasks), 1):
            if count % 100 == 0:
                print("局部复验", count, len(cases) * len(MODES), flush=True)
    choices = pd.concat(
        [
            pd.read_csv(OUT / "cases" / mode / key / "choices.csv", dtype=IDENTITIES)
            for key, mode in product(cases.instance_id, MODES)
        ],
        ignore_index=True,
    )
    choices = choices.merge(cases, on="instance_id", validate="m:1")
    assert len(choices) == len(cases) * len(SUPERVISIONS) * len(MODES)
    assert not choices.duplicated(
        ["instance_id", "supervision", "mode_selection"]
    ).any()
    choices.to_csv(OUT / "choices.csv.gz", index=False)
    ablation(choices).to_csv(REPORT / "handback_pilot_ablation.csv", index=False)
    return choices


def ablation(choices):
    rows = []
    for (mode, name), table in choices.groupby(["mode_selection", "supervision"]):
        for label in ("all", "collision", "offroad"):
            part = table if label == "all" else table.loc[table[label]]
            # 四种监督共用同一个穷举表，物理步只能按实例累计一次。
            cost = int(part.physical_steps.sum())
            roots = part.loc[part.found, "root_id"].nunique()
            rows.append(
                {
                    "mode_selection": mode,
                    "supervision": name,
                    "failure": label,
                    "effective_failures": len(part),
                    "roots": part.root_id.nunique(),
                    "qualified_roots": roots,
                    "physical_steps": cost,
                    "roots_per_10000_steps": 10000 * roots / cost if cost else np.nan,
                    **part.failure_reason.value_counts().to_dict(),
                }
            )
    return pd.DataFrame(rows)


def select_tracks(choices):
    """各监督独立取齐，用相同的排序规则在共同种子上抽取同支撑集。"""
    valid = choices.loc[
        choices.found & choices.Q_hb & choices.mode_selection.eq("anchored")
    ].copy()
    valid["support"] = valid.groupby("instance_id").supervision.transform("nunique")
    valid["priority"] = valid.instance_id.map(lambda k: seed("handback", k))
    valid = valid.sort_values(
        ["support", "priority", "instance_id"], ascending=[False, True, True]
    ).drop_duplicates(["supervision", "root_id"])
    common = set.intersection(
        *(set(valid.loc[valid.supervision == s, "root_id"]) for s in SUPERVISIONS)
    )
    selected = []
    for track, labels in TRACKS.items():
        for label in labels:
            source = "minimal_k_star" if label == SEAM else label
            pool = valid.loc[valid.supervision == source]
            if track == "common_support":
                pool = pool.loc[pool.root_id.isin(common)]
            if pool.empty or len(pool) > BATCH * UPDATES:
                raise ValueError(
                    f"{track} {label} 无法在固定预算内覆盖 {len(pool)} 个种子"
                )
            selected.append(
                pool.sort_values("root_id").assign(
                    track=track, model=track + "_" + label
                )
            )
    return pd.concat(selected, ignore_index=True)


def correction_loss(net, pool, samples, assets, *, seam):
    value = training.loss(net, pool, samples, assets)
    if seam:
        # 材料从首个纠正点开始，因此第 k 个零基索引正好是交还首步。
        first = [(i, pool[i][1], -1) for i, _, _ in samples]
        assert all(j < len(pool[i][0]["actor"]) for i, j, _ in first)
        value = value + SEAM_WEIGHT * training.loss(net, pool, first, assets)
    return value


def fit(dest, pool, assets, retention, *, seam):
    recipe, keep, replay = retention
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    base = search.frozen_weights()
    teacher = (
        search.CaRLLanelet("cuda", checkpoint=base)
        .policy.network.eval()
        .requires_grad_(False)
    )
    net = search.CaRLLanelet("cuda", checkpoint=base).policy.network
    assert train.configure(net) == recipe["trainable"]
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=1e-4)
    stream = list(training.draws(pool))
    assert len(stream) == UPDATES * BATCH and len({i for i, _, _ in stream}) == len(
        pool
    )
    log = []
    for i, draw in enumerate(keep):
        optimizer.zero_grad(set_to_none=True)
        regular, _ = train.native_loss(
            net, teacher, train.collate([replay[j] for j in draw["native"]], "cuda")
        )
        regular.backward()
        native_grad = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        recorded = [training.REPAIR / "recorded_keep" / f for f in draw["recorded"]]
        retained = 0.5 * sum(
            train.execution_loss(net, files, "cuda", assets, teacher).mean()
            for files in (recorded, draw["generated"])
        )
        retained.backward()
        keep_grad = flatten_gradients(params)
        optimizer.zero_grad(set_to_none=True)
        correction = correction_loss(
            net, pool, stream[i * BATCH : (i + 1) * BATCH], assets, seam=seam
        )
        correction.backward()
        grad = native_grad + keep_grad + CORRECTION_WEIGHT * flatten_gradients(params)
        for p, v in zip(params, grad.split([p.numel() for p in params]), strict=True):
            p.grad = v.view_as(p)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        before = torch.cat([p.detach().flatten() for p in params])
        optimizer.step()
        step = constrain_step(params, before, [native_grad, keep_grad])
        log.append(
            {
                "update": i + 1,
                "native": regular.item(),
                "keep": retained.item(),
                "correction": correction.item(),
                "step": step["actual_step_norm"],
            }
        )
    changed = {
        k
        for k, v in teacher.state_dict().items()
        if not torch.equal(v, net.state_dict()[k])
    }
    assert changed and changed.issubset(recipe["trainable"]) and len(log) == UPDATES
    dest.mkdir(exist_ok=True)
    handback_fit.save(dest, net.state_dict(), stream, log)


def train_models(roster, retention):
    obs = search.Observations(DOMAIN, search.WORLD)
    assets = search.world_assets(obs)
    adapter = search.CaRLLanelet("cpu", checkpoint=search.frozen_weights())
    paths = {"Base": search.frozen_weights()}
    for model, block in roster.groupby("model", sort=False):
        dest = OUT / "training" / model
        if not handback_fit.complete(dest):
            pool = []
            for row in block.to_dict("records"):
                name = row["supervision"]
                path = OUT / "cases/anchored" / row["instance_id"] / (name + ".npz")
                info = dict(row, arm="full" if name == "full_teacher" else name)
                pool.append(
                    training.material(load_item(row, obs), path, info, adapter, assets)
                )
            fit(dest, pool, assets, retention, seam=model.endswith(SEAM))
        assert handback_fit.complete(dest)
        paths[model] = dest / "weights.pth"
    assert len(paths) == 10
    return paths


def diagnose_collision(item, assets, policy, world, signals):
    """仅在全部权重封存后诊断开发集，不导出开发场景的监督轨迹。"""
    experiment = native.Experiment(item, assets, policy)
    assert signature(experiment.base) == signature(world)
    study = anchored.AnchoredStudy(
        native.FRAMES, world.frame, experiment.execute, anchor_frame=signals["t_breach"]
    ).run()
    best = study.winners.get("minimal_k_star")
    return {
        "diagnostic_steps": study.cost,
        "diagnostic_reason": study.reason("minimal_k_star"),
        "diagnostic_count": best[1].count if best else 0,
        "diagnostic_censored": study.censored,
    }


def evaluate(paths, panel, items):
    assets = search.world_assets(search.Observations(DOMAIN, search.WORLD))
    risk = panel.set_index("instance", verify_integrity=True).risk
    rows = []
    for model, weight in paths.items():
        policy = search.CaRLLanelet("cuda", checkpoint=weight)
        with traffic.integrated_world(DOMAIN):
            for item in items:
                key = item[0]["instance_id"]
                world, actions = search.execute(item, assets, policy)
                assert not any(a["fallback"] for a in actions)
                result = assess_final_world({}, world, DOMAIN)
                signals = traffic.extract_causal_signals(
                    DOMAIN,
                    {},
                    world,
                    terminal_frame=world.frame,
                    collision=result["collision"],
                    offroad=result["offroad"],
                )
                signals.pop("events")
                strong = (
                    signals["t_breach"] >= 0
                    or signals["has_cascade"]
                    or signals["has_social_evidence"]
                )
                diagnostic = {
                    "diagnostic_steps": 0,
                    "diagnostic_count": 0,
                    "diagnostic_reason": "not_applicable",
                    "diagnostic_censored": False,
                }
                if (
                    model == "Base"
                    and result["world_valid_prefix"]
                    and result["collision"]
                    and strong
                ):
                    diagnostic = diagnose_collision(
                        item, assets, policy, world, signals
                    )
                rows.append(
                    {
                        "model": model,
                        "instance_id": key,
                        "root_sha256": item[0]["root_sha256"],
                        "status": native.status(world),
                        "shield": False,
                        **traffic.classify_risk_band(DOMAIN, risk.at[key]),
                        **result,
                        **signals,
                        **diagnostic,
                    }
                )
    data = pd.DataFrame(rows)
    assert len(data) == 4480 and not data.duplicated(["model", "instance_id"]).any()
    return data


def summarize(data, roster):
    base = data[data.model == "Base"].set_index("instance_id", verify_integrity=True)
    multi = base.diagnostic_count.gt(1) & ~base.diagnostic_censored
    one = (
        data[data.model == "full_coverage_fixed_k1"]
        .set_index("instance_id")
        .loc[base.index]
    )
    summaries = []
    for model, part in data.groupby("model"):
        other = part.set_index("instance_id", verify_integrity=True).loc[base.index]
        valid = base.world_valid_prefix & other.world_valid_prefix
        safe = valid & ~base.violation & ~other.violation
        rescued = multi & valid & ~other.violation
        row = {
            "model": model,
            "total": len(base),
            "training_roots": roster.loc[roster.model == model, "root_id"].nunique(),
            "post_weight": (
                0.0 if model == "Base" or model.endswith("full_teacher") else 0.25
            ),
            "seam_weight": SEAM_WEIGHT if model.endswith(SEAM) else 0.0,
            "valid_pairs": valid.sum(),
            "background_invalid": (~valid).sum(),
            "physical_steps": other.physical_steps.sum(),
            "diagnostic_steps": other.diagnostic_steps.sum(),
            "common_safe": safe.sum(),
            "progress_m": other.progress_m[safe].mean(),
            "progress_delta_m": (other.progress_m - base.progress_m)[safe].mean(),
            "diagnostic_censored": base.diagnostic_censored.sum(),
            "multistep_interaction_collisions": multi.sum(),
            "multistep_valid_pairs": (multi & valid).sum(),
            "multistep_collision_removed": (multi & valid & ~other.collision).sum(),
            "multistep_collision_persisted": (multi & valid & other.collision).sum(),
            "multistep_safe": rescued.sum(),
            "multistep_safe_while_single_collides": (
                rescued & one.world_valid_prefix & one.collision
            ).sum(),
        }
        for endpoint in ("collision", "offroad", "violation"):
            before, after = base[endpoint], other[endpoint]
            row.update(
                {
                    endpoint + "_before": (before & valid).sum(),
                    endpoint + "_after": (after & valid).sum(),
                    endpoint + "_added": (~before & after & valid).sum(),
                    endpoint + "_removed": (before & ~after & valid).sum(),
                    endpoint + "_net": after[valid].sum() - before[valid].sum(),
                }
            )
        summaries.append(row)
    return pd.DataFrame(summaries)


def main(*, workers=2, dry_run=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    assert (training.UPDATES, training.BATCH) == (UPDATES, BATCH)
    panel, items = development()
    retention = training.inputs()
    assert retention[0]["seed"] == SEED
    if dry_run:
        with traffic.integrated_world(DOMAIN):
            search.world_assets(search.Observations(DOMAIN, search.WORLD))
        print(
            "只读核验通过，隔离开发场景",
            len(items),
            "保持流",
            len(retention[1]),
            "权重数",
            sum(map(len, TRACKS.values())),
        )
        return
    cases, receipts = collect_failures(panel)
    files = [
        Path(__file__),
        ROSTER,
        search.frozen_weights(),
        training.REPAIR / "keep_stream.json",
        *[Path(m.__file__) for m in (training, train, native, traffic, anchored)],
    ]
    freeze(
        OUT / "protocol.json",
        {
            "master": SEED,
            "world": "M2-Final",
            "shield": False,
            "inputs": receipts,
            "sources": {str(p): sha256(p) for p in files},
            "physics_hz": 25,
            "cap": anchored.CAP,
            "modes": list(MODES),
            "population": "对全部唯一有效失效比较锚定效率，仅在线交还双次复验通过者可入训",
            "tracks": {k: list(v) for k, v in TRACKS.items()},
            "updates": UPDATES,
            "batch": BATCH,
            "learning_rate": LEARNING_RATE,
            "correction_weight": CORRECTION_WEIGHT,
            "post_weight": 0.25,
            "seam_weight": SEAM_WEIGHT,
            "seam": "纠正损失内额外加入交还首步执行对齐损失，保留交还后随机步",
            "multistep": "权重封存后，仅在基准有效碰撞中按配对击穿、级联或社会证据筛查，再独立复验未截尾且最小充分步数大于一的案例，诊断步数另计",
        },
    )
    REPORT.mkdir(exist_ok=True, parents=True)
    choices = compare_anchors(cases, workers)
    roster = select_tracks(choices)
    folder = OUT / "training"
    folder.mkdir(exist_ok=True)
    roster.to_csv(folder / "roster.csv", index=False)
    freeze(
        folder / "protocol.json",
        {
            "study": sha256(OUT / "protocol.json"),
            "roster": sha256(folder / "roster.csv"),
            "shield": False,
            "updates": UPDATES,
            "batch": BATCH,
        },
    )
    paths = train_models(roster, retention)
    freeze(
        OUT / "evaluation.json",
        {
            "protocol": sha256(folder / "protocol.json"),
            "weights": {k: sha256(v) for k, v in paths.items()},
            "shield": False,
        },
    )
    data = evaluate(paths, panel, items)
    data.to_csv(REPORT / "handback_pilot_outcomes.csv", index=False)
    summarize(data, roster).to_csv(REPORT / "handback_pilot_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    main(**vars(parser.parse_args()))
