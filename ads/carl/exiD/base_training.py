"""Train the exiD CaRL Base from its frozen cohorts in a reconstruction directory."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
import torch

from ads.carl.base_adaptation import objective
from ads.carl.exiD.highway_base import ADAPTATION, ADMISSION
from ads.carl.exiD.ramp_cohort import TASKS, WORLD
from ads.carl.exiD.training_inputs import (
    BalancedBatches,
    coverage_pass,
    load_batch,
    material_inputs,
)
from ads.carl.lanelet import CaRLLanelet
from ads.carl.recovery_examples import examples
from ads.carl.repair_objective import configure
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from normalizing_flow.exid_ind.curved_conditions import Observations
from process_dataset.shared.recording_split import SEED, sha256

TRAIN = ADAPTATION / "train_cohort.json"
VAL = ADMISSION / "val_cohort.json"
GRID = (600, 900, 1200)


def register(recipe):
    adapter = CaRLLanelet("cpu")
    names = configure(adapter.policy.network)
    freeze(
        recipe,
        {
            "candidate": "carl",
            "dataset": "exiD",
            "seed": SEED,
            "grid": [0, *GRID],
            "train_cohort_sha256": sha256(TRAIN),
            "val_cohort_sha256": sha256(VAL),
            "official": adapter.evidence,
            "trainable": names,
            "frozen_cnn_layers": list(range(17)),
            "anchors": "One random factual and one curvature-weighted factual anchor; paired near-boundary 0.5–1.0 m position and yaw perturbation where a legal five-step recovery exists",
            "sampling": "Three windows per maneuver each update, cover every source once by update 467; later devote two of each maneuver's three slots to eligible recovery examples, one to factual examples",
            "loss": "native normalized-action Huber and 0.65 times 25 Hz five-step execution alignment",
            "optimizer": "AdamW lr=1e-4, wd=1e-4, clip 5, cosine to 10% over 1200 updates",
            "source": {
                f.__name__: sha256(Path(f.__code__.co_filename)) for f in (examples, objective, register)
            },
        },
    )
    return recipe


def prepare_worker(rows, *, features):
    torch.set_num_threads(1)
    obs = Observations("exiD", WORLD)
    return material_inputs(obs, rows, features, CaRLLanelet("cpu"), world_assets(obs))


def prepare(recipe, output):
    features = output / "train_inputs"
    features.mkdir(parents=True, exist_ok=True)
    freeze(features / "provenance.json", {"recipe_sha256": sha256(recipe)})
    rows = json.loads(TRAIN.read_text())["selected"]
    index = output / "training_examples.csv"
    if not index.exists():
        ordered = sorted(rows, key=lambda r: (r["recording_id"], r["slot_index"]))
        groups = [
            [r for r in ordered if r["recording_id"] == k]
            for k in sorted({r["recording_id"] for r in ordered})
        ]
        with ProcessPoolExecutor(8) as executor:
            material = [
                r for part in executor.map(partial(prepare_worker, features=features), groups) for r in part
            ]
        df = pd.DataFrame(material)
        df["edge_recovery"] = df.file.str.endswith("_2.npz")
        part = index.with_suffix(".part.csv")
        df.to_csv(part, index=False)
        part.replace(index)
    entries = pd.read_csv(index).to_dict("records")
    if set(r["instance_id"] for r in entries) != {r["instance_id"] for r in rows} or any(
        sha256(features / r["file"]) != r["sha256"] for r in entries
    ):
        raise ValueError("CaRL Train examples differ from sealed source identities")
    return entries


def train(recipe, output):
    torch.set_num_threads(1)
    features = output / "train_inputs"
    entries = prepare(recipe, output)
    completed = output / "training.json"
    if completed.exists():
        body = json.loads(completed.read_text())
        if body["recipe_sha256"] != sha256(recipe) or any(
            sha256(Path(c["path"])) != c["sha256"] for c in body["checkpoints"]
        ):
            raise ValueError("Completed CaRL adaptation changed")
        return
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    adapter = CaRLLanelet("cuda")
    network = adapter.policy.network.eval()
    names = configure(network)
    original = {k: v.cpu().clone() for k, v in network.state_dict().items()}
    params = [p for p in network.parameters() if p.requires_grad]
    assets = world_assets(Observations("exiD", WORLD))
    optimizer = torch.optim.AdamW(params, lr=0.0001, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, GRID[-1], eta_min=1e-5)
    buckets = {task: [r for r in entries if r["task"] == task] for task in TASKS}
    coverage = {task: coverage_pass(group) for task, group in buckets.items()}
    ordinary = {
        task: BalancedBatches([r for r in group if not r["edge_recovery"]], SEED)
        for task, group in buckets.items()
    }
    edges = {
        task: BalancedBatches([r for r in group if r["edge_recovery"]], SEED)
        for task, group in buckets.items()
    }
    by_file = {r["file"]: r for r in entries}
    used, history, checks = set(), [], []
    for step in range(1, GRID[-1] + 1):
        files = []
        for task, queue in coverage.items():
            batch = queue[:3]
            del queue[:3]
            if len(batch) < 3:
                batch.extend(edges[task].draw(min(2, 3 - len(batch))))
                batch.extend(ordinary[task].draw(3 - len(batch)))
            files.extend(batch)
        used.update(by_file[x]["instance_id"] for x in files)
        optimizer.zero_grad(set_to_none=True)
        batch = load_batch(features, files, "cuda")
        loss, _ = objective(network, batch, assets.control, assets.speed_limit)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        history.append(
            {
                "step": step,
                "loss": loss.item(),
                "gradient_norm": grad.item(),
                "unique_windows": len(used),
                "edge_exposures": sum(by_file[x]["edge_recovery"] for x in files),
            }
        )
        if step % 100 == 0:
            print(history[-1], flush=True)
        if step in GRID:
            if len(used) != len({r["instance_id"] for r in entries}):
                raise ValueError("Incomplete Train coverage")
            path = output / "weights" / f"candidate_{step}.pth"
            path.parent.mkdir(exist_ok=True)
            part = path.with_suffix(".part.pth")
            adapter.policy.export_native(part)
            restored = CaRLLanelet("cpu", checkpoint=part).policy.network.state_dict()
            changed = {k for k, v in restored.items() if not torch.equal(v, original[k])}
            if (
                not changed
                or changed - set(names)
                or any(not torch.equal(v, network.state_dict()[k].cpu()) for k, v in restored.items())
            ):
                raise ValueError("CaRL native export differs from learned tensors")
            part.replace(path)
            checks.append(
                {
                    "update": step,
                    "path": str(path),
                    "sha256": sha256(path),
                    "changed_tensors": sorted(changed),
                }
            )
            pd.DataFrame(history).to_csv(output / "training_loss.csv", index=False)
    freeze(
        completed,
        {
            "recipe_sha256": sha256(recipe),
            "examples_sha256": sha256(output / "training_examples.csv"),
            "loss_sha256": sha256(output / "training_loss.csv"),
            "checkpoints": checks,
        },
    )
