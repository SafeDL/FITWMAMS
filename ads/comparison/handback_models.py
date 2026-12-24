"""Train equal-update corrections and load shield-free policies for paired evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import handback_training as exid
from ads.common import handback_fit as fit
from ads.common import handback_plan as plan
from ads.comparison import acceptance_execution as release
from ads.comparison import handback_supply as supply
from ads.comparison.highD import handback_training as high
from ads.comparison.protocol import SEED, freeze, sha256
from ads.flow_planner.rounD import handback_training as ring
from ads.vector_planner.inD import handback_training as urban

GROUPS = supply.study.GROUPS
CONTROLS = release.ARMS[:2]
B = "DP-B"
KEEP = "Matched-Keep"
UPDATES = {
    "highD": high.keep.STEPS,
    "inD": urban.UPDATES,
    "exiD": exid.UPDATES,
    "rounD": ring.UPDATES,
}


def training(group):
    return supply.folder(group) / "training"


def roster(group):
    return pd.read_csv(supply.folder(group) / "roster.csv", dtype=supply.TYPES)


def names(group):
    trained = sorted(roster(group).candidate.unique())
    if group in ("rounD", "inD"):
        trained.append(KEEP)
    return trained


def weights(group):
    domain, planner = GROUPS[group]
    sealed = release.weights(domain, planner)
    result = {arm: sealed[arm] for arm in CONTROLS}
    if group == "diffusion_planner":
        result[B] = sealed[release.ARMS[-1]]
    for name in names(group):
        dest = training(group) / name
        assert fit.complete(dest)
        info = json.loads((dest / "receipt.json").read_text())
        assert info["updates"] == UPDATES[domain]
        result[name] = info["weight"]
    return result


def policy(group, name):
    domain, planner = GROUPS[group]
    if name in CONTROLS or name == B:
        return release.policy(domain, planner, release.ARMS[-1] if name == B else name)
    file = training(group) / name / "weights.pth"
    if domain == "highD":
        return high.policy(planner, file)
    if domain == "exiD":
        return exid.search.CaRLLanelet("cuda", checkpoint=file)
    return (urban if domain == "inD" else ring).policy(file)


def register(group):
    domain, planner = GROUPS[group]
    root = supply.folder(group)
    protocol = root / "protocol.json"
    files = [
        protocol,
        root / "roster.csv",
        root / "capacity.csv",
        root / "choices.csv.gz",
        Path(__file__),
    ]
    modules = [
        fit,
        plan,
        exid,
        high,
        ring,
        urban,
        release,
        urban.train,
        ring.joint,
        high.keep,
        exid.train,
    ]
    files.extend(Path(m.__file__) for m in modules)
    if domain == "highD":
        files.append(high.keep.ROOT / planner / "training.json")
    if domain == "exiD":
        files.append(exid.REPAIR / "paired_training.json")
    if domain == "inD":
        files.extend(
            [urban.PROTOCOL, urban.PROTOCOL.parents[2] / "handback_retention.csv"]
        )
    if domain == "rounD":
        files.extend(
            [
                ring.native.CACHE / "protocol.json",
                ring.joint.BATCHES,
                ring.joint.KEEP_RECEIPT,
            ]
        )
    freeze(
        training(group) / "protocol.json",
        {
            "master": SEED,
            "group": group,
            "shield": False,
            "updates": UPDATES[domain],
            "files": {str(f): sha256(f) for f in files},
            "candidates": names(group),
            "reference": release.weights(domain, planner),
            "loss": "first applied 25 Hz command of each native decision, 0.25 post-return weight",
            "sampling": "cyclic seeded cases and ticks, uniform safe suffix",
            "batch": {
                "highD": high.BATCH,
                "exiD": exid.BATCH,
                "inD": urban.BATCH,
                "rounD": ring.BATCH,
            }[domain],
            "matched_keep": "inD same verified schedules, rounD archived 200 batches cycled five times with two half-period critical triplets and six regenerated nuPlan replay scenes per update; released controls remain primary",
        },
    )


def pool(group, table, obs, assets, adapter):
    domain, planner = GROUPS[group]
    samples = []
    for row in table.assign(group=group).to_dict("records"):
        item, _ = supply.load(row, obs)
        file = (
            supply.folder(group) / "cases" / row["instance_id"] / (row["arm"] + ".npz")
        )
        assert row["found"] and sha256(file) == row["trace_sha256"]
        if domain == "exiD":
            samples.append(exid.material(item, file, row, adapter, assets))
        else:
            with np.load(file) as z:
                data = dict(z)
            samples.append(
                high.material(item, planner, row, data)
                if domain == "highD"
                else plan.material(item, row, data, assets)
            )
    return samples


def train(group):
    torch.set_num_threads(1)
    register(group)
    domain, planner = GROUPS[group]
    supply.initialize(group)
    obs = supply.evaluator.obs
    assets = supply.assets
    adapter = None
    if domain == "exiD":
        keep = exid.inputs()
        adapter = exid.search.CaRLLanelet(
            "cpu", checkpoint=exid.search.frozen_weights()
        )
    elif domain == "inD":
        keep = urban.retention()
    table = roster(group)
    folder = training(group)
    for name in names(group):
        dest = folder / name
        if fit.complete(dest):
            continue
        samples = (
            None
            if name == KEEP
            else pool(group, table[table.candidate == name], obs, assets, adapter)
        )
        if domain == "highD":
            high.train(planner, dest, samples)
        elif domain == "exiD":
            exid.fit(folder, name, samples, assets, keep)
        elif domain == "inD":
            urban.train_arm(dest, samples, assets, keep)
        else:
            ring.train(dest, samples, assets)
        assert fit.complete(dest)
        policy(group, name)
        print(group, name, UPDATES[domain], flush=True)
    print(weights(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    train(parser.parse_args().group)
