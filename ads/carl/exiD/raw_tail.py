"""Build the recorded, unperturbed pre-peak Train control for exiD."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl.base_adaptation import aligned, next_decision, previous_decision, targets
from ads.carl.exiD.highway_base import ROOT, WORLD, arm_weight, read
from ads.carl.exiD.training_inputs import load_batch
from ads.carl.lanelet import CaRLLanelet
from ads.common.lanelet_native import due
from ads.common.new_ads_adaptation_data import actor_slots, local_poses, recorded_inputs
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from ads.common.randomness import PolicyRandomContext
from ads.comparison.protocol import SEED, TABLES, seed, sha256
from normalizing_flow.exid_ind.curved_conditions import Observations

OUT = ROOT / "imitation"
RAW = OUT / "raw"
REPAIR = ROOT / "repair"


def sample(inputs, adapter, key, f):
    w = inputs.world
    trace = w.trace[:, 0]
    length = w.size[0, 0]
    if not w.present[previous_decision(f) : f + 6, 0].all():
        return None
    adapter.reset(inputs, PolicyRandomContext("carl", SEED, "training", key))
    features = []
    actions = []
    for t in [f, next_decision(f)]:
        before = previous_decision(t)
        w.frame = t
        adapter.action = targets(trace, before, t, trace[before], length)
        features.append(adapter.encode(inputs.build())[0])
        actions.append(targets(trace, t, next_decision(t), trace[t], length))
    future = trace[f + 1 : f + 6, :4].copy()
    future[:, :3] = local_poses(future[:, :3], trace[f, :3])
    result = dict(
        target=np.stack(actions),
        future=future.astype("f"),
        initial=trace[f, 3:].astype("f"),
        hold=np.int64(next_decision(f) - f),
        length=np.float32(length),
        frame=np.int64(f),
    )
    result.update({k: np.stack([z[k] for z in features]) for k in features[0]})
    if all(np.isfinite(v).all() for v in result.values()):
        return result


def select(data):
    rng = np.random.default_rng(seed("exiD", "raw"))
    data = data.loc[rng.permutation(data.index)].drop_duplicates(
        ["recording_id", "ego_id"]
    )
    bins = ["site_id", "interaction"]
    quotas = data.groupby(bins).size() * 500 / len(data)
    floor = quotas.astype(int)
    floor.loc[(quotas - floor).nlargest(500 - floor.sum()).index] += 1
    return data[
        data.groupby(bins).cumcount() < data.set_index(bins).index.map(floor).to_numpy()
    ]


def main():
    if (OUT / "raw_protocol.json").exists():
        check = read(OUT / "raw_protocol.json")
        if (
            sha256(OUT / "raw_roster.csv") != check["roster"]
            or sha256(Path(__file__)) != check["source"]
        ):
            raise ValueError("raw contract")
        return
    start = perf_counter()
    RAW.mkdir(parents=True, exist_ok=True)
    windows = WORLD / "slots/windows.csv"
    pool = pd.read_csv(windows).query("split=='train' and tail")
    prior = set()
    for path in [
        ROOT / "base_adaptation/train_cohort.json",
        REPAIR / "recorded_keep/roster.json",
    ]:
        for item in read(path)["selected"]:
            prior.add(tuple(map(int, item["instance_id"].split(":")[-3:])))
    obs = Observations("exiD", WORLD)
    assets = world_assets(obs)
    model = CaRLLanelet("cpu", checkpoint=arm_weight(ROOT, "repair", "Base"))
    roster = []
    for recording, rows in pool.groupby("recording_id"):
        actors = actor_slots(WORLD, recording)
        for row in rows.to_dict("records"):
            ego, first = row["ego_id"], row["frame"]
            key = f"exiD:recorded:{recording:02d}:{ego}:{first}"
            item = {
                k: row[k]
                for k in (
                    "recording_id",
                    "ego_id",
                    "frame",
                    "site_id",
                    "interaction",
                    "peak_frame",
                    "slot_index",
                )
            }
            item.update(instance_id=key, reason="unrepresented")
            roster.append(item)
            if not row["retained_peak"] or row["slot_index"] < 0:
                continue
            f = max(
                (t for t in range(5, 143) if due(t) and t < row["peak_frame"] - first),
                default=None,
            )
            if f is None:
                item.update(reason="no_prepeak_decision")
                continue
            if actors[row["slot_index"], 0] != ego or any(
                (recording, ego, t) in prior for t in range(first - 149, first + 150)
            ):
                raise ValueError(key)
            result = sample(recorded_inputs(obs, row), model, key, f)
            if result is None:
                item.update(reason="missing")
                continue
            name = f"{recording}_{ego}_{first}.npz"
            np.savez_compressed(RAW / name, **result)
            item.update(
                reason="eligible",
                decision=f,
                file=name,
                sha256=sha256(RAW / name),
                clipped=bool((abs(result["target"][:, 0]) >= 0.98).any()),
            )
        print(recording, len(roster), flush=True)
    table = pd.DataFrame(roster)
    eligible = table.query("reason=='eligible'")
    if len(eligible.drop_duplicates(["recording_id", "ego_id"])) < 500:
        raise ValueError("insufficient recording identities")
    picked = select(eligible)
    assert len(picked) == 500
    table["draw_order"] = pd.Series(np.arange(len(picked)), index=picked.index)
    for i in range(0, len(eligible), 32):
        part = eligible.iloc[i : i + 32]
        b = load_batch(RAW, part.file, "cpu")
        err = (
            aligned(
                b["target"],
                b["initial"],
                b["hold"],
                b["length"],
                assets.control,
                assets.speed_limit,
            )
            - b["future"]
        ).abs()
        table.loc[part.index, ["position_m", "yaw_rad", "speed_mps"]] = (
            torch.stack([err[:, :, :2].norm(dim=2), err[:, :, 2], err[:, :, 3]], 2)
            .mean(1)
            .numpy()
        )
    path = OUT / "raw_roster.csv"
    table.to_csv(path, index=False)
    freeze(
        OUT / "raw_protocol.json",
        dict(
            protocol=sha256(TABLES / "safety_protocol.json"),
            windows=sha256(windows),
            source=sha256(Path(__file__)),
            roster=sha256(path),
            seconds=perf_counter() - start,
        ),
    )
    print(table.reason.value_counts(), table.clipped.sum())


if __name__ == "__main__":
    main()
