"""Prepare exiD CaRL training examples and draw reproducible task/site batches."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import torch

from ads.carl.recovery_examples import examples
from ads.common.new_ads_adaptation_data import recorded_inputs
from ads.common.new_ads_cases import freeze
from process_dataset.shared.recording_split import SEED, sha256


def material_inputs(observations, rows, folder, adapter, assets):
    records = []
    for count, row in enumerate(sorted(rows, key=lambda r: (r["recording_id"], r["slot_index"])), 1):
        identity = row["instance_id"]
        token = hashlib.sha256(identity.encode()).hexdigest()[:20]
        receipt = folder / f"{token}.json"
        if receipt.exists():
            entries = json.loads(receipt.read_text())
            if any(
                item["instance_id"] != identity or item.get("sha256") != sha256(folder / item["file"])
                for item in entries
                if "file" in item
            ):
                raise ValueError(f"Features differ from the sealed example at {identity}")
        else:
            inputs = recorded_inputs(observations, row, with_logged_past=True)
            seed = int.from_bytes(hashlib.sha256(f"{SEED}/{identity}".encode()).digest()[:8], "big")
            entries = []
            for n, sample in enumerate(
                examples(adapter, inputs, row, np.random.default_rng(seed), assets=assets)
            ):
                item = {key: row[key] for key in ("instance_id", "recording_id", "site_id", "task")}
                item["frame"] = int(sample["frame"])
                if "rejected" in sample:
                    item["rejected"] = sample["rejected"]
                else:
                    name = f"{token}_{n}.npz"
                    temporary = folder / f"{token}_{n}.tmp.npz"
                    np.savez_compressed(temporary, **sample)
                    temporary.replace(folder / name)
                    item.update(file=name, sha256=sha256(folder / name))
                entries.append(item)
            freeze(receipt, entries)
        records.extend(entries)
        if count % 25 == 0 or count == len(rows):
            print(observations.dataset, "Train windows prepared", count, len(rows), len(records), flush=True)
    return records


class BalancedBatches:
    def __init__(self, rows, seed):
        self.rng = np.random.default_rng(seed)
        self.groups = defaultdict(lambda: defaultdict(list))
        for item in rows:
            if "file" in item:
                self.groups[item["task"]][item["site_id"]].append(item["file"])
        self.tasks = sorted(self.groups)
        self.offset = 0
        self.queues = defaultdict(list)

    def draw(self, size):
        batch = []
        for _ in range(size):
            task = self.tasks[self.offset % len(self.tasks)]
            self.offset += 1
            sites = self.groups[task]
            if not self.queues[task]:
                self.queues[task] = self.rng.permutation(sorted(sites)).tolist()
            site = self.queues[task].pop()
            key = task, site
            if not self.queues[key]:
                self.queues[key] = self.rng.permutation(sites[site]).tolist()
            batch.append(self.queues[key].pop())
        return batch


def load_batch(folder, files, device):
    inputs = defaultdict(list)
    for file in files:
        with np.load(folder / file) as example:
            for key in example.files:
                inputs[key].append(example[key])
    return {key: torch.from_numpy(np.stack(items)).to(device) for key, items in inputs.items()}


def coverage_pass(material):
    rng = np.random.default_rng(SEED)
    windows = defaultdict(list)
    for item in material:
        if "file" in item:
            windows[item["instance_id"]].append(item["file"])
    return rng.permutation([rng.choice(samples) for samples in windows.values()]).tolist()
