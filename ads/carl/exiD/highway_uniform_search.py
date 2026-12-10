"""Run the uniform risk-subset comparator on each frozen CaRL search prefix."""

import argparse
import fcntl
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD import highway_search as adaptive
from ads.common.cross_domain_search import Search
from ads.common.cross_domain_search_checkpoint import register_cost_balancer
from ads.common.new_ads_cases import freeze
from ads.common.randomness import named_stream
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import PROJECT_ROOT, recorded_protocol
from tools.dataset_paths import world_component


class Campaign(adaptive.Campaign):
    def __init__(self, repeat, device):
        checkpoint = adaptive.frozen_weights()
        source = adaptive.ROOT / "search" / f"adaptive_{repeat}"
        self.folder = source.with_name(f"uniform_{repeat}")
        registered = json.loads((source / "protocol.json").read_text())
        runtime = {str(Path(fn.__code__.co_filename).resolve().relative_to(PROJECT_ROOT)): sha256(fn.__code__.co_filename)
                   for fn in (adaptive.Campaign.evaluate, adaptive.verify,
                              adaptive.execute, Search.__init__)}
        self.budget = registered["budget"]
        if self.budget != adaptive.BUDGET or registered["seed"] != adaptive.SEED:
            raise ValueError("Frozen budget or seed changed")
        if any(sha256(path) != registered[key] for key, path in (
            ("exclusions_sha256", adaptive.EXCLUSIONS),
            ("base_decision_sha256", adaptive.BASE),
            ("world_sha256", adaptive.WORLD / "world_assets/frozen.json"),
            ("tail_flow_sha256", world_component(adaptive.WORLD, "normalizing_flow") / "tail_staged_flow.pt"),
            ("diffusion_sha256", world_component(adaptive.WORLD, "diffusion") / "reference_diffusion.pt"),
        )):
            raise ValueError("Frozen adaptive inputs changed")
        history = json.loads(adaptive.EXCLUSIONS.read_text())["identities"]
        self.excluded_roots = {row["root_sha256"] for row in history}
        self.excluded_streams = {row["exogenous_sha256"] for row in history}
        self.stream = registered["stream"]
        ledger = pd.read_csv(source / "outcomes.csv", keep_default_na=False, low_memory=False)
        keys = ["root_id", "instance_id", "eligible", "qualified", "physical_steps",
                "background_steps", "ads_steps", "witness_steps", "outcome_sha256"]
        for flag in ("eligible", "qualified"):
            ledger[flag] = ledger[flag].eq("True") if ledger[flag].dtype == object else ledger[flag]
        self.shared = ledger.loc[ledger.operator.eq("shared"), keys].to_dict("records")
        if sum(row["eligible"] for row in self.shared) != registered["initial_roots"]:
            raise ValueError("Frozen adaptive prefix is incomplete")
        self.protocol = {
            "method": "uniform_subset",
            "device": device,
            "budget": self.budget,
            "repetition": repeat,
            "seed": registered["seed"],
            "stream": self.stream,
            "base_sha256": adaptive.CHECKPOINT,
            "shared_roots": registered["initial_roots"],
            "adaptive_protocol_sha256": sha256(source / "protocol.json"),
            "adaptive_outcomes_sha256": sha256(source / "outcomes.csv"),
            "implementation_sha256": sha256(__file__),
            "runtime_sha256": runtime,
        }
        protocol_path = self.folder / "protocol.json"
        self.protocol = recorded_protocol(protocol_path, self.protocol, dataset="exiD",
                                          source_files={"implementation_sha256": __file__})
        freeze(protocol_path, self.protocol)
        obs = adaptive.Observations("exiD", adaptive.WORLD)
        self.assets = adaptive.world_assets(obs)
        self.flow = adaptive.ScenarioSampler("exiD", adaptive.WORLD, "tail", device)
        self.refs = adaptive.ReferenceSampler(obs, device)
        self.policy = adaptive.CaRLLanelet(device, checkpoint=checkpoint)
        self.cutoff = json.loads((adaptive.WORLD / "slots/inputs.json").read_text())["threshold"]
        self.rng = np.random.default_rng(self.stream)
        self.state = Search("uniform", np.random.default_rng(named_stream(self.stream, "mutations")), self.budget)
        self.counts, self.trials, self.started = Counter(), 0, False
        self.progress = self.folder / "progress.pkl"
        register_cost_balancer()
        if self.progress.is_file():
            with self.progress.open("rb") as source:
                protocol, self.state, self.rng, self.counts, self.trials, self.started = pickle.load(source)
            if protocol != self.protocol or self.state.cost > self.budget:
                raise ValueError("Cannot resume mismatched search state")

    def persist(self):
        if not self.started:
            index = len(self.state.rows) - 1
            actual = self.state.rows[index]
            expected = self.shared[index]
            if any(actual.get(key, "") != value for key, value in expected.items()):
                raise ValueError(f"Uniform and adaptive prefixes differ at trial {index}: "
                                 f"{[(k, actual.get(k, ''), v) for k, v in expected.items() if actual.get(k, '') != v]}")
        super().persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeat", type=int, choices=range(3))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    folder = adaptive.ROOT / "search" / f"uniform_{args.repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        Campaign(args.repeat, args.device).run()


if __name__ == "__main__":
    main()
