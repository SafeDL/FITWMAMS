"""Independent paired inD diagnostic with the zero-latent reference-only move removed."""

import argparse
import pickle
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import atomic_json, content_digest, locked
from ads.common.cross_domain_search import Search, draw_prior, mutate
from ads.common.randomness import named_stream
from ads.failure_search.terminal_operator_allocation import OperatorAllocation
from ads.vector_planner.inD import data, independent, isolation, search
from process_dataset.shared.recording_split import SEED, sha256
from tools.dataset_paths import world_component

ROOT = data.RUN / "effective_search"
BLOCKS = ("structure", "initial", "knots")


def reservations():
    files, excluded = independent.exclusion_history(data.read(independent.RECORDING_PANEL)["rows"])
    panel = independent.ROOT / "panel.json"
    rows = [r for group in data.read(panel)["panels"].values() for r in group]
    if len(rows) != 10000:
        raise ValueError("Expected the frozen 10,000 generated cases")
    selection = data.RUN.parent / "challenge/selection.csv"
    challenge = pd.read_csv(selection)
    for group, values, column in zip(excluded, isolation.identity_sets(rows), ("root", "exogenous"), strict=True):
        group.update(values)
        group.update(challenge[column])
    return excluded, content_digest([sha256(p) for p in [*files, panel, selection]])


class EffectiveSearch(Search):
    def __init__(self, method, rng):
        super().__init__(method, rng, search.BUDGET)
        self.alloc = OperatorAllocation(BLOCKS, reference_cost_s=search.STEPS * .04)
        self.elapsed = 0.

    def weights(self, phase):
        if self.adaptive:
            return self.alloc.probabilities(phase)
        return {**dict.fromkeys(BLOCKS, .8 / len(BLOCKS)), "joint": .2}

    def next(self, prior, topology_count):
        parent = self.pool.parent() if self.rng.random() >= .25 else None
        phase = "terminal" if self.adaptive and self.pool.terminal else "progress"
        if parent is None:
            latent = draw_prior(prior.integers(topology_count), prior)
            return latent, content_digest(latent.body()), parent, "fresh", phase
        root, old = self.latents[parent]
        weights = self.weights(phase)
        operator = self.rng.choice(list(weights), p=list(weights.values())).item()
        return mutate(old, operator, self.rng), root, parent, operator, phase


class Diagnostic(search.Campaign):
    def __init__(self, arm, repeat):
        weights = search.frozen_base()
        self.folder = ROOT / f"{arm}_{repeat}"
        self.excluded, history = reservations()
        self.seed = named_stream(SEED, "inD_effective_moves", repeat)
        original = data.read(search.ROOT / f"{arm}_{repeat}/protocol.json")
        assets = dict(base_sha256=sha256(weights), world_sha256=sha256(data.WORLD / "world_assets/frozen.json"),
                      flow_sha256=sha256(world_component(data.WORLD, "normalizing_flow") / "tail_staged_flow.pt"),
                      diffusion_sha256=sha256(world_component(data.WORLD, "diffusion") / "reference_diffusion.pt"))
        if any(original[k] != v for k, v in assets.items()):
            raise ValueError("Search requires the historical models")
        self.protocol = dict(**assets, arm=arm, repeat=repeat, seed=SEED, pair_seed=self.seed, budget=search.BUDGET,
                             shared=search.INITIAL_ROOTS, exclusions=history, blocks=list(BLOCKS), joint=.2,
                             fresh=.25, device="cuda", diagnostic=sha256(Path(__file__)),
                             campaign=sha256(Path(search.__file__)), kernel=sha256(Path(mutate.__code__.co_filename)))
        atomic_json(self.folder / "protocol.json", self.protocol)
        obs = data.Observations("inD", data.WORLD)
        self.assets = search.world_assets(obs)
        self.policy = search.model.VectorPolicy("cuda", weights)
        self.flow = search.ScenarioSampler("inD", data.WORLD, "tail", "cuda")
        self.refs = search.ReferenceSampler(obs, "cuda")
        if self.refs.decoder["mode"] != "residual_zero_latent":
            raise ValueError("Reference-only proposals may be effective for this decoder")
        self.cutoff = data.read(data.WORLD / "slots/inputs.json")["threshold"]
        self.common = np.random.default_rng(named_stream(self.seed, "shared"))
        self.prior = np.random.default_rng(named_stream(self.seed, "fresh"))
        self.state = EffectiveSearch(arm, np.random.default_rng(named_stream(self.seed, "mutations")))
        self.counts, self.trials, self.started = Counter(), 0, False
        self.progress = self.folder / "progress.pkl"
        if self.progress.is_file():
            with self.progress.open("rb") as stream:
                protocol, self.state, self.common, self.prior, self.counts, self.trials, self.started = pickle.load(stream)
            if protocol != self.protocol:
                raise ValueError("Diagnostic continuation mismatch")
        self.start = perf_counter() - self.state.elapsed

    def persist(self):
        self.state.elapsed = perf_counter() - self.start
        super().persist()

    def run(self):
        super().run()
        pd.DataFrame([dict(search_seconds=self.state.elapsed, including_metrics_s=perf_counter() - self.start)]).to_csv(
            self.folder / "timing.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=search.ARMS)
    parser.add_argument("repeat", type=int, choices=range(3))
    args = parser.parse_args()
    torch.set_num_threads(1)
    search.register_cost_balancer()
    folder = ROOT / f"{args.arm}_{args.repeat}"
    with locked(folder.with_suffix(".lock")):
        if not (folder / "timing.csv").exists():
            Diagnostic(args.arm, args.repeat).run()


if __name__ == "__main__":
    main()
