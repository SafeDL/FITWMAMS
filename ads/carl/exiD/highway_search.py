"""Run and resume the three registered exiD highway CaRL search repetitions."""

import argparse
import fcntl
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl.exiD.highway_witness import verify
from ads.carl.exiD.ramp_cohort import WORLD
from ads.carl.lanelet import CaRLLanelet
from ads.common.cross_domain_admission import (
    content_digest,
    exogenous_digest,
    root_digest,
)
from ads.common.cross_domain_search import (
    STEPS,
    Search,
    draw_prior,
    exposure,
    features,
    materialize,
    write_metrics,
)
from ads.common.cross_domain_search_checkpoint import register_cost_balancer
from ads.common.lanelet_witness import safe_background
from ads.common.native_base_search import BUDGET, EXTENDED, save_case
from ads.common.native_repair_world import execute
from ads.common.new_ads_admission import world_assets
from ads.common.new_ads_cases import freeze
from ads.common.randomness import named_stream
from ads.failure_search.trajectory_diversity import representation
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    reference_envelope,
)
from hierarchical_world_model.exid_ind.curved_world import qualify_background
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import recorded_protocol, resolve_artifact_path
from tools.dataset_paths import world_component

ROOT = domain_run("exiD", "carl_highway_repair")
BASE = ROOT / "base_admission/base_decision.json"
EXCLUSIONS = ROOT / "base_admission/historical_exclusions.json"
CHECKPOINT = "16c5f47aa1b9aa520ff911b1456b4a055ec89c5785581f9ba006f45d3325432a"


def pool_counts(root):
    outcomes, collisions = set(), set()
    for repeat in range(3):
        folder = root / f"adaptive_{repeat}"
        report = json.loads((folder / f"report_{BUDGET}.json").read_text())
        rows = pd.read_csv(folder / "outcomes.csv", low_memory=False)
        base = rows[rows.physical_steps.cumsum() <= BUDGET]
        if report["charged_physical_steps"] != BUDGET or base.physical_steps.sum() != BUDGET:
            raise ValueError("The initial search has incomplete physical-step accounting")
        pool = base[base.qualified]
        outcomes.update(pool.outcome_sha256)
        collisions.update(pool.loc[pool.collision.eq(True), "outcome_sha256"])
    decision = {"unique_cases": len(outcomes), "unique_collision_cases": len(collisions),
                "extend": len(outcomes) < 500 or len(collisions) < 100}
    freeze(root / "base_budget_review.json", decision)
    return decision


def frozen_weights():
    receipt = json.loads(BASE.read_text())
    path = resolve_artifact_path(receipt["frozen_base_path"])
    if (
        receipt["status"] != "base_frozen"
        or receipt["model"] != "carl"
        or receipt["selected_update"] != 1200
        or receipt["frozen_base_sha256"] != CHECKPOINT
        or sha256(path) != CHECKPOINT
    ):
        raise ValueError(
            "The search requires the byte-verified frozen CaRL highway Base"
        )
    return path


class Campaign:
    def __init__(self, repeat, extend, device):
        checkpoint = frozen_weights()
        self.folder = ROOT / "search" / f"adaptive_{repeat}"
        self.budget = EXTENDED if extend else BUDGET
        if extend and not pool_counts(self.folder.parent)["extend"]:
            raise ValueError("Both initial pool targets have already been met")
        history = json.loads(EXCLUSIONS.read_text())
        self.excluded_roots = {r["root_sha256"] for r in history["identities"]}
        self.excluded_streams = {r["exogenous_sha256"] for r in history["identities"]}
        self.stream = named_stream(SEED, "exid_carl_highway_search", repeat)
        files = [
            Path(__file__),
            Path(verify.__code__.co_filename),
            Path(execute.__code__.co_filename),
            Path(Search.__init__.__code__.co_filename),
        ]
        self.protocol = {
            "dataset": "exiD",
            "model": "carl",
            "repetition": repeat,
            "seed": SEED,
            "stream": self.stream,
            "base_decision_sha256": sha256(BASE),
            "base_sha256": CHECKPOINT,
            "initial_roots": 70,
            "budget": BUDGET,
            "conditional_cap": EXTENDED,
            "min_unique_cases": 500,
            "min_collision_cases": 100,
            "exclusions_sha256": sha256(EXCLUSIONS),
            "world_sha256": sha256(WORLD / "world_assets/frozen.json"),
            "tail_flow_sha256": sha256(world_component(WORLD, "normalizing_flow") / "tail_staged_flow.pt"),
            "diffusion_sha256": sha256(world_component(WORLD, "diffusion") / "reference_diffusion.pt"),
            "runtime_sha256": {str(p): sha256(p) for p in files},
        }
        path = self.folder / "protocol.json"
        self.protocol = recorded_protocol(path, self.protocol, dataset="exiD")
        freeze(path, self.protocol)
        obs = Observations("exiD", WORLD)
        self.assets = world_assets(obs)
        self.flow = ScenarioSampler("exiD", WORLD, "tail", device)
        self.refs = ReferenceSampler(obs, device)
        self.policy = CaRLLanelet(device, checkpoint=checkpoint)
        self.cutoff = json.loads((WORLD / "slots/inputs.json").read_text())["threshold"]
        self.rng = np.random.default_rng(self.stream)
        self.state = Search(
            "adaptive",
            np.random.default_rng(named_stream(self.stream, "mutations")),
            self.budget,
        )
        self.counts, self.trials, self.started = Counter(), 0, False
        self.progress = self.folder / "progress.pkl"
        register_cost_balancer()
        if self.progress.is_file():
            with self.progress.open("rb") as source:
                (
                    protocol,
                    self.state,
                    self.rng,
                    self.counts,
                    self.trials,
                    self.started,
                ) = pickle.load(source)
            if protocol != self.protocol or self.state.cost > self.budget:
                raise ValueError("Cannot resume mismatched search state")
            self.state.total = self.budget

    def run_base(self, entry, limit):
        world, decisions = execute(entry, self.assets, self.policy, limit=limit)
        if any(r["fallback"] for r in decisions):
            raise ValueError("Unexpected fallback during frozen CaRL execution")
        self.decisions = decisions
        return world

    def evaluate(self, item, scene, plan):
        latent, root, parent, operator, phase = item
        state, start = self.state, perf_counter()
        remaining = self.budget - state.cost
        if remaining < STEPS:
            raise ValueError("Insufficient budget for background verification")
        row = {
            "root_id": root,
            "operator": operator,
            "phase": phase,
            "eligible": False,
            "qualified": False,
            "score": 0.0,
            "background_steps": 0,
            "ads_steps": 0,
            "witness_steps": 0,
            "site_id": None,
            "reason": "projection",
        }
        shape = None
        if scene is not None:
            encoded = encode_scene(scene)
            key, stream = root_digest(encoded), exogenous_digest(latent.reference)
            meta = {
                "instance_id": content_digest([key, stream, encoded]),
                "root_sha256": key,
                "exogenous_sha256": stream,
                "site_id": scene.graph.spec.site,
                "source": "tail",
                "reference_seed": latent.reference,
            }
            row.update(meta)
            if key in self.excluded_roots or stream in self.excluded_streams:
                row["reason"] = "reserved_for_other_purpose"
            else:
                background = qualify_background(
                    scene, plan, self.assets.speed_limit, control=self.assets.control
                )
                row.update(
                    background_steps=background["physical_steps"],
                    reason="background_rejected",
                )
                room = remaining - row["background_steps"]
                if background["qualified"] and room:
                    entry = meta, scene, plan, None
                    world = self.run_base(entry, min(room, STEPS))
                    row.update(
                        features(meta, world),
                        eligible=True,
                        ads_steps=world.frame,
                        fallback=0,
                        reason="budget_censored" if room < STEPS else "executed",
                    )
                    risk = exposure(world) if safe_background(world) else 0.0
                    row["score"] = min(0.98, risk / max(1.0, risk + 0.1))
                    if (
                        safe_background(world)
                        and world.complete
                        and world.first_violation is None
                    ):
                        state.last_safe = (meta, latent)
                    signature = hashlib.sha256(
                        np.ascontiguousarray(
                            world.trace[: world.frame + 1].round(5)
                        ).tobytes()
                    ).hexdigest()
                    if (
                        safe_background(world)
                        and world.first_violation is not None
                        and signature not in state.outcomes
                    ):
                        found, kind, attempts, spent = verify(
                            entry, self.assets, world, min(2400, room - world.frame)
                        )
                        row.update(attempts=attempts, witness_steps=spent)
                        if found:
                            row.update(
                                qualified=True,
                                outcome_sha256=signature,
                                score=1.0,
                                witness_kind=kind,
                                material=save_case(
                                    self.folder / "cases",
                                    entry,
                                    world,
                                    self.decisions,
                                    found,
                                ),
                            )
                            end = max(
                                1, world.frame if row["collision"] else world.frame + 1
                            )
                            shape = representation(
                                world.trace[:end], world.present[:end].any(axis=0)
                            )
        row["physical_steps"] = (
            row["background_steps"] + row["ads_steps"] + row["witness_steps"]
        )
        row["wall_seconds"] = perf_counter() - start
        state.cost += row["physical_steps"]
        state.register(latent, row, shape, parent=parent, phase=phase)
        return row


    def persist(self):
        part = self.progress.with_suffix(".part")
        with part.open("wb") as file:
            pickle.dump((self.protocol, self.state, self.rng, self.counts, self.trials, self.started),
                        file, protocol=pickle.HIGHEST_PROTOCOL)
        part.replace(self.progress)

    def run(self):
        state = self.state
        while sum(self.counts.values()) < 70:
            topo = self.trials % self.flow.count
            self.trials += 1
            if self.counts[topo] >= 70 // self.flow.count + int(topo < 70 % self.flow.count):
                continue
            latent = draw_prior(topo, self.rng)
            scene, plan = materialize(latent, self.flow, self.refs)
            if scene is None or reference_envelope(scene, plan) <= self.cutoff:
                continue
            row = self.evaluate((latent, content_digest(latent.body()), None, "shared", "progress"), scene, plan)
            if row["eligible"]:
                self.counts[topo] += 1
            self.persist()
        if not self.started:
            state.pool.start(state.scores, state.rng)
            self.started = True
        while state.cost < self.budget:
            left = self.budget - state.cost
            if left < STEPS:
                meta, latent = state.last_safe
                scene, plan = materialize(latent, self.flow, self.refs)
                partial = self.run_base((meta, scene, plan, None), left)
                if partial.frame == 0:
                    raise ValueError("Terminal safe prefix did not reproduce")
                state.cost += partial.frame
                state.rows.append({**meta, "qualified": False, "physical_steps": partial.frame, "ads_steps": partial.frame,
                                   "background_steps": 0, "witness_steps": 0, "reason": "budget_censored_terminal",
                                   "wall_seconds": 0.})
            else:
                item = state.next(self.rng, self.flow.count)
                self.evaluate(item, *materialize(item[0], self.flow, self.refs))
            self.persist()
            if len(state.rows) % 25 == 0:
                print(self.folder.name, state.cost, self.budget, len(state.outcomes), flush=True)
        write_metrics(self.folder, state)
        report = json.loads((self.folder / "report.json").read_text())
        if (report["charged_physical_steps"] != self.budget or sum(report[k] for k in
                ("ads_steps", "witness_steps", "background_steps")) != self.budget):
            raise ValueError("Physical-step ledger mismatch")
        freeze(self.folder / f"report_{self.budget}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeat", type=int, choices=range(3))
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    folder = ROOT / "search" / f"adaptive_{args.repeat}"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        Campaign(args.repeat, args.extend, args.device).run()
