"""Cost-accounted adaptive search for a frozen native inD or exiD Base."""

import argparse
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ads.common.cross_domain_admission import content_digest, exogenous_digest, root_digest
from ads.common.cross_domain_search import (
    draw_prior,
    exposure,
    features,
    materialize,
    Search,
    STEPS,
    write_metrics,
)
from ads.common.cross_domain_search_checkpoint import register_cost_balancer
from ads.common.lanelet_witness import safe_background
from ads.common.native_repair_world import both_witnesses, execute
from ads.common.new_ads_admission import make_adapter, RUNS, world_assets
from ads.common.new_ads_cases import freeze
from ads.common.randomness import named_stream
from ads.search.trajectory_diversity import representation
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import encode_scene, reference_envelope
from hierarchical_world_model.exid_ind.curved_world import qualify_background
from normalizing_flow.exid_ind.curved_conditions import domain_run, Observations
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD, world_component


def recorded_exclusions(dataset):
    root = domain_run(dataset, RUNS[dataset])
    paths = [root / "applicability/val_cohort.json", root / "base_adaptation/train_cohort.json"]
    if (root / "native_base_adaptation/train_cohort.json").exists():
        paths.append(root / "native_base_adaptation/train_cohort.json")
    sources = {str(p.relative_to(root)): sha256(p) for p in paths}
    output = root / ("native_base_adaptation" if len(paths) == 3 else "lqr_tracking_admission") / "recorded_exclusions.json"
    if output.exists():
        data = json.loads(output.read_text())
        if data["source_sha256"] != sources:
            raise ValueError("Recorded exclusion cohorts differ")
        return output
    data = Observations(dataset, domain_run(dataset, MAPPED_EXIT_WORLD))
    records = {}
    for p in paths:
        for r in json.loads(p.read_text())["selected"]:
            if data.split["recordings"][str(r["recording_id"])]["split"] != r["split"] or r["split"] not in ("train", "val"):
                raise ValueError("Invalid recorded selection")
            records[r["instance_id"]] = r
    identities = []
    for identity, r in sorted(records.items(), key=lambda item: (item[1]["recording_id"], item[1]["slot_index"])):
        scene = data.scene(r["recording_id"], r["slot_index"])[0]
        identities.append({"instance_id": identity, "root_sha256": root_digest(encode_scene(scene)),
                           "exogenous_sha256": content_digest(["observed", dataset, identity])})
    freeze(output, {"dataset": dataset, "source_sha256": sources, "identities": identities})
    return output


BUDGET, EXTENDED = 450_000, 600_000


def base_receipt(dataset):
    root = domain_run(dataset, RUNS[dataset])
    for where in ("native_base_adaptation", "lqr_tracking_admission"):
        path = root / where / "base_decision.json"
        if path.exists():
            decision = json.loads(path.read_text())
            if decision["status"] == "base_frozen":
                checkpoint = resolve_artifact_path(decision["frozen_base_path"])
                if sha256(checkpoint) != decision["frozen_base_sha256"]:
                    raise ValueError("Frozen baseline checkpoint differs")
                return path, checkpoint
    raise ValueError(f"{dataset} has no admitted frozen Base")


def save_case(folder, entry, base, choices, witnesses):
    meta, scene, plan, _ = entry
    dest = folder / meta["instance_id"]
    dest.mkdir(parents=True, exist_ok=True)
    arrays = {"reference": plan}
    def store(prefix, world):
        arrays.update({prefix + "_trace": world.trace[:world.frame+1],
                       prefix + "_commands": world.commands[:world.frame],
                       prefix + "_present": world.present[:world.frame+1]})
    store("base", base)
    actions = {"base": choices}
    for name, (start, world, decisions) in witnesses.items():
        actions[name] = decisions
        store(name, world)
    temporary = dest / "traces.part.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(dest / "traces.npz")
    freeze(dest / "case.json", {**meta, "scene": encode_scene(scene), "actions": actions,
                                "intervention_frame": start, "traces_sha256": sha256(dest / "traces.npz")})
    return str(dest)


class Campaign:
    def __init__(self, dataset, repetition, device, budget):
        base, checkpoint = base_receipt(dataset)
        root = domain_run(dataset, RUNS[dataset])
        world = domain_run(dataset, MAPPED_EXIT_WORLD)
        observations = Observations(dataset, world)
        history = world.parent / "policy_repair_native_tracker/repair/historical_exclusions.json"
        exclusions = json.loads(history.read_text())["identities"]
        recorded = recorded_exclusions(dataset)
        exclusions.extend(json.loads(recorded.read_text())["identities"])
        self.excluded_roots = {r["root_sha256"] for r in exclusions}
        self.excluded_streams = {r["exogenous_sha256"] for r in exclusions}
        self.root = root / "search"
        self.folder = self.root / f"adaptive_{repetition}"
        self.cases = self.folder / "cases"
        self.protocol = {"dataset": dataset, "repetition": repetition, "seed": SEED, "base_decision_sha256": sha256(base),
                         "base_sha256": sha256(checkpoint), "historical_exclusions_sha256": sha256(history),
                         "recorded_exclusions_sha256": sha256(recorded),
                         "initial_roots": 70, "budget": BUDGET, "conditional_cap": EXTENDED, "dual_case_target": 500,
                         "same_reached_prefix": True, "world_sha256": sha256(world / "world_assets/frozen.json"),
                         "tail_flow_sha256": sha256(world_component(world, "normalizing_flow") / "tail_staged_flow.pt"),
                         "diffusion_sha256": sha256(world_component(world, "diffusion") / "reference_diffusion.pt"),
                         "runtime_sha256": {p.name: sha256(p) for p in (Path(__file__),
                                              Path(__file__).with_name("native_repair_world.py"))}}
        freeze(self.folder / "protocol.json", self.protocol)
        self.assets = world_assets(observations)
        self.adapter = make_adapter(dataset, device, checkpoint=checkpoint)
        self.flow = ScenarioSampler(dataset, world, "tail", device)
        self.refs = ReferenceSampler(observations, device)
        self.cutoff = json.loads((world / "slots/inputs.json").read_text())["threshold"]
        stream = named_stream(SEED, "native_repair_search_v4", dataset, repetition)
        self.rng = np.random.default_rng(stream)
        self.state = Search("adaptive", np.random.default_rng(named_stream(stream, "mutations")), budget)
        self.counts = Counter()
        self.trials = 0
        self.started = False
        self.budget = budget
        self.progress = self.folder / "progress.pkl"
        register_cost_balancer()
        if self.progress.exists():
            with self.progress.open("rb") as file:
                key, self.state, self.rng, self.counts, self.trials, self.started = pickle.load(file)
            if key != self.protocol or self.state.cost > budget:
                raise ValueError("Incompatible search continuation")
            self.state.total = budget

    def persist(self):
        path = self.progress.with_suffix(".part")
        with path.open("wb") as file:
            pickle.dump((self.protocol, self.state, self.rng, self.counts, self.trials, self.started), file,
                        protocol=pickle.HIGHEST_PROTOCOL)
        path.replace(self.progress)

    def evaluate(self, item, scene, plan):
        latent, root, parent, operator, phase = item
        state, start = self.state, perf_counter()
        row = dict(root_id=root, operator=operator, phase=phase, eligible=False, qualified=False, score=0.,
                   background_steps=0, ads_steps=0, witness_steps=0, site_id=None, reason="projection")
        shape = None
        if scene is not None:
            payload = encode_scene(scene)
            key, stream = root_digest(payload), exogenous_digest(latent.reference)
            meta = dict(instance_id=content_digest([key, stream, payload]), root_sha256=key, exogenous_sha256=stream,
                        site_id=scene.graph.spec.site, source="tail", reference_seed=latent.reference)
            row.update(meta)
            if key in self.excluded_roots or stream in self.excluded_streams:
                row["reason"] = "reserved_for_other_purpose"
            else:
                background = qualify_background(scene, plan, self.assets.speed_limit, control=self.assets.control)
                row.update(background_steps=background["physical_steps"], reason="background_rejected")
                room = state.total - state.cost - row["background_steps"]
                if background["qualified"] and room:
                    entry = meta, scene, plan, None
                    world, choices = execute(entry, self.assets, self.adapter, limit=min(room, STEPS))
                    fallback = sum(bool(r["fallback"]) for r in choices)
                    row.update(features(meta, world), eligible=True, ads_steps=world.frame, fallback=fallback,
                               reason="budget_censored" if room < STEPS else "executed")
                    risk = exposure(world) if safe_background(world) else 0.
                    row["score"] = min(.98, risk / max(1., risk + .1))
                    if safe_background(world) and world.complete and world.first_violation is None:
                        state.last_safe = (meta, latent)
                    raw = np.ascontiguousarray(world.trace[:world.frame+1].round(5))
                    identity = hashlib.sha256(raw.tobytes()).hexdigest()
                    if safe_background(world) and world.first_violation is not None and not fallback and identity not in state.outcomes:
                        found, attempts, spent = both_witnesses(entry, self.assets, self.adapter, world,
                                                               min(2400, room - world.frame))
                        row.update(attempts=attempts, witness_steps=spent)
                        if found:
                            row.update(qualified=True, outcome_sha256=identity, score=1.,
                                       material=save_case(self.cases, entry, world, choices, found))
                            end = max(1, world.frame if row["collision"] else world.frame + 1)
                            shape = representation(world.trace[:end], world.present[:end].any(axis=0))
        row["physical_steps"] = row["background_steps"] + row["ads_steps"] + row["witness_steps"]
        row["wall_seconds"] = perf_counter() - start
        state.cost += row["physical_steps"]
        state.register(latent, row, shape, parent=parent, phase=phase)
        return row

    def run(self):
        state, flow = self.state, self.flow
        while sum(self.counts.values()) < 70:
            topology = self.trials % flow.count
            self.trials += 1
            if self.counts[topology] >= 70 // flow.count + int(topology < 70 % flow.count):
                continue
            latent = draw_prior(topology, self.rng)
            scene, plan = materialize(latent, flow, self.refs)
            if scene is None or reference_envelope(scene, plan) <= self.cutoff:
                continue
            row = self.evaluate((latent, content_digest(latent.body()), None, "shared", "progress"), scene, plan)
            if row["eligible"]:
                self.counts[topology] += 1
            self.persist()
        if not self.started:
            state.pool.start(state.scores, state.rng)
            self.started = True
        while state.cost < self.budget:
            if self.budget - state.cost < STEPS:
                meta, latent = state.last_safe
                scene, plan = materialize(latent, flow, self.refs)
                world, _ = execute((meta, scene, plan, None), self.assets, self.adapter, limit=self.budget-state.cost)
                if world.frame == 0:
                    raise ValueError("Terminal safe prefix did not reproduce")
                state.cost += world.frame
                state.rows.append({**meta, "physical_steps": world.frame, "ads_steps": world.frame,
                                   "qualified": False, "reason": "budget_censored_terminal", "wall_seconds": 0.,
                                   "background_steps": 0, "witness_steps": 0})
            else:
                item = state.next(self.rng, flow.count)
                self.evaluate(item, *materialize(item[0], flow, self.refs))
            self.persist()
            if len(state.rows) % 25 == 0:
                print(self.folder.name, state.cost, self.budget, len(state.outcomes), flush=True)
        write_metrics(self.folder, state)
        # Save the base-budget metrics before resuming the same root population.
        freeze(self.folder / f"report_{self.budget}.json", json.loads((self.folder / "report.json").read_text()))


def extension_needed(root):
    ids = set()
    for repeat in range(3):
        folder = root / f"adaptive_{repeat}"
        baseline = json.loads((folder / f"report_{BUDGET}.json").read_text())
        if baseline["charged_physical_steps"] != BUDGET:
            raise ValueError("Incomplete preregistered budget")
        table = pd.read_csv(folder / "outcomes.csv")
        ids.update(table.loc[table.qualified & (table.physical_steps.cumsum() <= BUDGET), "outcome_sha256"].dropna())
    return len(ids) < 500


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RUNS)
    parser.add_argument("repetition", type=int, choices=range(3))
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = domain_run(args.dataset, RUNS[args.dataset]) / "search"
    if args.extend and not extension_needed(root):
        raise ValueError("Base budget already supplied the target pool")
    Campaign(args.dataset, args.repetition, args.device, EXTENDED if args.extend else BUDGET).run()
