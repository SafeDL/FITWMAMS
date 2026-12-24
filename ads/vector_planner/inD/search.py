"""Run one of the six frozen-Base inD physical-budget search arms."""

import argparse
import hashlib
import pickle
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ads.common.cross_domain_admission import (
    atomic_json,
    content_digest,
    exogenous_digest,
    locked,
    root_digest,
)
from ads.common.cross_domain_search import (
    ARMS,
    STEPS,
    Search,
    draw_prior,
    exposure,
    features,
    materialize,
    write_metrics,
)
from ads.common.cross_domain_search_checkpoint import register_cost_balancer
from ads.common.lanelet_planner import DECISION_FRAMES
from ads.common.lanelet_witness import (
    Response,
    execute,
    safe_background,
    validate_duplicate,
    verified_world,
)
from ads.common.native_base_search import BUDGET, save_case
from ads.common.new_ads_admission import world_assets
from ads.common.randomness import named_stream
from ads.failure_search.trajectory_diversity import representation
from ads.flow_planner.rounD.gate_a_adapters import NativeTracker
from ads.vector_planner.inD import data, isolation, model, witnesses
from ads.vector_planner.inD.world import rollout
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    reference_envelope,
)
from hierarchical_world_model.exid_ind.curved_world import qualify_background
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import (
    PROJECT_ROOT,
    recorded_protocol,
    relocated_source_digest,
    resolve_artifact_path,
)
from tools.dataset_paths import world_component

ROOT = data.RUN / "search"
BASE = data.RUN / "base_admission/base_decision.json"
INITIAL_ROOTS = 70
WITNESS_CAP = 2400
GEOMETRY_ACCEL = (0., -.5, .5, -1.4, -3.)


def frozen_base():
    decision = data.read(BASE)
    if decision["status"] != "base_frozen" or decision["model"] != "vector_planner":
        raise ValueError("VectorPlanner Base has not passed admission")
    registration = BASE.with_name("preregistration.json")
    val = BASE.parent / "revalidation/admission.json"
    weights = resolve_artifact_path(decision["frozen_base_path"])
    protocol = data.read(registration)
    checks = {
        "frozen_base_sha256": weights, "candidate_sha256": weights,
        "protocol_sha256": registration, "admission_sha256": val,
    }
    if (any(sha256(path) != decision[key] for key, path in checks.items())
            or protocol["seed"] != SEED or protocol["shared_inference_shield"] or not data.read(val)["passed"]
            or protocol["world_sha256"] != sha256(data.WORLD / "world_assets/frozen.json")
            or any(sha256(resolve_artifact_path(path, base=PROJECT_ROOT)) != relocated_source_digest(path, digest, dataset="inD") for path, digest in protocol["sources"].items())):
        raise ValueError("Frozen VectorPlanner admission assets differ")
    return weights


def geometry_witness(entry, assets, failed, budget, *, frames=None):
    """Recenter along the surveyed route from an actually reached safe decision frame."""
    spent, attempts = 0, []
    if frames is None:
        frames = dict.fromkeys(max(0, failed.first_violation - gap) // DECISION_FRAMES * DECISION_FRAMES
                               for gap in (15, 40, 70))
    for frame in frames:
        prefix = failed.commands[:frame, 0]
        for accel in GEOMETRY_ACCEL:
            if budget - spent < 2 * STEPS:
                return {}, None, attempts, spent
            response = Response("geometry", accel)
            first, _ = execute(entry, assets, NativeTracker, prefix, response)
            spent += first.frame
            safe = bool(verified_world(first))
            row = dict(start=frame, family=response.kind, preferred=accel, offset=0.,
                       steps=first.frame, replay_steps=0, safe=safe)
            attempts.append(row)
            if safe:
                replay, _ = execute(entry, assets, NativeTracker, prefix, response)
                spent += replay.frame
                row["replay_steps"] = replay.frame
                validate_duplicate(failed, frame, first, replay)
                if (not verified_world(replay) or not np.array_equal(failed.commands[:frame], replay.commands[:frame])
                        or replay.frame - frame < DECISION_FRAMES):
                    raise ValueError("Geometry witness failed the physical prefix or executed-horizon check")
                actions = [dict(frame=frame, kind=response.kind, preferred=accel, offset=0.)]
                return {response.kind: (frame, replay, actions)}, "geometry_verified", attempts, spent
    return {}, None, attempts, spent


class Campaign:
    def __init__(self, arm, repeat, device):
        weights = frozen_base()
        self.folder = ROOT / f"{arm}_{repeat}"
        registry = data.read(isolation.REGISTRY)
        self.excluded = isolation.identity_sets(registry["identities"])
        self.seed = named_stream(SEED, "inD_vector_planner_search", repeat)
        self.protocol = dict(
            dataset="inD", model="vector_planner", method=arm, repetition=repeat, seed=SEED,
            pair_seed=self.seed, device=device, budget=BUDGET, initial_roots=INITIAL_ROOTS,
            witness_step_cap=WITNESS_CAP, geometry_accelerations=list(GEOMETRY_ACCEL),
            base_decision_sha256=sha256(BASE), base_sha256=sha256(weights),
            exclusions_sha256=sha256(isolation.REGISTRY), shared_inference_shield=False,
            world_sha256=sha256(data.WORLD / "world_assets/frozen.json"),
            flow_sha256=sha256(world_component(data.WORLD, "normalizing_flow") / "tail_staged_flow.pt"),
            diffusion_sha256=sha256(world_component(data.WORLD, "diffusion") / "reference_diffusion.pt"),
            runtime_sha256={str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in map(Path, (
                __file__, witnesses.__file__, isolation.__file__, rollout.__code__.co_filename,
                execute.__code__.co_filename, Search.__init__.__code__.co_filename))},
        )
        path = self.folder / "protocol.json"
        self.protocol = recorded_protocol(path, self.protocol, dataset="inD")
        atomic_json(path, self.protocol)
        obs = data.Observations("inD", data.WORLD)
        self.assets = world_assets(obs)
        self.policy = model.VectorPolicy(device, weights)
        self.flow = ScenarioSampler("inD", data.WORLD, "tail", device)
        self.refs = ReferenceSampler(obs, device)
        self.cutoff = data.read(data.WORLD / "slots/inputs.json")["threshold"]
        self.common = np.random.default_rng(named_stream(self.seed, "shared"))
        self.prior = np.random.default_rng(named_stream(self.seed, "fresh"))
        self.state = Search(arm, np.random.default_rng(named_stream(self.seed, "mutations")), BUDGET)
        self.counts, self.trials, self.started = Counter(), 0, False
        self.progress = self.folder / "progress.pkl"
        if self.progress.is_file():
            with self.progress.open("rb") as stream:
                protocol, self.state, self.common, self.prior, self.counts, self.trials, self.started = pickle.load(stream)
            if protocol != self.protocol or self.state.total != BUDGET or not 0 <= self.state.cost <= BUDGET:
                raise ValueError("Cannot resume with a different search protocol or budget")

    def persist(self):
        part = self.progress.with_suffix(".part")
        with part.open("wb") as stream:
            pickle.dump((self.protocol, self.state, self.common, self.prior, self.counts, self.trials, self.started),
                        stream, protocol=pickle.HIGHEST_PROTOCOL)
        part.replace(self.progress)

    def run_base(self, entry, limit):
        return rollout([entry], self.assets, self.policy, limits=[limit])[0]

    def evaluate(self, item, scene, plan, reference_risk=None):
        latent, root, parent, operator, phase = item
        state, start = self.state, perf_counter()
        row = dict(root_id=root, operator=operator, phase=phase, eligible=False, qualified=False, score=0.,
                   site_id=None, background_steps=0, ads_steps=0, witness_steps=0, reason="projection")
        shape = None
        if scene is not None:
            encoded = encode_scene(scene)
            key, stream = root_digest(encoded), exogenous_digest(latent.reference)
            meta = dict(instance_id=content_digest([key, stream, encoded]), root_sha256=key, exogenous_sha256=stream,
                        site_id=scene.graph.spec.site, source="tail", reference_seed=latent.reference)
            row.update(meta)
            if key in self.excluded[0] or stream in self.excluded[1]:
                row["reason"] = "historically_reserved"
            else:
                risk = reference_risk if reference_risk is not None else reference_envelope(scene, plan)
                background = qualify_background(scene, plan, self.assets.speed_limit, control=self.assets.control)
                row.update(background_steps=background["physical_steps"], reason="background_rejected", reference_risk=risk)
                room = BUDGET - state.cost - row["background_steps"]
                if background["qualified"] and room:
                    entry = meta, scene, plan, None
                    world = self.run_base(entry, min(room, STEPS))
                    row.update(features(meta, world), eligible=True, ads_steps=world.frame, fallback=0,
                               reason="budget_censored" if room < STEPS and world.first_violation is None else "executed")
                    if safe_background(world):
                        risk = exposure(world)
                        row["score"] = min(.98, risk / max(1., risk + .1))
                        if world.complete and world.first_violation is None:
                            state.last_safe = (meta, latent)
                        if world.first_violation is not None:
                            trace = np.ascontiguousarray(world.trace[:world.frame + 1].round(5))
                            signature = hashlib.sha256(trace.tobytes()).hexdigest()
                            if signature not in state.outcomes:
                                qualify = witnesses.find if row["collision"] else geometry_witness
                                found, kind, attempts, spent = qualify(entry, self.assets, world, min(WITNESS_CAP, room - world.frame))
                                row.update(attempts=attempts, witness_steps=spent)
                                if found:
                                    row.update(qualified=True, outcome_sha256=signature, score=1., witness_kind=kind,
                                               directions=";".join(found), material=save_case(self.folder / "cases", entry, world, [], found))
                                    stop = max(1, world.frame if row["collision"] else world.frame + 1)
                                    shape = representation(world.trace[:stop], world.present[:stop].any(axis=0))
        row["physical_steps"] = sum(row[key] for key in ("background_steps", "ads_steps", "witness_steps"))
        row["wall_seconds"] = perf_counter() - start
        state.cost += row["physical_steps"]
        if state.cost > BUDGET:
            raise ValueError("Search exceeded its physical-step allowance")
        state.register(latent, row, shape, parent=parent, phase=phase)
        return row

    def initial_prefix(self):
        while sum(self.counts.values()) < INITIAL_ROOTS:
            topology = self.trials % self.flow.count
            self.trials += 1
            if self.trials > 10000 or BUDGET - self.state.cost < STEPS:
                raise ValueError("Unable to execute the registered shared initial roots")
            if self.counts[topology] >= INITIAL_ROOTS // self.flow.count + int(topology < INITIAL_ROOTS % self.flow.count):
                continue
            latent = draw_prior(topology, self.common)
            scene, plan = materialize(latent, self.flow, self.refs)
            if scene is None:
                continue
            risk = reference_envelope(scene, plan)
            if risk <= self.cutoff:
                continue
            item = latent, content_digest(latent.body()), None, "shared", "progress"
            if self.evaluate(item, scene, plan, risk)["eligible"]:
                self.counts[topology] += 1
            self.persist()
        self.state.pool.start(self.state.scores, self.state.rng)
        self.started = True
        self.persist()
        print(f"{self.folder.name}: {INITIAL_ROOTS} shared roots at {self.state.cost:,} steps", flush=True)

    def run(self):
        state = self.state
        report = self.folder / f"report_{BUDGET}.json"
        if not self.started:
            self.initial_prefix()
        while state.cost < BUDGET:
            left = BUDGET - state.cost
            if left < STEPS:
                meta, latent = state.last_safe
                scene, plan = materialize(latent, self.flow, self.refs)
                world = self.run_base((meta, scene, plan, None), left)
                if world.frame != left or world.first_violation is not None or not safe_background(world):
                    raise ValueError("Previously safe terminal budget prefix did not reproduce")
                state.cost += world.frame
                state.rows.append(dict(meta, physical_steps=world.frame, ads_steps=world.frame, qualified=False,
                                       eligible=False, fallback=0, reason="budget_censored_terminal", wall_seconds=0.,
                                       background_steps=0, witness_steps=0))
            else:
                item = state.next(self.prior, self.flow.count)
                self.evaluate(item, *materialize(item[0], self.flow, self.refs))
            self.persist()
            if len(state.rows) % 25 == 0:
                print(f"{self.folder.name}: {state.cost:,}/{BUDGET:,} steps, {len(state.outcomes)} verified", flush=True)
        write_metrics(self.folder, state)
        temporary_report = self.folder / "report.json"
        summary = data.read(temporary_report)
        if (summary["charged_physical_steps"] != BUDGET or
                sum(summary[key] for key in ("ads_steps", "background_steps", "witness_steps")) != BUDGET):
            raise ValueError("Physical-step ledger did not close")
        atomic_json(report, summary)
        temporary_report.unlink()
        self.progress.unlink()
        print(f"{self.folder.name}: {BUDGET:,} steps, {len(state.outcomes)} verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("repeat", type=int, choices=range(3))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    register_cost_balancer()
    with locked(ROOT / f".{args.arm}_{args.repeat}.lock"):
        folder = ROOT / f"{args.arm}_{args.repeat}"
        report = folder / f"report_{BUDGET}.json"
        if report.is_file():
            summary = data.read(report)
            if summary["charged_physical_steps"] != BUDGET or not (folder / "outcomes.csv").is_file():
                raise ValueError("Invalid completed search")
            transient = folder / "report.json"
            if transient.is_file() and data.read(transient) == summary:
                transient.unlink()
            (folder / "progress.pkl").unlink(missing_ok=True)
            return
        Campaign(args.arm, args.repeat, args.device).run()


if __name__ == "__main__":
    main()
