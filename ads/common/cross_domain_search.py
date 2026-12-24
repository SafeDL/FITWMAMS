"""Paired physical-budget search using the established risk-subset kernels."""

import argparse
import hashlib
import json
import pickle
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ads.common import policy_directory
from ads.common.cross_domain_admission import (
    content_digest,
    exogenous_digest,
    root_digest,
)
from ads.common.cross_domain_gate_a import assess_world
from ads.common.lanelet_planner import (
    native_observation,
    published_policy,
    rollout,
    seed_history,
)
from ads.common.lanelet_witness import execution_labels, safe_background, solve
from ads.common.randomness import named_stream
from ads.common.reporting import write_json
from ads.failure_search.paired_subset import RiskSubsetPopulation
from ads.failure_search.terminal_operator_allocation import OperatorAllocation
from ads.failure_search.trajectory_diversity import (
    RADII_M,
    cover_order,
    distance,
    representation,
)
from ads.flow_planner.rounD.search_allocation import CostBalancedRoots
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    qualify_background,
    reference_envelope,
    supports_generated_ego,
)
from hierarchical_world_model.exid_ind.curved_world import Control
from normalizing_flow.exid_ind.curved_conditions import (
    C0_DIM,
    K_DIM,
    Observations,
    domain_run,
)
from normalizing_flow.exid_ind.curved_flow import ScenarioSampler
from process_dataset.exid_ind.curved_slots import FRAMES, SLOTS
from process_dataset.shared.multi_topology_evt import envelope_score
from process_dataset.shared.recording_split import SEED, sha256
from process_dataset.shared.safety_envelope_risk import oriented_pair_intrusion
from tools.dataset_paths import (
    MAPPED_EXIT_WORLD,
    NATIVE_TRACKER_REPAIR,
    world_component,
)

STEPS = FRAMES - 1
OPERATORS = ("structure", "initial", "knots", "reference")
ARMS = ("uniform", "adaptive")
BUDGETS = {"exiD": (350000, 450000), "inD": (300000, 450000)}


@dataclass(frozen=True)
class Latent:
    topology: int
    structure: np.ndarray
    dimensions: np.ndarray
    initial: np.ndarray
    knots: np.ndarray
    reference: int

    def body(self):
        return {"topology": self.topology, "reference": self.reference, **{name: getattr(self, name).tolist() for name in (
            "structure", "dimensions", "initial", "knots")}}


def draw_prior(topo, rng):
    return Latent(int(topo), rng.random((SLOTS, 4), dtype=np.float32), rng.random(SLOTS, dtype=np.float32),
                  rng.standard_normal(SLOTS * C0_DIM, dtype=np.float32), rng.standard_normal(SLOTS * K_DIM, dtype=np.float32),
                  int(rng.integers(0, 2**63 - 1)))


def mutate(base, operator, rng):
    fresh = draw_prior(base.topology, rng)
    if operator == "joint":
        selected = OPERATORS
    else:
        selected = (operator,)
    result = {}
    for key in selected:
        if key == "structure":
            result.update(structure=fresh.structure, dimensions=fresh.dimensions)
        elif key == "reference":
            result["reference"] = fresh.reference
        else:
            result[key] = np.sqrt(1 - .35**2) * getattr(base, key) + .35 * getattr(fresh, key)
    return replace(base, **result)


def materialize(latent, flow, reference):
    (_, scene), = flow.decode(latent.topology, latent.structure[None], latent.dimensions[None], latent.initial[None], latent.knots[None])
    if not supports_generated_ego(scene) or len(scene.route_keys) < 2:
        return None, None
    sampled, = reference.draw([scene], [latent.reference])
    return scene, sampled


def exposure(world):
    n = world.frame + 1
    traces = []
    from hierarchical_world_model.exid_ind.curved_world import tangent
    trace = world.trace[:n]
    state = np.concatenate((trace[..., :3], trace[..., 3, None] * tangent(trace[..., 2])), axis=-1)
    for slot in range(1, world.count):
        mask = world.present[:n, 0] & world.present[:n, slot]
        if mask.any():
            values = np.zeros(n, np.float32)
            values[mask] = oriented_pair_intrusion(state[mask, 0], world.size[0], state[mask, slot], world.size[slot])
            traces.append(values)
    return envelope_score(np.stack(traces)) if traces else 0.


def save_labels(path, labels):
    names = labels[0]["observation"]["features"]
    payload = {f"feature_{key}": np.stack([r["observation"]["features"][key] for r in labels]) for key in names}
    commands = np.full((len(labels), 15, 2), np.nan, np.float32)
    for i, sample in enumerate(labels):
        commands[i, :len(sample["commands"])] = sample["commands"]
    np.savez_compressed(path, **payload, targets=np.stack([r["target"] for r in labels]),
                        valid=np.stack([r["valid"] for r in labels]), commands=commands,
                        frames=np.asarray([r["frame"] for r in labels]), native_plans=np.stack([r["native_plan"] for r in labels]),
                        speed=np.asarray([r["states"][0, 3] for r in labels]), steering=np.asarray([r["states"][0, 5] for r in labels]))


def save_case(folder, entry, official, result):
    directory = folder / entry[0]["instance_id"]
    directory.mkdir(exist_ok=True)
    metadata, scene, reference, _ = entry
    path = directory / "initial.json"
    path.write_text(json.dumps({**metadata, "scene": encode_scene(scene), "start": result["start"], "witness_family": result["family"]},
                               separators=(",", ":")) + "\n")
    verified = result["world"]
    np.savez_compressed(directory / "rollouts.npz", reference=reference, official_trace=official.trace[:official.frame + 1],
                        official_present=official.present[:official.frame + 1], official_commands=official.commands[:official.frame],
                        repaired_trace=verified.trace, repaired_present=verified.present, repaired_commands=verified.commands)
    labels = result["labels"]
    if labels and labels[0]["frame"] > 0:
        from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
        initial = CurvedWorld(scene, reference, verified.assets)
        observation = native_observation(initial, seed_history(scene))
        labels = execution_labels(verified, [(0, observation, None)]) + labels
    if labels:
        save_labels(directory / "labels.npz", labels)
    return directory


class Search:
    def __init__(self, method, rng, total):
        self.method, self.rng, self.total, self.cost = method, rng, total, 0
        self.adaptive = method == "adaptive"
        self.pool = CostBalancedRoots() if self.adaptive else RiskSubsetPopulation(.2)
        if self.adaptive:
            self.pool.exploration_slots = 4
        self.alloc = OperatorAllocation(OPERATORS, reference_cost_s=STEPS * .04)
        self.latents, self.rows, self.scores = [], [], []
        self.root_cells, self.outcomes = Counter(), set()
        self.shapes = []
        self.last_safe = None

    def register(self, latent, row, shape, *, parent, phase):
        identity = len(self.latents)
        self.latents.append((row["root_id"], latent))
        self.rows.append(row)
        self.scores.append(row["score"])
        credit = 0.
        if self.adaptive:
            root = row["root_id"]
            self.pool.register_context(identity, root, row["score"])
            self.pool.account(root, row["physical_steps"], row["qualified"])
            if row.get("eligible") and not row.get("violation") and row["ads_steps"] == STEPS and row.get("world_valid_prefix"):
                self.pool.safe_status.add(identity)
        if row["qualified"]:
            signature = row["outcome_sha256"]
            if signature in self.outcomes:
                raise ValueError("Duplicate witnessed behavior")
            self.outcomes.add(signature)
            if self.adaptive:
                self.pool.register(identity, signature)
            nearest = min((distance(shape, comparison) for comparison in self.shapes), default=np.inf)
            self.shapes.append(shape)
            cell = (row["root_id"], row["site_id"], row.get("collision_sector", "none"), row.get("maneuver", "unknown"))
            previous = self.root_cells[cell]
            self.root_cells[cell] += 1
            credit = (.5 + 1.5 * float(np.mean(np.asarray(RADII_M) < nearest))) / (1. + np.log1p(previous / 32))
        self.pool.observe(identity if row.get("eligible") else None, chain=parent is not None, scores=self.scores, rng=self.rng)
        if self.adaptive and parent is not None:
            self.alloc.record(phase, row["operator"], utility=credit, complete_cost_s=max(.04, .04 * row["physical_steps"]))

    def next(self, prior, topology_count):
        parent = self.pool.parent() if self.rng.random() >= .25 else None
        phase = "terminal" if self.adaptive and self.pool.terminal else "progress"
        if parent is None:
            latent = draw_prior(prior.integers(topology_count), prior)
            return latent, content_digest(latent.body()), parent, "fresh", phase
        root, old = self.latents[parent]
        weights = self.alloc.probabilities(phase) if self.adaptive else dict.fromkeys((*OPERATORS, "joint"), .2)
        operator = self.rng.choice(list(weights), p=list(weights.values())).item()
        return mutate(old, operator, self.rng), root, parent, operator, phase


def features(meta, world):
    first, second = (int(world.scene.paths[0].lane(x)) for x in (world.references[0, 0, 4], world.references[0, -1, 4]))
    lane = world.scene.graph.lanes[first]
    turn = world.scene.paths[0].heading[-1] - world.scene.paths[0].heading[0]
    return dict(assess_world(meta, world), maneuver=lane.role if lane.role != "through" else
                ("turn" if abs(turn) > .65 else "lane_transition" if first != second else "following_or_cruise"))


def evaluate(state, item, flow, references, assets, policy, tracker, folder, repetition):
    latent, root, parent, operator, phase = item
    before = state.cost
    start = perf_counter()
    scene, plan = materialize(latent, flow, references)
    row = {"root_id": root, "operator": operator, "phase": phase, "eligible": False, "qualified": False, "score": 0.,
           "site_id": None, "background_steps": 0, "ads_steps": 0, "witness_steps": 0,
           "reason": "C0_projection_or_context", "latent": latent.body()}
    shape = None
    if scene is not None:
        payload = encode_scene(scene)
        meta = {"root_id": root, "root_sha256": root_digest(payload), "exogenous_sha256": exogenous_digest(latent.reference),
                "instance_id": content_digest([payload, latent.reference, repetition]), "policy_random_id": root,
                "source": "tail", "site_id": scene.graph.spec.site, "eligible": True}
        row.update({key: value for key, value in meta.items() if key != "eligible"})
        if state.total - state.cost >= STEPS:
            qualification = qualify_background(scene, plan, assets.speed_limit, control=assets.control)
            state.cost += qualification["physical_steps"]
            row["background_steps"] = qualification["physical_steps"]
            if qualification["qualified"]:
                room = min(STEPS, state.total - state.cost)
                entry = (meta, scene, plan, None)
                (world,) = rollout([entry], assets, policy, tracker, seed=named_stream(SEED, "domain_search", repetition),
                                   mode="development", limits=[room])
                state.cost += world.frame
                row.update(features(meta, world), ads_steps=world.frame, reason="budget_censored" if room < STEPS else "executed")
                risk = exposure(world) if safe_background(world) else 0.
                row["score"] = min(.98, risk / max(1., risk + .10))
                if world.complete and world.first_violation is None and safe_background(world):
                    state.last_safe = (meta, latent)
                raw = np.ascontiguousarray(np.round(world.trace[:world.frame + 1], 5)).tobytes()
                key = hashlib.sha256(raw).hexdigest()
                if world.first_violation is not None and safe_background(world) and key not in state.outcomes:
                    family = "clear" if row["collision_sector"] == "rear" else "yield"
                    available = min(1100, state.total - state.cost)
                    result = solve(entry, assets, tracker, world, available, first_family=family)
                    state.cost += result["physical_steps"]
                    row["witness_steps"] = result["physical_steps"]
                    row["qualified"] = result["qualified"]
                    if result["qualified"] and result["labels"]:
                        row.update(outcome_sha256=key, witness_family=result["family"], score=1.,
                                   material=str(save_case(folder, entry, world, result)))
                        if scene.graph.spec.revised_geometry:
                            row["repair_bucket"] = "offroad" if row["offroad"] and not row["collision"] else result["family"]
                        stop = max(1, world.frame if row["collision"] else world.frame + 1)
                        shape = representation(world.trace[:stop], world.present[:stop].any(axis=0))
                    else:
                        row["qualified"] = False
            else:
                row["reason"] = "no_ads_background_failure"
    row["physical_steps"] = state.cost - before
    row["wall_seconds"] = perf_counter() - start
    state.register(latent, row, shape, parent=parent, phase=phase)


def write_metrics(folder, state):
    records = pd.DataFrame(state.rows)
    records.to_csv(folder / "outcomes.csv", index=False)
    qualified = records.loc[records.qualified]
    counts = qualified.root_id.value_counts()
    pairwise = np.zeros((len(state.shapes), len(state.shapes)))
    for i, left in enumerate(state.shapes):
        for j, right in enumerate(state.shapes[:i]):
            pairwise[i, j] = pairwise[j, i] = distance(left, right)
    if len(qualified):
        _, radii = cover_order(pairwise, qualified.outcome_sha256.tolist())
    else:
        radii = []
    result = {"budget": state.total, "charged_physical_steps": int(records.physical_steps.sum()),
              "ads_steps": int(records.ads_steps.sum()), "witness_steps": int(records.witness_steps.sum()),
              "background_steps": int(records.background_steps.sum()), "wall_seconds": float(records.wall_seconds.sum()),
              "qualified_failures": len(qualified), "distinct_roots": len(counts), "maximum_root_share":
              float(counts.max() / len(qualified)) if len(qualified) else 0.,
              "site_coverage": qualified.groupby("site_id").size().to_dict(),
              "coverage": {str(r): int(np.sum(np.asarray(radii) > r)) for r in RADII_M}}
    if "repair_bucket" in qualified:
        result["qualified_by_repair_bucket"] = qualified.repair_bucket.value_counts().to_dict()
    write_json(folder / "report.json", result)


def save_progress(path, protocol, search, common, prior, trials, counts, started):
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        pickle.dump((protocol, search, common, prior, trials, counts, started), stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def run(dataset, run, arm, repetition, budget, device, flow_run):
    assets_path = run / "world_assets"
    policy_run = policy_directory(run)
    deployment = policy_run / "gate_a/deployment.json"
    witness = policy_run / "witness_gate/stage_3_1_gate.json"
    state = json.loads(deployment.read_text())
    if state["status"] != "pass" or json.loads(witness.read_text())["status"] != "pass":
        raise ValueError("Search waits for official deployment and both-direction witness admission")
    freeze = assets_path / "frozen.json"
    world_digest = sha256(freeze)
    if world_digest != state["world_sha256"]:
        raise ValueError("Gate A deployment does not match the search world")
    protocol = {"budget": budget, "arm": arm, "repetition": repetition, "world_sha256": world_digest,
                "witness_sha256": sha256(witness), "root_share": 70, "seed": SEED,
                "sampler_sha256": sha256(world_component(flow_run, "normalizing_flow") / "tail_staged_flow.pt")}
    folder = policy_run / "search" / f"{arm}_{repetition}"
    protocol_path = folder / "protocol.json"
    progress = folder / "progress.pkl"
    report = folder / "report.json"
    if report.is_file():
        recorded = json.loads(protocol_path.read_text())
        if (any(recorded.get(key) != value for key, value in protocol.items())
                or json.loads(report.read_text())["charged_physical_steps"] != budget
                or not (folder / "outcomes.csv").is_file()):
            raise ValueError(f"Completed search evidence does not match the requested inputs at {folder}")
        progress.unlink(missing_ok=True)
        return
    receipt = json.loads((assets_path / "causal_response_frozen.json").read_text())
    assets = load_train_assets(run, receipt["thresholds"], Control(**receipt["control"]))
    folder.mkdir(parents=True, exist_ok=True)
    flow = ScenarioSampler(dataset, flow_run, "tail", device)
    refs = ReferenceSampler(Observations(dataset, run), device)
    policy, tracker, evidence = published_policy(state["algorithm"], device,
                                                native_lqr=state.get("tracker") == "NativeTracker")
    protocol.update(official_release=evidence, source_sha256=sha256(Path(__file__)))
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing matched search arm uses a different protocol")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    if progress.is_file():
        with progress.open("rb") as stream:
            prior_protocol, search, common, prior, trials, counts, started = pickle.load(stream)
        if prior_protocol != protocol:
            raise ValueError("Search continuation state has a different provenance")
    else:
        search = Search(arm, np.random.default_rng(named_stream(SEED, "mutation", repetition)), budget)
        prior = np.random.default_rng(named_stream(SEED, "fresh", repetition))
        common = np.random.default_rng(named_stream(SEED, "shared", repetition))
        trials, counts, started = 0, Counter(), False
    selected = sum(counts.values())
    threshold = json.loads((flow_run / "slots/inputs.json").read_text())["threshold"]
    while selected < 70:
        topology = trials % flow.count
        latent = draw_prior(topology, common)
        scene, ref = materialize(latent, flow, refs)
        trials += 1
        if trials > 3500:
            raise ValueError("Could not gather the common high-risk roots")
        if scene is None or reference_envelope(scene, ref) <= threshold or counts[topology] >= 70 // flow.count + int(topology < 70 % flow.count):
            continue
        root = content_digest(latent.body())
        evaluate(search, (latent, root, None, "shared", "progress"), flow, refs, assets, policy, tracker, folder, repetition)
        if search.rows[-1]["eligible"]:
            counts[topology] += 1
            selected += 1
        save_progress(progress, protocol, search, common, prior, trials, counts, started)
    if not started:
        search.pool.start(search.scores, search.rng)
        started = True
        save_progress(progress, protocol, search, common, prior, trials, counts, started)
    print(f"{arm} {repetition}: {selected} initial executed roots, {search.cost} physical steps", flush=True)
    stalled = 0
    while search.cost < budget:
        if budget - search.cost < STEPS:
            if search.last_safe is None:
                raise ValueError("No physically admitted safe prefix for the terminal budget")
            meta, latent = search.last_safe
            scene, plan = materialize(latent, flow, refs)
            if scene is None:
                raise ValueError("Previously screened scene does not reproduce")
            start = perf_counter()
            (partial,) = rollout([(meta, scene, plan, None)], assets, policy, tracker,
                                 seed=named_stream(SEED, "domain_search", repetition), limits=[budget - search.cost])
            if partial.frame:
                search.cost += partial.frame
                search.rows.append({"physical_steps": partial.frame, "witness_steps": 0, "background_steps": 0,
                                    "ads_steps": partial.frame, "qualified": False, "reason": "budget_censored_terminal",
                                    "wall_seconds": perf_counter() - start})
            else:
                stalled += 1
            if stalled > 300:
                raise ValueError("No admissible case remained for the equal-cost suffix")
            save_progress(progress, protocol, search, common, prior, trials, counts, started)
            continue
        current = search.cost
        evaluate(search, search.next(prior, flow.count), flow, refs, assets, policy, tracker, folder, repetition)
        stalled = stalled + 1 if current == search.cost else 0
        if stalled > 300:
            raise ValueError("Search intake stalled")
        save_progress(progress, protocol, search, common, prior, trials, counts, started)
        if len(search.rows) % 30 == 0:
            print(f"{arm} {repetition}: {search.cost}/{budget} steps, {len(search.outcomes)} qualified", flush=True)
    write_metrics(folder, search)
    progress.unlink()


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--flow-run")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--repetition", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--budget", type=int, default=450000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    minimum, maximum = BUDGETS[dataset]
    if not minimum <= args.budget <= maximum:
        parser.error(f"Use the registered physical-step range [{minimum}, {maximum}]")
    world = domain_run(dataset, args.run)
    flow_run = args.flow_run or (args.run if policy_directory(world).name == NATIVE_TRACKER_REPAIR else "traffic_world_relational")
    run(dataset, world, args.arm, args.repetition, args.budget, args.device, domain_run(dataset, flow_run))
