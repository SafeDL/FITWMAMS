"""Inference-only highD ablation on the original sealed policy panels."""

import argparse
import fcntl
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.carl.front_brake_policy import CaRLFrontBrakePolicy, closing_constraint
from ads.carl.policy import CaRLPolicy
from ads.carl.repair_interaction import corridor_context
from ads.carl.repair_protocol import SUBSET_METADATA as CARL_SUBSETS
from ads.carl.repair_protocol import settings
from ads.common.environment import PolicyEnvironment
from ads.common.evaluation import WorldEvaluator, summarise_trace
from ads.common.instances import GeneratedInstance, array_hash
from ads.common.randomness import PolicyRandomContext
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD.repair_consistency import (
    CARL,
    METRICS,
    OUTPUT,
    PLANNER,
    check_panel,
)
from ads.diffusion_planner.front_brake_policy import (
    RULE,
    FrontBrakePolicy,
    front_context,
)
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.repair_cohorts import (
    KINDS,
    read,
    verify,
)
from ads.diffusion_planner.repair_cohorts import (
    SUBSET_METADATA as DP_SUBSETS,
)
from ads.diffusion_planner.repair_cohorts import (
    WORK as PLANNER_WORK,
)
from ads.failure_search.paired_statistics import binary_summary
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.evt import GPDTailModel


@dataclass
class Episode:
    instance: object
    context: PolicyRandomContext
    environment: PolicyEnvironment
    observation: object
    info: dict
    reward: float = 0.
    done: bool = False
    triggers: list = field(default_factory=list)


class CachedPlan:
    """Expose a precomputed native plan through the frozen shield interface."""

    device = "cpu"
    network = None

    def predict(self, observation, deterministic=True):
        return self.result


def front_is_closing(observation, algorithm):
    if algorithm == "carl":
        scene = observation.scene
        front, _ = corridor_context(scene.valid, scene.dimensions, scene.states)
        return closing_constraint(front)
    scene = observation["scene"]
    event = SimpleNamespace(initial_states=scene.states, valid=scene.valid,
                            vehicle_dimensions=scene.dimensions, geometry=scene.geometry)
    ttc = front_context(event, scene.states)["ttc_s"]
    return ttc is not None and ttc <= RULE["front_ttc_s"]


@torch.inference_mode()
def plans(policy, episodes, decision):
    if not episodes:
        return []
    if policy.algorithm == "carl":
        policy.network.eval()
        observations = [policy.tensors(episode.observation) for episode in episodes]
        inputs = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
        action = policy.network(inputs, deterministic=True)[0].cpu().numpy()
        if action.shape != (len(episodes), 2) or not np.isfinite(action).all():
            raise ValueError("Batched CaRL inference produced an invalid action")
        return [(item, None) for item in action]
    output = policy.native_sample([episode.observation for episode in episodes],
                                  [(episode.context, decision) for episode in episodes]).cpu().numpy()
    actions = np.concatenate((output[..., :2], np.arctan2(output[..., 3:4], output[..., 2:3])), axis=-1)
    if actions.shape != (len(episodes), 80, 3) or not np.isfinite(actions).all():
        raise ValueError("Native batched inference produced an invalid plan")
    return [(action, None) for action in actions]


def rollouts(instances, evaluator, policy):
    now = perf_counter()
    episodes = []
    for instance in instances:
        context = PolicyRandomContext(evaluator.algorithm, evaluator.seed, evaluator.purpose, instance.instance_hash)
        env = PolicyEnvironment(evaluator.algorithm, [instance], evaluator.world_factory, purpose=evaluator.purpose,
                                random_events=False)
        obs, info = env.reset()
        episodes.append(Episode(instance, context, env, obs, info, done=env.initial_failure))
    shielded = isinstance(policy, (FrontBrakePolicy, CaRLFrontBrakePolicy))
    candidate = policy.candidate if shielded else policy
    if shielded:
        proposed, original = CachedPlan(), CachedPlan()
        guard = type(policy)(proposed, original)
    active = [i for i, episode in enumerate(episodes) if not episode.done]
    decision = 0
    decisions = np.zeros(len(episodes), dtype=int)
    while active:
        start = perf_counter()
        provisional = plans(candidate, [episodes[i] for i in active], decision)
        qualifying = [i for i in active if shielded and front_is_closing(episodes[i].observation, evaluator.algorithm)]
        protected = dict(zip(qualifying, plans(policy.official if shielded else None,
                                              [episodes[i] for i in qualifying], decision), strict=True))
        prediction_batch_ms = (perf_counter() - start) * 1000
        next_active = []
        for i, action in zip(active, provisional, strict=True):
            episode = episodes[i]
            if i in protected:
                guard.decision = decision
                proposed.result, original.result = action, protected[i]
                prior = getattr(guard, "retained_decisions", 0)
                action = guard.predict(episode.observation)
                if action is original.result or prior < getattr(guard, "retained_decisions", 0):
                    episode.triggers.append((decision, prediction_batch_ms))
            episode.observation, reward, terminated, truncated, episode.info = episode.environment.step(action[0])
            episode.reward += reward
            decisions[i] += 1
            if not (terminated or truncated):
                next_active.append(i)
        active = next_active
        decision += 1
    result = []
    for episode, steps in zip(episodes, decisions, strict=True):
        env = episode.environment
        record = summarise_trace(episode.instance, env.physics_states, env.physics_controls, env.physics_diagnostics,
                                 episode.info, evt_model=evaluator.evt_model, reward=episode.reward,
                                 elapsed_s=perf_counter() - now).record
        record["policy_stream_id"] = episode.context.identity
        result.append((record, int(steps), episode.triggers))
    return result


DIRECTORY = OUTPUT / "shield_attribution"
MODE = "final_test"
SEED = 20260926
STEP_S = .04
SUBSETS = {"carl": CARL_SUBSETS, "diffusion_planner": DP_SUBSETS}
SOURCES = {"carl": CARL, "diffusion_planner": PLANNER}
IDENTITY = ["instance_id", "root", "exogenous_sha256", "policy_stream_id"]


def frozen_inputs(algorithm):
    folder = SOURCES[algorithm]
    report = read(folder / "report.json")
    specification = read(verify(report["freeze"]))
    seal = read(verify(specification["cohorts"]))
    models = {name: verify(ref) for name, ref in specification["models"].items()}
    config = settings() if algorithm == "carl" else specification["settings"]
    return seal, models, config


class Instrumented:
    """Observe the frozen shield's selected action without recomputing its rule."""

    def __init__(self, policy):
        self.policy, self.device = policy, policy.device
        if isinstance(policy, FrontBrakePolicy):
            original = policy.official.predict

            def capture(*args, **kwargs):
                self.official_plan = original(*args, **kwargs)
                return self.official_plan

            policy.official.predict = capture

    def reset(self, context):
        self.decisions = 0
        self.triggers = []
        self.policy.reset(context)

    def predict(self, observation, deterministic=True):
        self.official_plan = None
        before = getattr(self.policy, "retained_decisions", 0)
        start = perf_counter()
        result = self.policy.predict(observation, deterministic)
        if result is self.official_plan or before < getattr(self.policy, "retained_decisions", 0):
            self.triggers.append((self.decisions, (perf_counter() - start) * 1000))
        self.decisions += 1
        return result


def initialize(algorithm, arm, deployment, device):
    global _evaluator, _policy
    torch.set_num_threads(1)
    _, models, config = frozen_inputs(algorithm)
    loader, shield = (CaRLPolicy, CaRLFrontBrakePolicy) if algorithm == "carl" else (DiffusionPlannerPolicy, FrontBrakePolicy)
    if arm == "official":
        policy = shield(loader.load(models[arm], device=device), loader.load(models[arm], device=device))
    else:
        wrapped = shield.load(models[arm], device=device)
        policy = wrapped if deployment == "combined" else wrapped.candidate
    _policy = Instrumented(policy)
    factory = FrozenWorldFactory(PROJECT_ROOT / config["world_config"], device="cpu")
    evt = GPDTailModel.from_dict(read(PROJECT_ROOT / config["evt_model"]))
    _evaluator = WorldEvaluator(_policy, algorithm, factory, evt, purpose=MODE, seed=config["master_seed"])


def read_instance(row):
    path = verify({"path": row["path"], "sha256": row["file_sha256"]})
    instance = GeneratedInstance.load(path)
    if (instance.instance_hash != row["instance_id"] or instance.root_sample_id != row["root"]
            or array_hash(instance.event.exogenous_state.as_dict(), {}) != row["exogenous_sha256"]
            or instance.purpose != MODE or instance.parent_id is not None):
        raise ValueError(f"Invalid sealed input {path}")
    return instance


def endpoint_row(row, instance, record, decisions, triggers, runtime):
    if (not record["numerical_valid"] or not record["environment_valid"]
            or (not record["safety_failure"] and record["physics_steps"] != len(instance.event.soft_reference))):
        raise ValueError(f"Invalid closed-loop rollout {row['path']}")
    return {key: row[key] for key in IDENTITY[:-1]} | {
        "policy_stream_id": record["policy_stream_id"],
        "collision": record["collision"], "offroad": record["offroad"],
        "collision_or_offroad": record["safety_failure"], "progress_m": record["progress_m"],
        "physics_steps": record["physics_steps"], "decisions": decisions,
        "trigger_decisions": json.dumps([d for d, _ in triggers]),
        "trigger_wall_ms": json.dumps([round(ms, 6) for _, ms in triggers]),
        "numeric_runtime": runtime,
    }


def evaluate(row):
    instance = read_instance(row)
    result = _evaluator(instance)
    return endpoint_row(row, instance, result.record, _policy.decisions, _policy.triggers, "single_instance")


def evaluate_block(rows):

    instances = [read_instance(row) for row in rows]
    measurements = rollouts(instances, _evaluator, _policy.policy)
    return [endpoint_row(row, instance, *result, "native_batch") for row, instance, result in
            zip(rows, instances, measurements, strict=True)]


def planner_archive(arm, panel, rows, model):
    folder = PLANNER_WORK / "action_aligned/replay" / f"protective_front_braking_student_{panel}" / arm
    contract = read(folder / "contract.json")
    if contract["inputs"] != rows or verify(contract["model"]) != model or contract["purpose"] != MODE:
        raise ValueError("Planner archive uses a different frozen deployment or panel")
    return folder, contract["model"]["sha256"]


def inactive_planner_shield(job):
    from ads.diffusion_planner.front_brake_policy import (
        RULE,
        front_context,
        tracker_action,
    )

    row, (folder, model_hash), audit_active = job
    record_path = folder / f"{row['instance_id']}.json"
    if not resolve_artifact_path(record_path).is_file():
        return None
    archived = read(record_path)
    if archived["policy_sha256"] != model_hash:
        raise ValueError("Planner archive trace belongs to another deployment")
    instance = read_instance(row)
    record = archived["record"]
    if record["instance_hash"] != instance.instance_hash:
        raise ValueError("Planner archive trace belongs to another input")
    path = verify({"path": archived["trajectory"], "sha256": archived["trajectory_sha256"]})
    with np.load(path, allow_pickle=False) as arrays:
        states = arrays["states"]
        controls = arrays["controls"] if audit_active else None
    if len(states) != record["physics_steps"] + 1 or not np.array_equal(states[0], instance.event.initial_states):
        raise ValueError("Planner archive trace differs from its frozen execution")
    decisions = states[:-1:5]
    eligible = []
    for decision, state in enumerate(decisions):
        ttc = front_context(instance.event, state)["ttc_s"]
        if ttc is not None and ttc <= RULE["front_ttc_s"]:
            eligible.append(decision)
    if not eligible:
        return endpoint_row(row, instance, record, len(decisions), [], "frozen_trace_no_eligible_decision")
    if not audit_active:
        return None

    # Audit predictions on the archived reached observations. The source
    # trajectory and terminal outcomes come from the frozen HighwayEnv rollout.
    env = PolicyEnvironment("diffusion_planner", [instance], None, purpose=MODE, random_events=False)
    env.event = instance.event
    env.world = SimpleNamespace(reference_index=0)
    env._states = lambda: env.physics_states[-1]
    context = PolicyRandomContext("diffusion_planner", SEED, MODE, instance.instance_hash)
    if context.identity != record["policy_stream_id"]:
        raise ValueError("The archived planner stream differs")
    _policy.reset(context)
    for decision in eligible:
        frame = decision * 5
        env.world.reference_index = frame
        env.physics_states = states[:frame + 1]
        observation = env._observation()
        _policy.policy.decision = decision
        _policy.decisions = decision
        with context.step(decision, _policy.device):
            # Any substitution has at least the frozen release margin in
            # first-step acceleration. An unchanged command excludes it.
            _policy.policy.candidate.decision = decision
            candidate, _ = _policy.policy.candidate.predict(observation)
        realized = controls[frame, 0]
        proposed = tracker_action(env.event, states[frame, 0], candidate)["acceleration"]
        if abs(proposed - realized) <= .001:
            continue
        with context.step(decision, _policy.device):
            selected, _ = _policy.predict(observation)
        selected_acceleration = tracker_action(env.event, states[frame, 0], selected)["acceleration"]
        if abs(selected_acceleration - realized) > .001:
            return None
    return endpoint_row(row, instance, record, len(decisions), _policy.triggers, "frozen_trace_rule_audit")


def path_for(algorithm, arm, deployment, panel):
    return DIRECTORY / algorithm / deployment / arm / f"{panel}.csv"


def carl_archive_rows(prior, arm):
    results = []
    for row in prior.reset_index().to_dict("records"):
        if row[f"{arm}_front_brake_retained_decisions"] > 0:
            results.append(None)
        else:
            results.append({key: row[key] for key in IDENTITY} | {
                **{field: row[f"{arm}_{field}"] for field in (*METRICS, "progress_m", "physics_steps")},
                "decisions": row[f"{arm}_policy_decisions"],
                "trigger_decisions": "[]", "trigger_wall_ms": "[]",
                "numeric_runtime": "frozen_zero_shield_decisions",
            })
    return results


def run(algorithm, arm, deployment, workers, device, limit=None, batch_size=1, reuse_equivalent=False,
        audit_combined_from_trace=False):
    expected = {"shield_only"} if arm == "official" else {"pure_weight", "combined"}
    if deployment not in expected:
        raise ValueError(f"Deployment for {arm} must be in {expected}")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    seal, models, config = frozen_inputs(algorithm)
    if config["master_seed"] != SEED or arm not in models:
        raise ValueError("Policy or seed is outside the sealed evaluation")
    manifests = seal["purpose_manifests"][MODE]
    folder = path_for(algorithm, arm, deployment, KINDS[0]).parent
    if limit is not None:
        folder = folder.with_name(folder.name + "_smoke")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive = dict(published_outcomes(algorithm))
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(algorithm, arm, deployment, device)) as pool:
            for panel in KINDS:
                rows = read(verify(manifests[panel]))
                planner_traces = (
                    planner_archive(arm, panel, rows, models[arm])
                    if algorithm == "diffusion_planner" and (
                        deployment == "combined" or deployment == "pure_weight" and reuse_equivalent
                    ) else None
                )
                if limit is not None:
                    rows = rows[:limit]
                output = folder / f"{panel}.csv"
                if output.is_file():
                    complete = pd.read_csv(output)
                    if complete[IDENTITY[:-1]].to_dict("records") != [
                        {key: row[key] for key in IDENTITY[:-1]} for row in rows
                    ]:
                        raise ValueError(f"Completed panel membership changed: {output}")
                    print(f"{algorithm} {deployment}/{arm} {panel}: verified {len(complete)} completed rows", flush=True)
                    continue
                chunks = folder / f".{panel}"
                chunks.mkdir(exist_ok=True)
                parts = []
                for start in range(0, len(rows), 128):
                    batch = rows[start:start + 128]
                    part = chunks / f"{start:05}.csv"
                    if not part.is_file():
                        prior = archive[panel].iloc[start:start + len(batch)]
                        if algorithm == "carl" and (deployment == "combined" or
                                                     deployment == "pure_weight" and reuse_equivalent):
                            cached = carl_archive_rows(prior, arm)
                        elif planner_traces is not None:
                            audit_active = deployment == "combined" and audit_combined_from_trace
                            cached = list(pool.map(inactive_planner_shield, [(row, planner_traces, audit_active) for row in batch]))
                        else:
                            cached = [None] * len(batch)
                        todo = [row for row, saved in zip(batch, cached, strict=True) if saved is None]
                        if batch_size > 1 and (algorithm != "carl" or deployment != "combined"):
                            size = min(batch_size, max(2, (len(todo) + workers - 1) // workers))
                            blocks = [todo[i:i + size] for i in range(0, len(todo), size)]
                            measured = (row for block in pool.map(evaluate_block, blocks) for row in block)
                        else:
                            measured = pool.map(evaluate, todo, chunksize=1)
                        frame = pd.DataFrame([saved if saved is not None else next(measured) for saved in cached])
                        if deployment == "pure_weight":
                            # Replay new positive endpoints and one certified invariant control per chunk.
                            replay = frame.numeric_runtime.eq("native_batch") & frame.collision_or_offroad
                            inactive = np.flatnonzero([entry is not None for entry in cached])
                            if len(inactive):
                                replay.iloc[inactive[0]] = True
                        else:
                            replay = frame.physics_steps.to_numpy() != prior[f"{arm}_physics_steps"].to_numpy()
                            replay |= np.abs(frame.progress_m.to_numpy() - prior[f"{arm}_progress_m"].to_numpy()) > .10
                            for field in METRICS:
                                replay |= frame[field].to_numpy() != prior[f"{arm}_{field}"].to_numpy()
                            replay |= (frame.numeric_runtime.eq("native_batch") & frame.trigger_decisions.ne("[]")).to_numpy()
                        indexes = np.flatnonzero(replay)
                        for i, fallback in zip(indexes, pool.map(evaluate, [batch[i] for i in indexes]), strict=True):
                            if cached[i] is not None and any(fallback[key] != cached[i][key] for key in (*METRICS, "physics_steps")):
                                raise ValueError("Replay differs from the certified inactive shield rollout")
                            frame.loc[i] = fallback
                        temporary = part.with_suffix(".tmp")
                        frame.to_csv(temporary, index=False)
                        temporary.replace(part)
                    frame = pd.read_csv(part)
                    if "numeric_runtime" not in frame:
                        frame["numeric_runtime"] = "single_instance"
                    if frame[IDENTITY[:-1]].to_dict("records") != [
                        {key: row[key] for key in IDENTITY[:-1]} for row in batch
                    ]:
                        raise ValueError(f"Chunk membership changed: {part}")
                    parts.append(frame)
                    print(f"{algorithm} {deployment}/{arm} {panel}: {start + len(frame)}/{len(rows)}", flush=True)
                temporary = output.with_suffix(".tmp")
                pd.concat(parts, ignore_index=True).to_csv(temporary, index=False)
                temporary.replace(output)
                for part in chunks.glob("*.csv"):
                    part.unlink()
                chunks.rmdir()


def root_diversity():
    source = CARL.parent / "materials" / "annotated_split.json"
    record = read(source)
    rows = []
    for arm, meta in CARL_SUBSETS.items():
        key = arm + "/training"
        bank = read(verify(record["banks"][key]))["entries"]
        counts = pd.Series([row["root_id"] for row in bank]).value_counts()
        reported = record["counts"][key]
        if len(bank) != reported["instances"] or len(counts) != reported["roots"]:
            raise ValueError("Correction bank diversity differs from the frozen counts")
        proportions = counts / len(bank)
        rows.append(dict(training_subset=meta["scientific_id"], cases=len(bank), roots=len(counts),
                         maximum_root_share=proportions.max(), inverse_simpson_roots=1 / (proportions ** 2).sum()))
    return pd.DataFrame(rows)


def published_outcomes(algorithm):
    directory = SOURCES[algorithm]
    seal, _, _ = frozen_inputs(algorithm)
    arms = list(SUBSETS[algorithm])
    for panel in KINDS:
        if algorithm == "carl":
            source = verify(read(directory / "report.json")["paired_csv"])
            data = pd.read_csv(source, keep_default_na=False).query("panel == @panel")
        else:
            data = pd.read_csv(directory / f"{panel}.csv", keep_default_na=False)
        check_panel(data, seal["purpose_manifests"][MODE][panel], [*arms, "official"])
        yield panel, data.set_index(IDENTITY)


def summarize(output=OUTPUT):
    effects, triggers, event_rows = [], [], []
    for algorithm, subsets in SUBSETS.items():
        for panel, archive in published_outcomes(algorithm):
            def outcomes(arm, deployment):
                frame = pd.read_csv(path_for(algorithm, arm, deployment, panel)).set_index(IDENTITY)
                if not frame.index.equals(archive.index) or not frame.collision_or_offroad.equals(frame.collision | frame.offroad):
                    raise ValueError("Ablation identities or endpoint definition differ from the frozen panel")
                times = [json.loads(v) for v in frame.trigger_decisions]
                durations = [json.loads(v) for v in frame.trigger_wall_ms]
                if any(len(decisions) != len(elapsed) or any(d < 0 or d >= total for d in decisions)
                       for decisions, elapsed, total in zip(times, durations, frame.decisions, strict=True)):
                    raise ValueError("Trigger ledger inconsistent with decision count")
                if deployment == "combined" and f"{arm}_front_brake_retained_decisions" in archive:
                    if not np.array_equal([len(values) for values in times],
                                          archive[f"{arm}_front_brake_retained_decisions"]):
                        raise ValueError("Shield instrumentation differs from archived CaRL triggers")
                decision_step_s = 5 * STEP_S
                for identity, decisions, elapsed, runtime in zip(
                    frame.index, times, durations, frame.numeric_runtime, strict=True
                ):
                    prior = 0
                    for decision, wall_ms in zip(decisions, elapsed, strict=True):
                        event_rows.append(dict(ads=algorithm, panel=panel, arm=arm, deployment=deployment,
                                               instance_id=identity[0], decision_index=decision,
                                               since_window_start_s=decision * decision_step_s,
                                               since_previous_trigger_s=(decision - prior) * decision_step_s,
                                               predict_wall_ms=wall_ms, numeric_runtime=runtime))
                        prior = decision
                count = sum(map(len, times))
                runtime_counts = frame.numeric_runtime.value_counts()
                triggers.append(dict(ads=algorithm, panel=panel, arm=arm, deployment=deployment,
                                     instances=len(frame), triggered_instances=sum(map(bool, times)),
                                     triggered_decisions=count, decisions=frame.decisions.sum(),
                                     triggered_decision_fraction=count / frame.decisions.sum(),
                                     native_batch_instances=int(runtime_counts.get("native_batch", 0)),
                                     single_instance_runs=int(runtime_counts.get("single_instance", 0)),
                                     certified_archive_instances=int(frame.numeric_runtime.str.startswith("frozen_").sum())))
                return frame

            def compare(arm, deployment, reference, before, after):
                for metric in METRICS:
                    effect = binary_summary(before[metric], after[metric])
                    low, high = effect["confidence_interval"]
                    effects.append(dict(dataset="highD", ads=algorithm, deployment=deployment, panel=panel,
                                        reference=reference, metric=metric, training_subset=(
                                            subsets[arm]["scientific_id"] if arm in subsets else "none"),
                                        candidate=arm, n=len(archive), before=effect["before"], after=effect["after"],
                                        eliminated=effect["repaired"], added=effect["added"],
                                        difference_pp=100 * effect["difference_after_minus_before"],
                                        ci95_low_pp=100 * low, ci95_high_pp=100 * high,
                                        mcnemar_exact_two_sided_p=effect["mcnemar_exact_two_sided_p"],
                                        interval_method="paired_discordance_exact_binomial_bonferroni"))

            def frozen(arm):
                return archive[[f"{arm}_{field}" for field in METRICS]].set_axis(METRICS, axis=1)

            official = frozen("official")
            shield = outcomes("official", "shield_only")
            compare("official", "shield_only", "Official", official, shield)
            for arm in subsets:
                pure = outcomes(arm, "pure_weight")
                combined = outcomes(arm, "combined")
                pd.testing.assert_frame_equal(combined[list(METRICS)], frozen(arm), check_dtype=False)
                compare(arm, "pure_weight", "Official", official, pure)
                compare(arm, "combined", "Official", official, combined)
                compare(arm, "shield_increment", "Pure weight", pure, combined)
                compare(arm, "weight_increment_with_shield", "Official + Shield", shield, combined)
    for name, data in (("shield_attribution.csv", effects), ("shield_triggers.csv", triggers),
                       ("shield_trigger_events.csv", event_rows)):
        pd.DataFrame(data).to_csv(output / name, index=False, float_format="%.10g")
    root_diversity().to_csv(output / "carl_training_root_diversity.csv", index=False, float_format="%.10g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=SUBSETS)
    parser.add_argument("--arm")
    parser.add_argument("--deployment", choices=("pure_weight", "combined", "shield_only"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--reuse-equivalent", action="store_true",
                        help="Reuse a proved-identical frozen rollout when the shield did not intervene")
    parser.add_argument("--audit-combined-from-trace", action="store_true",
                        help="Audit the shield on frozen joint rollouts' reached observations")
    parser.add_argument("--roots-only", action="store_true")
    args = parser.parse_args()
    if args.roots_only:
        root_diversity().to_csv(OUTPUT / "carl_training_root_diversity.csv", index=False, float_format="%.10g")
    elif args.algorithm:
        run(args.algorithm, args.arm, args.deployment, args.workers, args.device, args.limit, args.batch_size,
            args.reuse_equivalent, args.audit_combined_from_trace)
    else:
        summarize()


if __name__ == "__main__":
    main()
