"""Paired pure-weight highD traffic modes; reuse the initial-state challenge witness library."""

import sys
from dataclasses import dataclass, field
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.carl.front_brake_policy import CaRLFrontBrakePolicy
from ads.carl.policy import CaRLPolicy
from ads.carl.repair_protocol import OUTPUT as CARL_RESULTS
from ads.carl.repair_protocol import settings as carl_settings
from ads.common import world
from ads.common.environment import PolicyEnvironment
from ads.common.expert import Candidate, execute_candidate
from ads.common.instances import GeneratedInstance
from ads.common.randomness import PolicyRandomContext
from ads.comparison.highD.safety_stream import (
    CACHE,
    DEST,
    PURPOSE,
    SEED,
    freeze,
    physical,
    read,
    sha256,
)
from ads.comparison.lane_mechanism import alignment
from ads.diffusion_planner.front_brake_policy import FrontBrakePolicy
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.repair_cohorts import FINAL as PLANNER
from ads.diffusion_planner.repair_cohorts import read as read_json
from ads.diffusion_planner.repair_cohorts import verify
from hierarchical_world_model.comparison import path_control as control
from hierarchical_world_model.comparison.branches import AlwaysAutonomous
from hierarchical_world_model.comparison.response_test import LoggedRoute, thresholds


@dataclass
class Episode:
    instance: object
    context: PolicyRandomContext
    environment: PolicyEnvironment
    observation: object
    info: dict
    reward: float = 0.0
    done: bool = False
    triggers: list = field(default_factory=list)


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


_SOURCES = {"carl": CARL_RESULTS / "independent", "diffusion_planner": PLANNER}


def frozen_inputs(algorithm):
    folder = _SOURCES[algorithm]
    report = read_json(folder / "report.json")
    specification = read_json(verify(report["freeze"]))
    seal = read_json(verify(specification["cohorts"]))
    models = {name: verify(ref) for name, ref in specification["models"].items()}
    config = carl_settings() if algorithm == "carl" else specification["settings"]
    return seal, models, config


s = SimpleNamespace(
    CaRLFrontBrakePolicy=CaRLFrontBrakePolicy,
    CaRLPolicy=CaRLPolicy,
    DiffusionPlannerPolicy=DiffusionPlannerPolicy,
    Episode=Episode,
    FrontBrakePolicy=FrontBrakePolicy,
    GeneratedInstance=GeneratedInstance,
    PolicyEnvironment=PolicyEnvironment,
    PolicyRandomContext=PolicyRandomContext,
    frozen_inputs=frozen_inputs,
    plans=plans,
)

OUT = DEST / "mechanism"


class Factory(world.FrozenWorldFactory):
    def __init__(self, mode, threshold):
        super().__init__(responsive_npcs=mode != "R")
        self.mode, self.threshold = mode, threshold

    def __call__(self, event):
        w = super().__call__(event)
        if self.mode == "Det":
            control.deterministic(w.controller, self.threshold)
        if self.mode in ("A", "Route-IDM"):
            theta = world.sample_theta(
                self.population, event.exogenous_state.driver_latent
            ).reshape(1, 6, 5)
            w.controller = (
                LoggedRoute(theta)
                if self.mode == "Route-IDM"
                else AlwaysAutonomous(
                    theta,
                    takeover_config=self.takeover_config,
                    maneuver_latent=event.exogenous_state.maneuver_latent,
                    **self.controller_kwargs,
                )
            ).to(w.device)
        return w


def candidates(event):
    lane = event.geometry.nearest_lane(event.initial_states[0, :2])
    speed = float(np.linalg.norm(event.initial_states[0, 2:4]))
    for delta in (0, 4, -6, -12):
        yield Candidate(lane, float(np.clip(speed + delta, 0, 45)))
    for direction in (-1, 1):
        side = event.geometry.adjacent_lane(lane, direction)
        if side is not None:
            for delta in (0, -4):
                yield Candidate(side, max(0.0, speed + delta))


def witness(item, factory):
    cost = count = 0
    for candidate in candidates(item.event):
        trial = execute_candidate(item, factory, candidate, purpose=item.purpose)
        count += 1
        cost += len(trial.controls)
        if trial.success and trial.progress > 0 and len(trial.controls) == 149:
            repeat = execute_candidate(item, factory, candidate, purpose=item.purpose)
            assert repeat.success and repeat.progress == trial.progress
            np.testing.assert_array_equal(trial.states, repeat.states)
            np.testing.assert_array_equal(trial.controls, repeat.controls)
            return dict(
                verified=True,
                reproduced=True,
                attempts=count,
                reason="initial_state",
                witness_steps=cost + len(repeat.controls),
                lane=candidate.lane_id,
                speed=candidate.speed,
            )
    return dict(
        verified=False,
        reproduced=False,
        reason="library_exhausted",
        attempts=count,
        witness_steps=cost,
    )


def paths(model):
    _, models, _ = s.frozen_inputs(model)
    if model == "carl":
        path = next(
            (DEST.parent / "carl/repair/execution/training/final").glob(
                "*/correction_off/deployment.json"
            )
        )
        models["correction_off"] = path
    return models


@lru_cache(None)
def policy(model, arm, device="cuda"):
    loader, wrapper = (
        (s.CaRLPolicy, s.CaRLFrontBrakePolicy)
        if model == "carl"
        else (s.DiffusionPlannerPolicy, s.FrontBrakePolicy)
    )
    target = paths(model)[arm]
    return (
        loader.load(target, device=device)
        if arm == "official"
        else wrapper.load(target, device=device).candidate
    )


def evaluate(items, model, agent, factory):
    episodes = []
    for item in items:
        context = s.PolicyRandomContext(model, SEED, PURPOSE, item.instance_hash)
        env = s.PolicyEnvironment(
            model, [item], factory, purpose=PURPOSE, random_events=False
        )
        obs, info = env.reset()
        assert not env.initial_failure
        episodes.append(s.Episode(item, context, env, obs, info))
    step = 0
    while episodes:
        pending = []
        for ep, (plan, _) in zip(episodes, s.plans(agent, episodes, step), strict=True):
            ep.observation, _, done, truncated, ep.info = ep.environment.step(plan)
            if done or truncated:
                yield ep
            else:
                pending.append(ep)
        episodes = pending
        step += 1


def world_data(env, event):
    states = np.asarray(env.physics_states)
    assert np.isfinite(states).all()
    valid = event.valid
    size = event.vehicle_dimensions[valid]
    values = control.straight(states[:, valid])
    ref = np.concatenate([states[:1, 1:, :2], event.soft_reference], axis=0)[
        :, valid[1:]
    ]
    ref = np.concatenate([states[:, :1, :2], ref[: len(states)]], axis=1).transpose(
        1, 0, 2
    )
    actions = np.diff(values[:, :, 3], axis=0) / 0.04
    yaw = np.diff(np.unwrap(values[:, :, 2], axis=0), axis=0) / 0.04
    return SimpleNamespace(
        trace=values,
        size=size,
        frame=len(values) - 1,
        present=np.ones(values.shape[:2], bool),
        references=ref,
        commands=np.stack([actions, yaw], axis=-1),
    )


def batch(index):
    p = dest / "batches" / f"{index:04}.pkl"
    if p.exists():
        return
    records = []
    items = []
    bases = {}
    for r in table.iloc[index : index + 16].itertuples():
        file = CACHE / (r.instance + ".npz")
        item = s.GeneratedInstance.load(file)
        assert (
            r.file_sha256 == sha256(file)
            and item.instance_hash == r.instance
            and physical(item) == r.physical
        )
        items.append(item)
        bases[r.instance] = {}
    for mode in control.MODES[:5]:
        factory = Factory(mode, threshold)
        for arm in ["official", *repairs] if mode in ("Emp", "Det") else ["official"]:
            agent = policy(model, arm)
            start = perf_counter()
            for ep in evaluate(items, model, agent, factory):
                env = ep.environment
                key = ep.instance.instance_hash
                d = env.physics_diagnostics
                n = len(d)
                bad = any(
                    np.asarray(x["collision_pairs"])[1:, 1:].any()
                    or np.asarray(x["offroad"])[1:].any()
                    for x in d
                )
                info = ep.info
                fail = bool(info["collision"] or info["offroad"])
                assert fail or n == 149
                data = {}
                if arm == "official":
                    bases[key][mode] = world_data(env, ep.instance.event)
                    eligible = fail and not bad
                    data = dict(eligible=eligible)
                    data.update(
                        witness(ep.instance, factory)
                        if eligible
                        else dict(
                            verified=False,
                            reproduced=False,
                            reason="background_anomaly" if fail else "no_failure",
                            attempts=0,
                            witness_steps=0,
                        )
                    )
                records.append(
                    dict(
                        instance=key,
                        root=ep.instance.root_sample_id,
                        stream=ep.context.identity,
                        mode=mode,
                        arm="Base" if arm == "official" else arm,
                        physical_steps=n,
                        violation=fail,
                        world_valid_prefix=not bad,
                        seconds_batch_to_finish=perf_counter() - start,
                        **{k: info[k] for k in ("collision", "offroad", "progress_m")},
                        **data,
                    )
                )
    align = [
        dict(instance=k, **row)
        for k, modes in bases.items()
        for row in alignment(modes)
    ]
    tmp = p.with_suffix(".tmp")
    pd.to_pickle((records, align), tmp)
    tmp.replace(p)


def run(name, workers):
    global model, table, threshold, repairs, dest
    model = name
    dest = OUT / model
    threshold = thresholds("highD")[0]
    assert sha256(DEST / "streams.csv") == read(DEST / "seal.json")["streams"]
    assert pd.read_csv(DEST / "physical_audit.csv").overlap.item() == 0
    table = pd.read_csv(DEST / "streams.csv").query("panel=='mechanism'")
    assert len(table) == 1024
    models = paths(name)
    repairs = [k for k in models if k != "official"]
    (dest / "batches").mkdir(exist_ok=True, parents=True)
    freeze(
        dest / "execution.json",
        dict(
            arms=list(control.MODES[:5]),
            det_m=threshold,
            deployments={k: sha256(p) for k, p in models.items()},
            seal=sha256(DEST / "seal.json"),
            source=sha256(Path(__file__)),
            shield=False,
            library="challenge_evidence.check_response",
            duplicate=True,
        ),
    )
    with get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(batch, range(0, len(table), 16))):
            print(name, 16 * (i + 1), flush=True)
    data = [
        pd.read_pickle(dest / "batches" / f"{i:04}.pkl")
        for i in range(0, len(table), 16)
    ]
    for j, tag in enumerate(["outcomes", "alignment"]):
        df = pd.DataFrame([r for part in data for r in part[j]])
        if not j:
            assert (
                len(df) == 1024 * (5 + 2 * len(repairs))
                and (df.groupby("instance").stream.nunique() == 1).all()
            )
        df.to_csv(dest / f"{tag}.csv.gz", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
