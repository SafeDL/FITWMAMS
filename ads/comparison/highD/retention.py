"""Keep-only teachers on new natural roots, independent of prior repair labels."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.carl.repair_interaction import corridor_context, interaction_features
from ads.common.evaluation import summarise_trace
from ads.common.nuplan.teacher import demonstration
from ads.comparison.highD import discovery
from ads.comparison.highD import traffic_modes as modes
from ads.comparison.highD.retention_pool import BATCH, COUNT, ROOT, STREAM
from ads.comparison.protocol import SEED, freeze, seed, sha256
from hierarchical_world_model.src.qualification import execution_qualification

ANCHORS = 8
PLANNERS = ("carl", "diffusion_planner")


def episodes(items, agent, factory, *, purpose, frames=()):
    batch = []
    observations = {}
    for item in items:
        assert item.purpose == purpose
        key = item.instance_hash
        mode = "training" if purpose == "repair" else purpose
        context = modes.s.PolicyRandomContext(agent.algorithm, SEED, mode, key)
        env = modes.s.PolicyEnvironment(
            agent.algorithm, [item], factory, purpose=purpose, random_events=False
        )
        obs, info = env.reset()
        if env.initial_failure:
            raise ValueError(f"Initial failure after admission for {key}")
        batch.append(modes.s.Episode(item, context, env, obs, info))
        observations[key] = []
    step = 0
    while batch:
        pending = []
        for ep, (command, _) in zip(
            batch, modes.s.plans(agent, batch, step), strict=True
        ):
            key = ep.instance.instance_hash
            frame = len(ep.environment.physics_controls)
            if agent.algorithm == "carl" and frame in frames:
                x = ep.observation
                s = x.scene
                front, rear = corridor_context(s.valid, s.dimensions, s.states)
                features = {k: v.copy() for k, v in x.items()}
                features["interaction"] = interaction_features(
                    front, rear, s.geometry, s.states[0]
                )
                observations[key].append(
                    {
                        "frame_id": frame,
                        "features": features,
                        "length": float(s.dimensions[0, 0]),
                        "target": command,
                        "steps": min(5, 149 - frame),
                    }
                )
            ep.observation, reward, done, truncated, ep.info = ep.environment.step(
                command
            )
            ep.reward += reward
            if done or truncated:
                yield ep, observations.pop(key)
            else:
                pending.append(ep)
        batch = pending
        step += 1


def collect(planner):
    folder = ROOT / planner
    weight = modes.paths(planner)["official"]
    freeze(
        folder / "pool.json",
        {
            "master": SEED,
            "stream": STREAM,
            "policy": sha256(weight),
            "source": sha256(Path(__file__)),
            "anchors": ANCHORS,
            "batch": BATCH,
            "roots": COUNT,
            "purpose": "repair",
            "input": sha256(ROOT / "protocol.json"),
        },
    )
    _, factory, evt = discovery.source(STREAM, "natural", purpose="repair")
    policy = modes.policy(planner, "official")
    start = perf_counter()
    rows = []
    for i in range(COUNT // BATCH):
        src = ROOT / "instances" / f"{i:03d}.pkl.gz"
        items, _, _ = pd.read_pickle(src)
        path = folder / "anchors" / src.name
        if path.exists():
            part, samples = pd.read_pickle(path)
        else:
            rng = np.random.default_rng(seed(STREAM, i, "anchors"))
            frames = sorted(
                rng.choice(np.arange(0, 145, 5), size=ANCHORS, replace=False).tolist()
            )
            part, samples = [], {}
            for ep, actors in episodes(
                items, policy, factory, purpose="repair", frames=frames
            ):
                item = ep.instance
                key = item.instance_hash
                env = ep.environment
                measured = summarise_trace(
                    item,
                    env.physics_states,
                    env.physics_controls,
                    env.physics_diagnostics,
                    ep.info,
                    evt_model=evt,
                    reward=ep.reward,
                    elapsed_s=perf_counter() - start,
                )
                record = measured.record
                check = execution_qualification(
                    item.event, measured.states, measured.diagnostics
                )
                retain = check["qualified"] and not any(
                    record[k]
                    for k in (
                        "stalled",
                        "safety_failure",
                        "npc_collision",
                        "avoidable_stop",
                    )
                )
                part.append(
                    {
                        "root": item.root_sample_id,
                        "instance": key,
                        "policy_stream": ep.context.identity,
                        "batch": i,
                        "steps": len(measured.controls),
                        "collision": record["collision"],
                        "offroad": record["offroad"],
                        "stalled": record["stalled"],
                        "avoidable_stop": record["avoidable_stop"],
                        "background_collision": record["npc_collision"],
                        "rejection": "|".join(check["reasons"]),
                        "keep": retain,
                    }
                )
                if retain:
                    if planner == "diffusion_planner":
                        actors = demonstration(
                            item, measured.states, planner, frames=frames
                        )
                    assert [x["frame_id"] for x in actors] == frames
                    samples[key] = actors
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".pending.gz")
            pd.to_pickle(
                (part, samples),
                tmp,
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0},
            )
            tmp.replace(path)
        assert {r["instance"] for r in part} == {v.instance_hash for v in items}
        assert set(samples) == {r["instance"] for r in part if r["keep"]}
        rows.extend(part)
        print(planner, i, len(samples), perf_counter() - start, flush=True)
    index = pd.read_csv(ROOT / "roots.csv")
    table = pd.DataFrame(rows)
    for key in ("instance", "root"):
        assert table[key].is_unique and set(index[key]) == set(table[key])
    assert table.policy_stream.is_unique
    path = folder / "qualification.csv"
    if not path.exists():
        table.to_csv(path, index=False, mode="x")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("planner", choices=PLANNERS)
    collect(**vars(parser.parse_args()))
