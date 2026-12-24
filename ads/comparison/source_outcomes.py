"""Single decoding per distinct selected recorded window; retain denied attempts."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pandas as pd
import torch

from ads.comparison import lane_mechanism as lanes
from ads.comparison.highD import traffic_modes as high
from ads.comparison.protocol import seed, sha256
from ads.flow_planner.rounD import fresh_search as ring
from ads.flow_planner.rounD.rollout import clean_before
from diffusion.comparison.case_evidence import Observations, evidence_world
from diffusion.exid_ind.reference import ReferenceSampler
from hierarchical_world_model.exid_ind.curved_world import qualify_background
from normalizing_flow.rounD.conditions import observation, read_events
from process_dataset.shared.source_ranking import folder, freeze


def meta(key):
    return {
        "instance_id": key,
        "policy_seed": 20260926,
        "policy_mode": "final_test",
        "policy_random_id": key,
    }


@lru_cache(None)
def planner(d):
    if d == "rounD":
        return ring.legacy.FlowPlannerCandidate("cuda")
    return lanes.policy(d, "Base")


def run_curves(job):
    d, record, idx, key, draw, reference = job
    if d == "rounD":
        scene = observation(events[key], ring.legacy.graph())[0]
        ref, admission = reference
        reason = "|".join(admission["reasons"])
    else:
        scene = obs.scene(record, idx)[0]
        ref = reference
        admission = qualify_background(
            scene, ref, assets.speed_limit, control=assets.control
        )
        reason = "|".join(
            k
            for k in ("background_collision", "background_offroad")
            if admission.get(k)
        )
        if not admission["initial_legal"]:
            reason = "initial_legal_failed"
    result = {
        "window": key,
        "draw": draw,
        "admitted": admission["qualified"],
        "reason": reason,
        "admission_steps": admission["physical_steps"],
        "algorithm": d,
    }
    if not result["admitted"]:
        return result
    row = meta(f"source-{d}-{key}")
    model = planner(d)
    if d == "rounD":
        w = ring.base.run_ads([(row, scene, ref)], model)[0]
        status = w.summary()
        valid = clean_before(w)
    else:
        entry = (row, scene, ref, None)
        if d == "exiD":
            w, acts = lanes.native.execute(entry, assets, model, mode="final_test")
            assert not any(a["fallback"] for a in acts)
        else:
            w = lanes.vector.rollout([entry], assets, model, mode="final_test")[0]
        status = lanes.original.assess_final_world({}, w, d)
        valid = status["world_valid_prefix"]
    return dict(
        **result,
        clean=valid,
        steps=w.frame,
        collision=status["collision"],
        offroad=status["offroad"],
    )


class Local:
    map = staticmethod(map)


def high_policy(job):
    model, rows = job
    items = [high.s.GeneratedInstance.load(path) for _, path in rows]
    original = high.PURPOSE
    try:
        high.PURPOSE = "final_test"
        for_execution = high.evaluate(
            items, model, high.policy(model, "official"), high.Factory("Emp", 0)
        )
        data = []
        for ep in for_execution:
            env = ep.environment
            valid = not any(
                x["offroad"][1:].any() or x["collision_pairs"][1:, 1:].any()
                for x in env.physics_diagnostics
            )
            data.append(
                {
                    "window": ep.instance.event.source_event_id,
                    "algorithm": model,
                    "clean": valid,
                    "steps": len(env.physics_controls),
                    "collision": ep.info["collision"],
                    "offroad": ep.info["offroad"],
                }
            )
        return data
    finally:
        high.PURPOSE = original


def straight(selected, pool, work):
    from process_dataset.highD import run_risk_construction as source

    bundle, events = source.load_sources()
    sampler, _, _, assets = source.load_world(source.settings())
    lookup = {r.event_id: r for r in events.itertuples()}
    (work / "instances").mkdir(exist_ok=True)
    admissions = []
    cases = []
    with (
        patch.object(source, "EXECUTION", work),
        patch.object(source, "ROLLOUTS_PER_EVENT", 1),
        patch.object(source, "write_json", lambda *a: None),
        patch.object(
            source, "named_stream", lambda *args: seed("highD", "source", args[-1])
        ),
    ):
        for key in selected.window:
            r = source.materialise_source(lookup[key], bundle, sampler, assets, Local())
            q = r["draws"][0]["qualification"] if r["draws"] else {}
            admissions.append(
                {
                    "window": key,
                    "draw": seed("highD", "source", key),
                    "admitted": r["accepted"],
                    "reason": "|".join(r["reasons"]),
                    "admission_steps": q.get("physical_steps", 0),
                }
            )
            if r["accepted"]:
                cases.append((key, r["draws"][0]["path"]))
            if len(admissions) % 50 == 0:
                print("decode", len(admissions), flush=True)
    jobs = [
        (m, cases[k : k + 16])
        for m in ["carl", "diffusion_planner"]
        for k in range(0, len(cases), 16)
    ]
    outcomes = []
    for part in pool.map(high_policy, jobs):
        outcomes.extend(part)
        print("highD", len(outcomes), flush=True)
    table = pd.DataFrame(admissions).merge(
        pd.DataFrame({"algorithm": ["carl", "diffusion_planner"]}), how="cross"
    )
    return table.merge(
        pd.DataFrame(outcomes),
        how="left",
        on=["window", "algorithm"],
        validate="one_to_one",
    )


def run(d, workers):
    global obs, assets, events
    out = folder(d)
    selected = (
        pd.read_csv(out / "selected.csv")
        .drop_duplicates("window")
        .sort_values(["recording_id", "frame"])
    )
    assert sha256(out / "selected.csv") == lanes.read(out / "ranking.json")["roster"]
    if d == "rounD":
        events = {
            r.event_id: r for r in read_events().query("split=='test'").itertuples()
        }
        config, _, _, decoder = ring.legacy.configuration()
    elif d != "highD":
        obs = Observations(d, evidence_world(d))
        assets = lanes.original.world_assets(obs)
    freeze(
        out / "execution.json",
        {
            "roster": sha256(out / "ranking.json"),
            "runner": sha256(Path(__file__)),
            "seed": 20260926,
            "policy": "Base",
            "world": "Emp",
            "draws": 1,
        },
    )
    work = Path("/tmp") / ("source_" + d + "_" + sha256(out / "execution.json")[:12])
    work.mkdir(exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        list(pool.map(int, range(workers)))
        if d == "highD":
            data = straight(selected, pool, work)
        else:
            model = (
                ring.legacy.References("cuda")
                if d == "rounD"
                else ReferenceSampler(obs, torch.device("cuda"))
            )
            records = []
            for k in range(0, len(selected), 32):
                file = work / f"{k}.pkl"
                if not file.exists():
                    cases = list(selected.iloc[k : k + 32].itertuples())
                    draws = [seed(d, "source", r.window) for r in cases]
                    if d == "rounD":
                        proposals = [
                            (
                                f"source-{d}-{r.window}",
                                observation(events[r.window], ring.legacy.graph())[0],
                            )
                            for r in cases
                        ]
                        refs = ring.base.previews(
                            proposals, model, pool, config, decoder
                        )
                    else:
                        scenes = [obs.scene(r.recording_id, r.index)[0] for r in cases]
                        refs = model.draw(scenes, draws)
                    jobs = [
                        (d, r.recording_id, r.index, r.window, s, ref)
                        for r, s, ref in zip(cases, draws, refs, strict=True)
                    ]
                    rows = list(pool.map(run_curves, jobs))
                    pd.to_pickle(rows, file)
                records.extend(pd.read_pickle(file))
                print(d, len(records), flush=True)
            data = pd.DataFrame(records)
    assert not data.duplicated(
        ["algorithm", "window"]
    ).any() and data.steps.notna().equals(data.admitted)
    data["total_wall_s"] = perf_counter() - start
    data.to_csv(out / "outcomes.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
