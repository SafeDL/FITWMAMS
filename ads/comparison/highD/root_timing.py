"""One paired development screen with full generation and execution charges."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.evaluation import WorldEvaluator
from ads.common.instances import GeneratedSource, array_hash
from ads.common.randomness import named_stream
from ads.common.setup import REPO_ROOT, load_policy, load_world
from ads.comparison.highD import challenge_evidence as evidence
from ads.comparison.highD.challenge import ARMS, CACHE, MODELS, reserve
from ads.comparison.highD.reference_risk import ROOT, probe_risk
from ads.diffusion_planner.repair_cohorts import cohort_settings
from ads.failure_search.control_margin import ACTIONS, winner
from hierarchical_world_model.src.scene_geometry import initial_state_geometry
from process_dataset.comparison.refit_evt import challenge_levels

OUT = ROOT / "carl/repair/diagnostics"
RUN = "highD_carl_root_timing"
BLOCKS = 64
WIDTH = 32


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def assess(evaluate, item):
    begin = clock()
    result = evaluate(item)
    rec = result.record
    if (
        not rec["environment_valid"]
        or not rec["numerical_valid"]
        or rec["initial_safety_failure"]
    ):
        raise ValueError("Invalid development case")
    t = clock()
    checks = []
    clean = paired = False
    if result.failure:
        event = item.event
        flags = initial_state_geometry(
            result.states[:-1], event.valid, event.vehicle_dimensions, event.geometry
        )
        clean = not flags.any() and not any(
            np.any(d["crashed"]) or np.any(d["offroad"])
            for d in result.diagnostics[:-1]
        )
        paired = bool(
            np.asarray(result.diagnostics[-1]["collision_pairs"])[0, 1:].any()
        )
        path = CACHE / (item.instance_hash + ".npz")
        if not path.exists():
            item.save(path)
        checks = evidence.check_response(item.instance_hash)
    verified = any(x["verified"] for x in checks)
    strict = (
        verified and clean and rec["physics_steps"] > 1 and (rec["offroad"] or paired)
    )
    return {
        "ads_s": t - begin,
        "verify_s": clock() - t,
        "steps": rec["physics_steps"],
        "witness_steps": sum(x["steps"] for x in checks),
        "violation": result.failure,
        "collision": rec["collision"],
        "offroad": rec["offroad"],
        "strict": strict,
        "contact_root": strict and paired,
        "context": rec["interaction_type"],
        "stream_id": rec["policy_stream_id"],
    }


def main():
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True)
    settings = cohort_settings(RUN)
    seed = settings["master_seed"]
    sampler, factory, evt, assets = load_world(settings)
    evidence.start_worker()
    model = load_policy("carl", REPO_ROOT / MODELS["carl"], device="cuda")
    evaluate = WorldEvaluator(
        model, "carl", factory, evt, purpose="development", seed=seed
    )
    source = GeneratedSource(
        sampler,
        assets,
        master_seed=seed,
        purpose="development",
        stream=named_stream(RUN),
    )
    cutoff = challenge_levels("highD")[-1]
    protected = set()
    for path in [ROOT / "carl/repair/independent/paired.csv"] + [
        ROOT / f"diffusion_planner/repair/independent/{k}_generated.csv"
        for k in ("tail", "natural")
    ]:
        protected.update(
            pd.read_csv(
                path, usecols=["root", "instance_id", "exogenous_sha256"]
            ).values.ravel()
        )
    rows = []
    for block in range(BLOCKS):
        before, physics = source.index, source.generation_physics_steps
        begin = clock()
        batch = source.sample(WIDTH)
        gen = clock() - begin
        for item in batch:
            keys = {
                item.root_sample_id,
                item.instance_hash,
                array_hash(item.event.exogenous_state.as_dict(), {}),
            }
            if protected & keys:
                raise ValueError("Repeated root, realization or instance")
            protected.update(keys)
        t = clock()
        risks = probe_risk(batch)
        highest = risks.argmax()
        risk_s = clock() - t
        t = clock()
        group = pd.DataFrame(
            [reserve(x.event, full_window=True) for x in batch],
            columns=["blocked", "coast_hit_s", "lost_margin"],
        )
        choice, fallback = winner(
            group.assign(
                free=len(ACTIONS) - group.blocked,
                risk_cutoff=cutoff,
                risk=risks,
                draw=np.arange(WIDTH),
            )
        )
        margin_s = clock() - t
        for j in np.roll(np.arange(3), block % 3):
            pos = (0, highest, choice)[j]
            item = batch[pos]
            timing = assess(evaluate, item)
            rank = (0, risk_s, risk_s + margin_s)[j]
            rows.append(
                dict(
                    block=block,
                    arm=ARMS[j],
                    stream=source.stream,
                    draw=item.source_metadata["prior_draw_index"],
                    root=item.root_sample_id,
                    instance=item.instance_hash,
                    risk=risks[pos],
                    fallback=j == 2 and fallback,
                    proposals=source.index - before,
                    admission_steps=source.generation_physics_steps - physics,
                    generation_admission_s=gen,
                    rank_s=rank,
                    total_s=gen + rank + timing["ads_s"] + timing["verify_s"],
                    **timing,
                )
            )
        if block % 8 == 0:
            print(block, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "root_timing.csv", index=False)
    costs = [
        "proposals",
        "admission_steps",
        "steps",
        "witness_steps",
        "generation_admission_s",
        "rank_s",
        "ads_s",
        "verify_s",
        "total_s",
        "violation",
        "strict",
        "contact_root",
        "fallback",
    ]
    result = frame.groupby("arm")[costs].sum()
    result["contexts"] = (
        frame[frame.strict]
        .groupby("arm")
        .context.nunique()
        .reindex(result.index, fill_value=0)
    )
    result["roots_per_hour"] = 3600 * result.strict / result.total_s
    result["roots_per_100k_steps"] = (
        1e5
        * result.strict
        / (result.steps + result.admission_steps + result.witness_steps)
    )
    result.to_csv(OUT / "root_costs.csv")
    print(result.to_string())


if __name__ == "__main__":
    main()
