"""Disjoint observed-route search rounds with one shared initial execution per round."""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ads.common.new_ads_cases import freeze
from ads.comparison.protocol import TABLES, seed, sha256
from ads.flow_planner.rounD import elite_search as elite
from ads.flow_planner.rounD import observed_search as legacy
from ads.flow_planner.rounD.experiment_paths import FROZEN, OUTPUT, ROOT
from ads.flow_planner.rounD.root_pool import deployment
from ads.flow_planner.rounD.search_exclusions import forbidden_identities
from ads.flow_planner.rounD.search_focused import advance

base = legacy.base
DEST = OUTPUT / "search/fresh"
METHODS = ("uniform_subset", "cem", "equal_cost_adaptive")
FIELDS = {
    "root": "root_id",
    "physical": "physical_key",
    "external": "reference_identity",
}


def exclusions(round_no, *, exclude_tree=None):
    deny = forbidden_identities()
    hashes = set()
    extra = set()
    files = {}
    for p in sorted(OUTPUT.parent.rglob("*")):
        if (
            p.suffix not in (".json", ".csv")
            or (exclude_tree is not None and exclude_tree in p.parents)
            or DEST in p.parents
            or "mechanism" in p.parts
        ):
            continue
        raw = p.read_bytes()
        hashes.update(
            s.decode()
            for s in re.findall(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", raw)
        )
        extra.update(
            s.decode()
            for s in re.findall(rb'"reference_identity"\s*:\s*"([^"]+)"', raw)
        )
        files[str(p)] = sha256(p)
    for field in FIELDS:
        deny[field].update(hashes)
    deny["external"].update(extra)
    for i in range(round_no):
        p = DEST / str(i) / "identities.csv"
        files[str(p)] = sha256(p)
        data = pd.read_csv(p)
        for k, v in FIELDS.items():
            deny[k].update(data[v].dropna())
    return deny, base.json_hash(files)


def prepare(dest, label, count, deny, pool, model, flow, control, decoder):
    folder = dest / "shared"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed("rounD", label, "roots"))
    cases, draws = [], []
    seen = set()
    while len(cases) < count:
        if len(draws) >= 20000:
            raise ValueError("admission limit")
        latents = [base.draw_latents(rng) for _ in range(min(24, 20000 - len(draws)))]
        block = []
        for latent, (_, scene) in zip(latents, base.decode(flow, latents), strict=True):
            identity = f"{label}-{len(draws)}"
            key = base.physical_key(scene) if scene is not None else None
            root = base.json_hash([label, identity, key])
            row = dict(
                reference_identity=identity,
                root_id=root,
                physical_key=key,
                selected=False,
                reason="projection" if key is None else "reserved",
                qualification_steps=0,
            )
            draws.append(row)
            if (
                not key
                or key in deny["physical"]
                or key in seen
                or root in deny["root"]
                or identity in deny["external"]
            ):
                continue
            seen.add(key)
            block.append((row, scene, latent))
        checks = base.previews(
            [(r["reference_identity"], s) for r, s, _ in block],
            model,
            pool,
            control,
            decoder,
        )
        for (row, scene, latent), (ref, check) in zip(block, checks, strict=True):
            row.update(
                qualification_steps=check["physical_steps"],
                reason=";".join(check["reasons"]),
            )
            if check["qualified"] and len(cases) < count:
                item = dict(
                    instance_id=row["root_id"],
                    source="tail",
                    latent=latent.to_record(),
                    **{v: row[v] for v in FIELDS.values()},
                )
                cases.append(base.scene_file(item, scene, ref, folder))
                row["selected"] = True
            elif check["qualified"]:
                row["reason"] = "quota"
        print(label, len(cases), len(draws), flush=True)
    pd.DataFrame(draws).to_csv(dest / "admission.csv", index=False)
    result = dict(
        cases=cases, shared_admission_steps=sum(d["qualification_steps"] for d in draws)
    )
    freeze(dest / "roots.json", result)
    return result


def validate(rows, roots, common, deny, repetition):
    cost = roots["shared_admission_steps"]
    executed = []
    for j, r in enumerate(rows):
        cost += sum(
            r.get(k, 0) for k in ("qualification_steps", "ads_steps", "witness_steps")
        )
        if any(r.get(v) in deny[k] for k, v in FIELDS.items()):
            raise ValueError("reservation")
        if j < 80:
            if any(r[k] != v for k, v in common["rows"][j].items()):
                raise ValueError("shared execution")
        elif r["parent"] is not None:
            parent = executed[r["parent"]]
            if (
                r["root_id"] != parent["root_id"]
                or r["policy_random_id"] != parent["policy_random_id"]
            ):
                raise ValueError("ancestry")
            if (
                r["operator"] not in ("joint", "reference")
                and r["reference_identity"] != parent["reference_identity"]
            ):
                raise ValueError("stream")
        elif r["operator"] != "independent":
            raise ValueError("fresh")
        if r["result"] == "executed":
            if r["policy_seed"] != base.named_stream(
                base.SEED, "rounD_paired_search", repetition
            ):
                raise ValueError("seed")
            executed.append(r)
        if r["qualified_failure"]:
            folder = Path(r["directory"])
            if (
                r["witness_sha256"] != sha256(folder / "verified_witness.npz")
                or r["targets_sha256"] != sha256(folder / "correction.npz")
                or not r["witness_steps"]
            ):
                raise ValueError("proof")
    if cost != base.CREDITS:
        raise ValueError(cost)


def run(i):
    dest = DEST / str(i)
    repetition = seed("rounD", "search", i)
    deny, scope = exclusions(i)
    sources = [
        Path(__file__),
        Path(elite.__file__),
        Path(legacy.__file__),
        TABLES / "safety_protocol.json",
        ROOT / "results/normalizing_flow/rounD/tail_staged_flow.pt",
        ROOT / "results/diffusion/rounD/reference_diffusion.pt",
        *sorted((FROZEN / "world_assets").glob("*.json")),
    ]
    sources.extend(
        Path(base.__file__).parent / name
        for name in (
            "budgeted_search.py",
            "search_focused.py",
            "search_allocation.py",
            "observed_witness.py",
            "search_roots.py",
            "root_pool.py",
            "initial_states.py",
        )
    )
    control = elite.control()
    elapsed = control.pop("seconds")
    freeze(
        dest / "experiment.json",
        dict(
            seed=repetition,
            round=i,
            methods=list(METHODS),
            inputs={str(p): sha256(p) for p in sources},
            gates=legacy.verify_gates(),
            deployment=deployment(),
            history=scope,
            elite=control,
            reference="O’Kelly et al. NeurIPS 2018, CE proposal adaptation only; closed-loop discovery score, no probability weights",
        ),
    )
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(int, range(5)))
        config, _, _, decoder = legacy.configuration()
        model = legacy.References("cuda")
        flow = legacy.ScenarioSampler("tail", legacy.graph(), "cuda")
        roots = prepare(
            dest, f"fresh-round-{i}", 80, deny, pool, model, flow, config, decoder
        )
        common = legacy.common(dest, roots, repetition, "cuda", 5)
        shared = perf_counter() - start
        policy = legacy.FlowPlannerCandidate("cuda")
        results, identities = [], []
        for method in METHODS:
            started = perf_counter()
            path = dest / method
            path.mkdir(exist_ok=True)
            state = elite.Search(method, repetition, roots, common, deny)
            while state.cost < base.CREDITS:
                before = len(state.rows)
                advance(
                    state,
                    flow,
                    model,
                    policy,
                    pool,
                    config,
                    decoder,
                    path,
                    base.CREDITS,
                )
                state.feedback(state.rows[before:])
                if state.proposals > 50000:
                    raise RuntimeError(method)
                if state.proposals % 120 == 0:
                    print(i, method, state.cost, flush=True)
            seconds = perf_counter() - started
            validate(state.rows, roots, common, deny, repetition)
            t = pd.DataFrame(state.rows)
            if method == METHODS[0]:
                first = state.rows[:92]
            if state.elite:
                if [
                    {k: v for k, v in r.items() if k != "directory"}
                    for r in state.rows[:92]
                ] != [{k: v for k, v in r.items() if k != "directory"} for r in first]:
                    raise ValueError("first uniform batch")
                pd.DataFrame(state.elite.history).to_csv(
                    dest / "updates.csv", index=False
                )
            identities.append(t[list(FIELDS.values())])
            ledger = dest / f"{method}.csv"
            t.drop(columns="latent").to_csv(ledger, index=False)
            q = t[t.qualified_failure]
            initial = set(t.root_id.iloc[:80])
            summary = base.summaries(state.rows)[-1]
            results.append(
                dict(
                    round=i,
                    method=method,
                    **summary,
                    initial_roots=q[q.root_id.isin(initial)].root_id.nunique(),
                    new_roots=q[~q.root_id.isin(initial)].root_id.nunique(),
                    new_attempts=t.operator.eq("independent").sum(),
                    collisions=q.failure_type.eq("collision").sum(),
                    offroad=q.failure_type.eq("pure_offroad").sum(),
                    attempts=state.proposals,
                    rejected=t.result.ne("executed").sum(),
                    shared_seconds=shared if method == METHODS[0] else 0.0,
                    seconds=seconds,
                    update_s=state.elite.seconds if state.elite else 0.0,
                    control_s=elapsed if state.elite else 0.0,
                    physical_steps=state.cost,
                    initial_admission=roots["shared_admission_steps"],
                    ledger=sha256(ledger),
                    **{
                        k: t[k].sum()
                        for k in ("qualification_steps", "ads_steps", "witness_steps")
                    },
                )
            )
            print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(dest / "round.csv", index=False)
    pd.concat(identities).drop_duplicates().to_csv(dest / "identities.csv", index=False)


if __name__ == "__main__":
    for i in range(3):
        if not (DEST / str(i) / "identities.csv").exists():
            run(i)
