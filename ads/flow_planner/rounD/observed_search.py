"""Compare equal-cost search strategies using only observable neighbor routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools.artifact_paths import read_experiment_json
from ads.flow_planner.rounD import budgeted_search as base
from ads.flow_planner.rounD.search_focused import FocusedSearch, advance
from ads.flow_planner.rounD.search_gate import run as summarize, verify
from ads.flow_planner.rounD.experiment_paths import OUTPUT
from ads.flow_planner.rounD.search_exclusions import forbidden_identities
from ads.flow_planner.rounD.search_roots import SHARED_COUNT, verify_gates
from ads.flow_planner.rounD.witness_gate import GATE



DEST = OUTPUT / "search" / "observed_routes"
REPETITIONS = base.REPETITIONS


def prepare(destination, device, workers):
    protocol = destination / "experiment.json"
    root_manifest = destination / "shared_roots.json"
    audit = destination / "shared_roots_admission.csv"
    denied = forbidden_identities()
    sources = [Path(__file__), *[base.ROOT / "ads/flow_planner/rounD" / name for name in
               ("budgeted_search.py", "search_focused.py", "search_roots.py", "search_allocation.py")], *denied["sources"]]
    settings = {"witness_gate_sha256": verify_gates()[str(GATE.relative_to(base.ROOT))], "physics_dt_s": .04, "seed": base.SEED,
                "methods": list(base.METHODS), "repetitions": list(REPETITIONS), "roots": SHARED_COUNT,
                "credits_per_arm": base.CREDITS, "road_conflict_forecast": None,
                "cost_allocation": "Concentration-limited terminal allocation with physical step accounting",
                "sources_sha256": {str(p.relative_to(base.ROOT)): base.file_hash(p) for p in sources}}
    if protocol.is_file():
        locked = read_experiment_json(protocol)
        if locked != dict(settings, shared_roots_sha256=base.file_hash(root_manifest), admission_sha256=base.file_hash(audit)):
            raise ValueError("The full observed-route search protocol changed")
        return read_experiment_json(root_manifest)
    folder = destination / "shared"
    folder.mkdir(parents=True, exist_ok=True)
    random = base.np.random.default_rng(base.named_stream(base.SEED, "rounD_observed_route_search_roots"))
    control, _, _, decoder = base.configuration()
    cases, draws = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = base.References(device)
        flow = base.ScenarioSampler("tail", base.graph(), device)
        while len(cases) < SHARED_COUNT:
            if len(draws) > 80 * SHARED_COUNT:
                raise RuntimeError("Insufficient eligible fresh tail roots")
            latents = [base.draw_latents(random) for _ in range(24)]
            scenes = [scene for _, scene in base.decode(flow, latents)]
            identities = [f"observed-root-{len(draws) + i:06d}" for i in range(len(scenes))]
            keys = [None if scene is None else base.physical_key(scene) for scene in scenes]
            ids = [i for i, key in enumerate(keys) if key is not None and key not in denied["physical"]
                   and identities[i] not in denied["external"]]
            checks = dict(zip(ids, base.previews([(identities[i], scenes[i]) for i in ids], model,
                                                 pool, control, decoder), strict=True))
            for i, (identity, key) in enumerate(zip(identities, keys, strict=True)):
                row = {"reference_identity": identity, "physical_key": key, "qualification_steps": 0,
                       "reason": "projection_or_reserved", "selected": False}
                if i in checks:
                    reference, check = checks[i]
                    row.update(qualification_steps=check["physical_steps"], reason=";".join(check["reasons"]))
                    root = base.json_hash(["rounD_observed_search", identity, key])
                    fresh = key not in denied["physical"] and root not in denied["root"]
                    if check["qualified"] and fresh and len(cases) < SHARED_COUNT:
                        item = dict(instance_id=root, root_id=root, physical_key=key, reference_identity=identity,
                                    source="tail", latent=latents[i].to_record())
                        cases.append(base.scene_file(item, scenes[i], reference, folder))
                        row.update(selected=True, root_id=root)
                        denied["physical"].add(key)
                draws.append(row)
            print(f"Observed-route search roots {len(cases)}/{SHARED_COUNT} from {len(draws)}", flush=True)
    base.pd.DataFrame(draws).to_csv(audit, index=False)
    result = {"cases": cases, "shared_admission_steps": sum(row["qualification_steps"] for row in draws)}
    base.write_json(root_manifest, result)
    base.write_json(protocol, dict(settings, shared_roots_sha256=base.file_hash(root_manifest), admission_sha256=base.file_hash(audit)))
    return result



def common(destination, roots, repetition, device, workers):
    protocol = destination / "experiment.json"
    protocol_hash = base.file_hash(protocol)
    path = destination / f"common_{repetition}.json"
    if path.exists():
        data = read_experiment_json(path)
        if data["protocol_sha256"] != protocol_hash:
            raise ValueError("Common observed-route search evidence changed")
        return data
    folder = destination / f"common-{repetition}"
    folder.mkdir(exist_ok=True, parents=True)
    records, known = [], set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        policy = base.FlowPlannerCandidate(device)
        for start in range(0, len(roots["cases"]), 16):
            worlds, entries = base.original(roots["cases"][start:start + 16], policy, repetition)
            batch = base.dispatch(entries, worlds, folder, known, base.WITNESS_CAP * len(entries), pool)
            records.extend(batch)
            known.update(row["outcome_hash"] for row in batch if row["qualified_failure"])
    paid = roots["shared_admission_steps"] + sum(row["ads_steps"] + row["witness_steps"] for row in records)
    if paid >= base.CREDITS:
        raise ValueError("Common root work exhausted the physical budget")
    data = {"protocol_sha256": protocol_hash, "initial_credit_per_arm": paid, "rows": records}
    base.write_json(path, data)
    return data


def execute(destination, method, repetition, device, workers):
    protocol = destination / "experiment.json"
    folder = destination / f"{method}-{repetition}"
    checkpoint = folder / "checkpoint.json"
    table = destination / f"{method}_{repetition}.csv"
    receipt = table.with_name(f"{table.stem}_summary.json")
    completed = receipt.is_file()
    if not completed:
        roots = prepare(destination, device, workers)
        initial = common(destination, roots, repetition, device, workers)
        folder.mkdir(exist_ok=True, parents=True)
    identity = {"protocol_sha256": base.file_hash(protocol), "method": method, "repetition": repetition,
                "shared_evaluation_sha256": base.file_hash(destination / f"common_{repetition}.json")}
    if completed:
        saved = read_experiment_json(receipt)
        if saved["scope"] != identity or saved["outcomes_sha256"] != base.file_hash(table):
            raise ValueError("Completed observed-route search arm changed")
        checkpoint.unlink(missing_ok=True)
        return
    state = FocusedSearch(method, repetition, roots, initial)
    if checkpoint.is_file():
        state.resume(checkpoint, identity)
    control, _, _, decoder = base.configuration()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model, policy = base.References(device), base.FlowPlannerCandidate(device)
        flow = base.ScenarioSampler("tail", base.graph(), device)
        previous = state.cost
        while state.cost < base.CREDITS:
            if state.proposals > 50_000:
                raise RuntimeError("Observed-route search cannot approach its full budget")
            advance(state, flow, model, policy, pool, control, decoder, folder, base.CREDITS)
            if state.cost - previous >= 15000 or state.cost == base.CREDITS:
                state.checkpoint(checkpoint, identity)
                print(f"Observed-route {method} {repetition}: {state.cost}/{base.CREDITS}, {len(state.dedup)} unique", flush=True)
                previous = state.cost
    records = base.pd.DataFrame(state.rows)
    charges = {key: int(records[key].fillna(0).sum()) for key in ("qualification_steps", "ads_steps", "witness_steps")}
    charges["initial_root_admission_steps"] = roots["shared_admission_steps"]
    if sum(charges.values()) != base.CREDITS:
        raise ValueError("Observed-route independent arm does not match the physical budget")
    records.to_csv(table, index=False)
    base.write_json(receipt, {"scope": identity, "outcomes_sha256": base.file_hash(table), "costs": charges,
                              "physical_steps": base.CREDITS, "diversity": base.summaries(state.rows)})
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="verify", choices=("verify", "prepare", "summarize", *base.METHODS))
    parser.add_argument("repetition", nargs="?", type=int, choices=REPETITIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "verify":
        print(verify(DEST)["status"])
    elif args.output is None or args.output.resolve() == DEST:
        parser.error("Supply a separate --output directory to execute a fresh search")
    else:
        output = args.output.resolve()
        if args.action == "prepare":
            prepare(output, args.device, args.workers)
        elif args.action == "summarize":
            summarize(directory=output, repetitions=REPETITIONS, identity=base.file_hash(output / "experiment.json"))
        elif args.repetition is None:
            parser.error("Supply a search repetition")
        else:
            execute(output, args.action, args.repetition, args.device, args.workers)
