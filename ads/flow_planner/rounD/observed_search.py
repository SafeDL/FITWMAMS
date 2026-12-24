"""Compare equal-cost search strategies using only observable neighbor routes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ads.flow_planner.policy import FlowPlannerCandidate
from ads.flow_planner.rounD import budgeted_search as base
from ads.flow_planner.rounD.experiment_paths import OUTPUT
from ads.flow_planner.rounD.initial_states import METHODS, REPETITIONS
from ads.flow_planner.rounD.search_exclusions import forbidden_identities
from ads.flow_planner.rounD.search_focused import FocusedSearch, advance
from ads.flow_planner.rounD.search_gate import run as summarize
from ads.flow_planner.rounD.search_gate import verify
from ads.flow_planner.rounD.search_roots import SHARED_COUNT, verify_gates
from ads.flow_planner.rounD.witness_gate import GATE
from diffusion.rounD.reference import References
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.world_evaluation import graph
from normalizing_flow.rounD.staged_flow import ScenarioSampler
from tools.artifact_paths import read_experiment_json

DEST = OUTPUT / "search" / "observed_routes"


def prepare(destination, device, workers, *, count=SHARED_COUNT):
    protocol = destination / "experiment.json"
    root_manifest = destination / "shared_roots.json"
    audit = destination / "shared_roots_admission.csv"
    denied = forbidden_identities()
    sources = [
        Path(__file__),
        *[
            base.ROOT / "ads/flow_planner/rounD" / name
            for name in (
                "budgeted_search.py",
                "search_focused.py",
                "search_roots.py",
                "search_allocation.py",
            )
        ],
        *denied["sources"],
    ]
    settings = {
        "witness_gate_sha256": verify_gates()[str(GATE.relative_to(base.ROOT))],
        "physics_dt_s": 0.04,
        "seed": base.SEED,
        "methods": list(METHODS),
        "repetitions": list(REPETITIONS),
        "roots": count,
        "credits_per_arm": base.CREDITS,
        "road_conflict_forecast": None,
        "cost_allocation": "Concentration-limited terminal allocation with physical step accounting",
        "sources_sha256": {
            str(p.relative_to(base.ROOT)): base.file_hash(p) for p in sources
        },
    }
    if protocol.is_file():
        locked = read_experiment_json(protocol)
        if locked != dict(
            settings,
            shared_roots_sha256=base.file_hash(root_manifest),
            admission_sha256=base.file_hash(audit),
        ):
            raise ValueError("The full observed-route search protocol changed")
        return read_experiment_json(root_manifest)
    folder = destination / "shared"
    folder.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(
        base.named_stream(base.SEED, "rounD_observed_route_search_roots")
    )
    control, _, _, decoder = configuration()
    cases, draws = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model = References(device)
        flow = ScenarioSampler("tail", graph(), device)
        while len(cases) < count:
            if len(draws) > 80 * count:
                raise RuntimeError("Insufficient eligible fresh tail roots")
            latents = [base.draw_latents(random) for _ in range(24)]
            scenes = [scene for _, scene in base.decode(flow, latents)]
            identities = [
                f"observed-root-{len(draws) + i:06d}" for i in range(len(scenes))
            ]
            keys = [
                None if scene is None else base.physical_key(scene) for scene in scenes
            ]
            ids = [
                i
                for i, key in enumerate(keys)
                if key is not None
                and key not in denied["physical"]
                and identities[i] not in denied["external"]
            ]
            checks = dict(
                zip(
                    ids,
                    base.previews(
                        [(identities[i], scenes[i]) for i in ids],
                        model,
                        pool,
                        control,
                        decoder,
                    ),
                    strict=True,
                )
            )
            for i, (identity, key) in enumerate(zip(identities, keys, strict=True)):
                row = {
                    "reference_identity": identity,
                    "physical_key": key,
                    "qualification_steps": 0,
                    "reason": "projection_or_reserved",
                    "selected": False,
                }
                if i in checks:
                    reference, check = checks[i]
                    row.update(
                        qualification_steps=check["physical_steps"],
                        reason=";".join(check["reasons"]),
                    )
                    root = base.json_hash(["rounD_observed_search", identity, key])
                    fresh = key not in denied["physical"] and root not in denied["root"]
                    if check["qualified"] and fresh and len(cases) < count:
                        item = {
                            "instance_id": root,
                            "root_id": root,
                            "physical_key": key,
                            "reference_identity": identity,
                            "source": "tail",
                            "latent": latents[i].to_record(),
                        }
                        cases.append(
                            base.scene_file(item, scenes[i], reference, folder)
                        )
                        row.update(selected=True, root_id=root)
                        denied["physical"].add(key)
                draws.append(row)
            print(
                f"Observed-route search roots {len(cases)}/{count} from {len(draws)}",
                flush=True,
            )
    pd.DataFrame(draws).to_csv(audit, index=False)
    result = {
        "cases": cases,
        "shared_admission_steps": sum(row["qualification_steps"] for row in draws),
    }
    base.write_json(root_manifest, result)
    base.write_json(
        protocol,
        dict(
            settings,
            shared_roots_sha256=base.file_hash(root_manifest),
            admission_sha256=base.file_hash(audit),
        ),
    )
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
        policy = FlowPlannerCandidate(device)
        for start in range(0, len(roots["cases"]), 16):
            worlds, entries = base.original(
                roots["cases"][start : start + 16], policy, repetition
            )
            batch = base.dispatch(
                entries, worlds, folder, known, base.WITNESS_CAP * len(entries), pool
            )
            records.extend(batch)
            known.update(
                row["outcome_hash"] for row in batch if row["qualified_failure"]
            )
    paid = roots["shared_admission_steps"] + sum(
        row["ads_steps"] + row["witness_steps"] for row in records
    )
    if paid >= base.CREDITS:
        raise ValueError("Common root work exhausted the physical budget")
    data = {
        "protocol_sha256": protocol_hash,
        "initial_credit_per_arm": paid,
        "rows": records,
    }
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
    identity = {
        "protocol_sha256": base.file_hash(protocol),
        "method": method,
        "repetition": repetition,
        "shared_evaluation_sha256": base.file_hash(
            destination / f"common_{repetition}.json"
        ),
    }
    if completed:
        saved = read_experiment_json(receipt)
        if saved["scope"] != identity or saved["outcomes_sha256"] != base.file_hash(
            table
        ):
            raise ValueError("Completed observed-route search arm changed")
        checkpoint.unlink(missing_ok=True)
        return
    state = FocusedSearch(method, repetition, roots, initial)
    if checkpoint.is_file():
        state.resume(checkpoint, identity)
    control, _, _, decoder = configuration()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(int, range(workers)))
        model, policy = References(device), FlowPlannerCandidate(device)
        flow = ScenarioSampler("tail", graph(), device)
        previous = state.cost
        while state.cost < base.CREDITS:
            if state.proposals > 50_000:
                raise RuntimeError(
                    "Observed-route search cannot approach its full budget"
                )
            advance(
                state, flow, model, policy, pool, control, decoder, folder, base.CREDITS
            )
            if state.cost - previous >= 15000 or state.cost == base.CREDITS:
                state.checkpoint(checkpoint, identity)
                print(
                    f"Observed-route {method} {repetition}: {state.cost}/{base.CREDITS}, {len(state.dedup)} unique",
                    flush=True,
                )
                previous = state.cost
    records = pd.DataFrame(state.rows)
    charges = {
        key: int(records[key].fillna(0).sum())
        for key in ("qualification_steps", "ads_steps", "witness_steps")
    }
    charges["initial_root_admission_steps"] = roots["shared_admission_steps"]
    if sum(charges.values()) != base.CREDITS:
        raise ValueError(
            "Observed-route independent arm does not match the physical budget"
        )
    records.to_csv(table, index=False)
    base.write_json(
        receipt,
        {
            "scope": identity,
            "outcomes_sha256": base.file_hash(table),
            "costs": charges,
            "physical_steps": base.CREDITS,
            "diversity": base.summaries(state.rows),
        },
    )
    checkpoint.unlink(missing_ok=True)


def receipts():
    """Check the release gate and report the surviving receipts' internal provenance separately."""
    gate = verify(DEST)
    if len(gate["arm_receipts_sha256"]) != len(METHODS) * len(REPETITIONS):
        raise ValueError("Incomplete release receipt list")
    costs = pd.read_csv(DEST / "equal_cost_summary.csv").set_index(
        ["method", "repetition", "endpoint"]
    )
    audit = []
    for repetition in REPETITIONS:
        for method in METHODS:
            name = f"{method}_{repetition}_summary.json"
            if name not in gate["arm_receipts_sha256"]:
                raise ValueError(f"Unregistered historical receipt {name}")
            receipt = read_experiment_json(DEST / name)
            for row in receipt["diversity"]:
                expected = costs.loc[method, repetition, row["endpoint"]]
                for k, value in {**receipt["costs"], **row}.items():
                    if k != "endpoint" and not np.isclose(
                        expected[k], value, rtol=0, atol=1e-12
                    ):
                        raise ValueError(f"Different {k} in receipt {name}")
            scope = receipt["scope"]
            match = scope["protocol_sha256"] == base.file_hash(DEST / "experiment.json")
            audit.append(
                dict(
                    **scope,
                    protocol_matches=match,
                    receipt_digest_verified=True,
                    steps=receipt["physical_steps"],
                    **receipt["costs"],
                )
            )
            if (
                scope["method"] != method
                or scope["repetition"] != repetition
                or receipt["physical_steps"] != base.CREDITS
                or sum(receipt["costs"].values()) != base.CREDITS
            ):
                raise ValueError("Historical arm receipt mismatch")
    print("Historical gate:", gate["status"])
    print(
        "Historical protocol matches:",
        sum(r["protocol_matches"] for r in audit),
        "/",
        len(audit),
    )
    return pd.DataFrame(audit)


def replay(device, workers):
    """Exercise intake, shared ADS execution and a new adaptive batch outside the release."""
    receipts().to_csv(OUTPUT / "search/receipt_audit.csv", index=False)
    with TemporaryDirectory() as work:
        folder = Path(work)
        roots = prepare(folder, device, workers, count=8)
        initial = common(folder, roots, REPETITIONS[0], device, workers)
        state = FocusedSearch("equal_cost_adaptive", REPETITIONS[0], roots, initial)
        control, _, _, decoder = configuration()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(int, range(workers)))
            advance(
                state,
                ScenarioSampler("tail", graph(), device),
                References(device),
                FlowPlannerCandidate(device),
                pool,
                control,
                decoder,
                folder,
                base.CREDITS,
            )
        table = pd.DataFrame(state.rows)
        charges = (
            table[["qualification_steps", "ads_steps", "witness_steps"]]
            .fillna(0)
            .sum()
            .sum()
        )
        if (
            state.cost != charges + roots["shared_admission_steps"]
            or state.cost <= initial["initial_credit_per_arm"]
        ):
            raise ValueError("Small replay failed to account for executed proposals")
        table["shared_admission_steps_total"] = roots["shared_admission_steps"]
        table["total_paid"] = state.cost
        table.drop(columns=["latent", "directory"], errors="ignore").to_csv(
            OUTPUT / "search/replay.csv", index=False
        )
        print(f"Checked nine receipts, replayed {len(table)} rows, {state.cost} steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="verify",
        choices=("verify", "replay", "prepare", "summarize", *METHODS),
    )
    parser.add_argument("repetition", nargs="?", type=int, choices=REPETITIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "verify":
        receipts()
    elif args.action == "replay":
        replay(args.device, args.workers)
    elif args.output is None or args.output.resolve() == DEST:
        parser.error("Supply a separate --output directory to execute a fresh search")
    else:
        output = args.output.resolve()
        if args.action == "prepare":
            prepare(output, args.device, args.workers)
        elif args.action == "summarize":
            summarize(
                directory=output,
                repetitions=REPETITIONS,
                identity=base.file_hash(output / "experiment.json"),
            )
        elif args.repetition is None:
            parser.error("Supply a search repetition")
        else:
            execute(output, args.action, args.repetition, args.device, args.workers)
