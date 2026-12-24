"""Seal and execute the inD VectorPlanner independent paired test."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common.cross_domain_admission import (
    ENDPOINTS,
    atomic_json,
    content_digest,
    locked,
    root_digest,
)
from ads.common.cross_domain_evaluate import assess_final_world
from ads.common.native_policy_evaluation import context, target_lane_context
from ads.common.new_ads_admission import world_assets
from ads.vector_planner.inD import (
    admission,
    conditional,
    data,
    development,
    isolation,
    model,
    panels,
    repair,
    search,
)
from ads.vector_planner.inD.world import rollout
from hierarchical_world_model.exid_ind.curved_qualification import (
    encode_scene,
    restore_scene,
)
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, recorded_protocol, resolve_artifact_path

ROOT = development.EVALUATION
RECORDING_PANEL = data.COHORTS / "recorded_panel.json"
RELEASE = development.OUTPUT / "release.json"
PRIOR_PANEL = data.PRIOR / "sealed_panel.json"
PRIOR_DEVELOPMENT = data.PRIOR / "exposed_identities.csv"
PRIOR_GENERATED_PANELS = {
    "prior_single_layer_independent_panel": (
        "86f1bf999f25903defd483eeccd99db4f1be566f90fbd4d7aa44823a7e1cbdac",
        "fcf0360decb342e63228f05b8c8e6b7f13b75735e1f6dd897ac4e945dcc4b201",
    ),
    "prior_sector_rear5_independent_panel": (
        "5b31d4577eb1506bcbc04a2bd9d6163ab1f8a8c1256a59372e113220f3c84e02",
        "d436022c7bafa797e94d96a04944a734106ca8c5bb7d2ab601e65144fd8c9e69",
    ),
    "prior_tail_safe_conditional_independent_panel": (
        "2981175c5b1c3a0ef3817aeeda173ac881498e5c3f0f545163f682b493f3ea82",
        "efdf9aff4ede8e8434d12b223948158933703f50dbf4c1b785579ce5e40b4249",
    ),
}
PRIOR_GENERATED_PER_PANEL = 10_000
PRIOR_GENERATED_COUNT = PRIOR_GENERATED_PER_PANEL * len(PRIOR_GENERATED_PANELS)
PRIOR_RECORDED_VECTORPLANNER_ROUNDS = 3
PRIOR_RECORDED_VECTORPLANNER_ARMS = 7 * PRIOR_RECORDED_VECTORPLANNER_ROUNDS
PANEL_STREAM = "evaluation_causal_pace"
SIZES = dict(tail=5000, natural=5000, recorded=1813)
KEYS = ("instance_id", *isolation.KEYS, "source")
BATCH = 16
MODE = "final_test"


def approval():
    release = development.verify_release()
    if release["status"] != "weights_frozen":
        raise ValueError("Independent qualification requires all five development gates")
    return release["selected_update"]


def recorded_rows(obs):
    rows = data.read(RECORDING_PANEL)["rows"]
    roster = obs.windows.query("slot_index >= 0 and split == 'test'")
    identity = ["recording_id", "slot_index", "ego_id", "frame"]
    if (len(rows) != SIZES["recorded"] or roster.recording_id.nunique() != 6
            or {tuple(row[k] for k in identity) for row in rows}
            != set(roster[identity].itertuples(index=False, name=None))):
        raise ValueError("Expected all executable windows from six held-out recordings")
    for row in rows:
        recording = row["recording_id"]
        scene, *_ = obs.scene(recording, row["slot_index"])
        if (obs.split["recordings"][str(recording)]["split"] != "test" or row["source"] != "recorded"
                or row["root_sha256"] != root_digest(encode_scene(scene))
                or row["exogenous_sha256"] != content_digest(["observed", "inD", row["instance_id"]])):
            raise ValueError(f"Recorded identity differs from the held source: {row['instance_id']}")
    return rows


def historical_executions(path):
    table = pd.read_csv(path, dtype=str)
    identities = ["instance_id", *isolation.KEYS]
    for ledger, (panel_hash, identity_hash) in PRIOR_GENERATED_PANELS.items():
        prior = table.loc[table.ledger.eq(ledger)]
        archived = list(prior[identities].itertuples(index=False, name=None))
        if (len(prior) != PRIOR_GENERATED_PER_PANEL or not prior.ledger_sha256.eq(panel_hash).all()
                or prior[identities].isna().any().any() or content_digest(sorted(archived)) != identity_hash):
            raise ValueError(f"{ledger} must exclude all {PRIOR_GENERATED_PER_PANEL:,} verified generated identities")
    past_panels = table.loc[table.ledger.isin(PRIOR_GENERATED_PANELS), identities]
    if (past_panels.nunique() != PRIOR_GENERATED_COUNT).any():
        raise ValueError("Historical independent panels must have separate roots, exogenous streams and instances")
    return table[list(isolation.KEYS)].to_dict("records")


def exclusion_history(recorded):
    acquisition = data.read(search.ROOT / "verification.json")
    if (acquisition["base_decision_sha256"] != sha256(search.BASE)
            or acquisition["excluded_identity_overlap"] != 0 or not acquisition["pool_gate_passed"]):
        raise ValueError("Independent qualification requires the audited current search")
    files = [isolation.REGISTRY, RECORDING_PANEL, RELEASE, search.ROOT / "verification.json",
             PRIOR_PANEL, PRIOR_DEVELOPMENT]
    older = search.ROOT / "historical_executions.csv"
    rows = [*data.read(isolation.REGISTRY)["identities"], *recorded]
    rows.extend(row for cohort in data.read(PRIOR_PANEL)["panels"].values() for row in cohort)
    rows.extend(pd.read_csv(PRIOR_DEVELOPMENT, usecols=isolation.KEYS).to_dict("records"))
    rows.extend(historical_executions(older))
    files.append(older)
    for name, evidence in sorted(acquisition["ledgers"].items()):
        ledger = search.ROOT / name / "outcomes.csv"
        if sha256(ledger) != evidence["ledger"]:
            raise ValueError(f"Historical search ledger changed: {name}")
        table = pd.read_csv(ledger, usecols=[*isolation.KEYS, "physical_steps"])
        rows.extend(table.loc[table.physical_steps.gt(0), list(isolation.KEYS)].to_dict("records"))
        files.append(ledger)
    tail_keep = None
    for name in ("keep", "tail_keep", "development"):
        folder = panels.REPAIR / name
        cohorts = panels.panel_rows(folder)
        if name == "tail_keep":
            tail_keep = cohorts["tail"]
        else:
            for cohort in cohorts.values():
                rows.extend(cohort)
        files.append(folder / "panel.json")
    excluded = isolation.identity_sets(rows)
    if len(tail_keep) != panels.KEEP_SIZE:
        raise ValueError("Independent qualification requires the full Tail-Safe allocation")
    panels.add_exclusions(tail_keep, excluded)
    return files, excluded


def seal(device, workers):
    step = approval()
    if (ROOT / "seal.json").exists():
        open_seal()
        return
    obs = data.Observations("inD", data.WORLD)
    recorded = recorded_rows(obs)
    split = data.read(data.WORLD / "recording_split.json")
    split_path = data.WORLD / "recording_split.json"
    recordings = sorted({row["recording_id"] for row in recorded})
    if any(split["recordings"][str(recording)]["split"] != "test" for recording in recordings):
        raise ValueError("Independent test contains a recording outside the frozen Test split")
    files, excluded = exclusion_history(recorded)
    reserved = [len(ids) for ids in excluded]
    panels.generate(PANEL_STREAM, ROOT, SIZES["tail"], panels.KINDS, files, excluded, device, workers)
    atomic_json(ROOT / "seal.json", dict(
        dataset="inD", planner="VectorPlanner", selected_update=step, cohorts=SIZES,
        generated_panel_sha256=sha256(ROOT / "panel.json"), world_sha256=sha256(panels.WORLD_FREEZE),
        source_sha256={str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in files},
        reserved_counts=dict(zip(isolation.KEYS, reserved, strict=True)),
        policy_executions_before_seal=0, shared_inference_shield=False,
        recorded_split_sha256=sha256(split_path), recorded_recordings=recordings,
        recorded_prior_external_executions=data.read(RECORDING_PANEL)["previously_evaluated_recorded_windows"],
        recorded_prior_vectorplanner_rounds=PRIOR_RECORDED_VECTORPLANNER_ROUNDS,
        recorded_prior_vectorplanner_rollouts=PRIOR_RECORDED_VECTORPLANNER_ARMS * len(recorded),
        prior_generated_panel_sha256={ledger: panel_hash for ledger, (panel_hash, _) in PRIOR_GENERATED_PANELS.items()},
        prior_generated_exclusions=PRIOR_GENERATED_COUNT,
    ))


def open_seal():
    step = approval()
    receipt = data.read(ROOT / "seal.json")
    if (receipt["dataset"] != "inD" or receipt["selected_update"] != step
            or receipt["cohorts"] != SIZES or receipt["policy_executions_before_seal"]
            or receipt["shared_inference_shield"] or receipt["world_sha256"] != sha256(panels.WORLD_FREEZE)
            or receipt["prior_generated_panel_sha256"]
            != {ledger: panel_hash for ledger, (panel_hash, _) in PRIOR_GENERATED_PANELS.items()}
            or receipt["prior_generated_exclusions"] != PRIOR_GENERATED_COUNT
            or receipt["recorded_prior_vectorplanner_rounds"] != PRIOR_RECORDED_VECTORPLANNER_ROUNDS
            or receipt["recorded_prior_vectorplanner_rollouts"] != PRIOR_RECORDED_VECTORPLANNER_ARMS * SIZES["recorded"]
            or receipt["recorded_prior_external_executions"]
            != data.read(RECORDING_PANEL)["previously_evaluated_recorded_windows"]
            or receipt["recorded_split_sha256"] != sha256(data.WORLD / "recording_split.json")
            or receipt["generated_panel_sha256"] != sha256(ROOT / "panel.json")
            or any(sha256(resolve_artifact_path(name, base=PROJECT_ROOT)) != digest for name, digest in receipt["source_sha256"].items())):
        raise ValueError("Independent seal or exclusions differ from allocation")
    generated = panels.panel_rows(ROOT)
    if {source: len(rows) for source, rows in generated.items()} != {k: SIZES[k] for k in panels.KINDS}:
        raise ValueError("Generated cohort allocation differs from the seal")
    recorded = data.read(RECORDING_PANEL)["rows"]
    if sorted({row["recording_id"] for row in recorded}) != receipt["recorded_recordings"]:
        raise ValueError("Recorded test roster differs from the seal")
    return step, {**generated, "recorded": recorded}


def arm_folder(seed, arm):
    return ROOT / ("Base" if arm == repair.ARMS[0] else str(seed)) / arm


def approved_checkpoint(seed, step, arm):
    if arm != repair.ARMS[0] and seed != SEED:
        main = data.read(panels.REPAIR / str(SEED) / "protocol.json")
        supplemental = data.read(panels.REPAIR / str(seed) / "protocol.json")
        stochastic = {"seed", "batch_schedule_sha256"}
        if ({k: v for k, v in main.items() if k not in stochastic}
                != {k: v for k, v in supplemental.items() if k not in stochastic}):
            raise ValueError("Supplemental seed diverges from the selected main-seed training protocol")
    return development.candidate(seed, step, arm)


def entry(obs, kind, row, reference):
    if kind == "recorded":
        return admission.entry(obs, row)
    graph = obs.graph_for_topology(row["scene"]["topology"])
    scene = restore_scene(graph, row["scene"])
    meta = {k: row[k] for k in ("instance_id", *isolation.KEYS, "reference_seed", "reference_event_risk")}
    meta.update(source=kind, eligible=True, site_id=graph.spec.site, variant=graph.spec.variant)
    return meta, scene, reference[:len(scene.route_keys)], None


def evidence(meta, world):
    row = assess_final_world(meta, world, "inD")
    source_context = context(meta, world, "inD")
    return dict(row, fallback=0, first_contact_frame=int(world.first_contact_frame[0]),
                first_offroad_frame=int(world.first_offroad_frame[0]), neighbor_context=source_context,
                target_lane_context=target_lane_context(world, "inD", source_context))


def expected_rows(rows, kind):
    return pd.DataFrame({**{key: row[key] for key in KEYS[:-1]}, "source": kind} for row in rows)


def check_table(table, rows, kind, fingerprint):
    keys = list(KEYS)
    if (not table[keys].equals(expected_rows(rows, kind))
            or not table.protocol.eq(fingerprint).all()
            or not table.fallback.eq(0).all()
            or not all(table[key].isin((True, False)).all() for key in ENDPOINTS)
            or not table.violation.eq(table.collision | table.offroad).all()):
        raise ValueError(f"Invalid or incomplete execution evidence for {kind}")


def evaluate(seed, arm, device, shard, shards):
    if not 0 <= shard < shards or (arm == repair.ARMS[0] and seed != SEED):
        raise ValueError("Invalid worker partition or Base training seed")
    step, cohorts = open_seal()
    checkpoint = approved_checkpoint(seed, step, arm)
    folder = arm_folder(seed, arm)
    protocol = dict(seed=seed, arm=arm, weights_sha256=sha256(checkpoint), seal_sha256=sha256(ROOT / "seal.json"),
                    runtime_sha256={f.name: sha256(f) for f in map(Path, (__file__, rollout.__code__.co_filename,
                                                                        model.__file__, conditional.__file__))},
                    device=device, batch=BATCH, mode=MODE, physics_hz=25, policy_hz=5)
    path = folder / "protocol.json"
    protocol = recorded_protocol(path, protocol, dataset="inD", source_files={"independent.py": __file__})
    atomic_json(path, protocol)
    fingerprint = content_digest(protocol)
    obs = data.Observations("inD", data.WORLD)
    assets = world_assets(obs)
    policy = conditional.load_policy(device, checkpoint)
    with (np.load(ROOT / "references.npz", allow_pickle=False) as archive,
          locked(folder / f".shard-{shard}-{shards}.lock")):
        for kind, rows in cohorts.items():
            refs = archive[kind] if kind in panels.KINDS else [None] * len(rows)
            for index, start in enumerate(range(0, len(rows), BATCH)):
                if index % shards != shard:
                    continue
                batch = rows[start:start + BATCH]
                target = folder / kind / f"{start:05d}.csv"
                with locked(target.with_suffix(".lock")):
                    if target.exists():
                        check_table(pd.read_csv(target), batch, kind, fingerprint)
                        continue
                    entries = [entry(obs, kind, meta, ref)
                               for meta, ref in zip(batch, refs[start:start + BATCH], strict=True)]
                    worlds = rollout(entries, assets, policy, mode=MODE)
                    table = pd.DataFrame(evidence(meta, world)
                                         for (meta, *_), world in zip(entries, worlds, strict=True))
                    table["protocol"] = fingerprint
                    check_table(table, batch, kind, fingerprint)
                    part = target.with_suffix(".part")
                    table.to_csv(part, index=False)
                    part.replace(target)
                if index % (shards * 8) == shard:
                    print(seed, arm, kind, start + len(batch), "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "execute"))
    parser.add_argument("--arm", choices=repair.ARMS, default=repair.ARMS[0])
    parser.add_argument("--seed", type=int, choices=repair.SEEDS, default=SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "seal":
        approval()
        with locked(ROOT / ".seal.lock"):
            seal(args.device, args.workers)
    else:
        evaluate(args.seed, args.arm, args.device, args.shard, args.shards)
