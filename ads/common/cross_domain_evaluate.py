"""Evaluate three matched frozen weights on development or sealed independent data."""

import argparse
import json
from itertools import chain, islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common import policy_directory
from ads.common.cross_domain_admission import (
    ARMS,
    assess_development,
    assess_independent,
    content_digest,
    exact_align,
)
from ads.common.cross_domain_gate_a import assess_world, native_history, recorded_cases
from ads.common.cross_domain_materials import identities, load_panel
from ads.common.lanelet_planner import published_policy, rollout
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.flow_planner.policy import FlowPlannerCandidate
from ads.flow_planner.rounD.conditional_repair import ConditionalFlowPlanner
from hierarchical_world_model.exid_ind.curved_calibration import load_train_assets
from hierarchical_world_model.exid_ind.curved_qualification import restore_scene
from hierarchical_world_model.exid_ind.curved_world import Control, DT
from normalizing_flow.exid_ind.curved_conditions import domain_run, Observations
from process_dataset.shared.recording_split import SEED, sha256
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path
from tools.dataset_paths import MAPPED_EXIT_WORLD


def load_flow_weights(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["road_conflict_forecast"] is not None:
        raise ValueError("The pure-weight checkpoint declares an external forecast")
    weights = checkpoint["ema_state_dict"]
    policy_type = ConditionalFlowPlanner if any(key.startswith("conditional_repair.") for key in weights) else FlowPlannerCandidate
    policy = policy_type(device)
    policy.network.load_state_dict(weights, strict=True)
    return policy


def read_protocol(observations, recipe, native):
    run = policy_directory(observations.run)
    deployment_path = run / "gate_a/deployment.json"
    deployment = json.loads(deployment_path.read_text())
    if deployment["status"] != "pass" or deployment["world_sha256"] != sha256(observations.run / "world_assets/frozen.json"):
        raise ValueError("Policy deployment is not locked to the frozen traffic world")
    records = {}
    for arm in ARMS[1:]:
        path = run / "repair" / recipe / arm / "receipt.json"
        record = json.loads(path.read_text())
        weights = resolve_artifact_path(record["weights"], base=PROJECT_ROOT)
        if (record["dataset"] != observations.dataset or record["algorithm"] != deployment["algorithm"]
                or record["deployment_sha256"] != sha256(deployment_path)
                or record["road_conflict_forecast"] is not None or sha256(weights) != record["weights_sha256"]):
            raise ValueError(f"Invalid repair weight ancestry for {arm}")
        records[arm] = {**record, "receipt_sha256": sha256(path)}
    for key in ("updates", "learning_rate", "trainable_parameters", "materials_sha256", "official_release"):
        if records[ARMS[1]][key] != records[ARMS[2]][key]:
            raise ValueError(f"The correction and natural keep arms differ on {key}")
    if recipe == "conditional_execution" and records[ARMS[1]]["protocol_sha256"] != records[ARMS[2]]["protocol_sha256"]:
        raise ValueError("Conditional execution arms must share the same sealed optimization protocol")
    if records[ARMS[1]].get("keep_execution_weight", 0.) != records[ARMS[2]].get("keep_execution_weight", 0.):
        raise ValueError("The correction and natural keep arms must share their execution retention weight")
    for key, original in (("native_keep_batch_size", 8), ("verified_highway_speed_keep_fraction", 0.),
                          ("output_layer_only", False), ("parameter_radius", 0.)):
        if records[ARMS[1]].get(key, original) != records[ARMS[2]].get(key, original):
            raise ValueError(f"The two repair arms must share {key}")
    if deployment.get("tracker") == "NativeTracker":
        for record in records.values():
            if (record.get("tracker") != "NativeTracker" or record.get("optimizer_schedule") != "cosine"
                    or record.get("gradient_norm_cap") != 2. or not record.get("zero_initialization_equal")):
                raise ValueError("Revised weights lack a verified native-tracker training protocol")
    native_result = json.loads(native.read_text())
    if (native_result["dataset"] != observations.dataset or any(
            native_result["arms"][arm]["weights_sha256"] != records[arm]["weights_sha256"] for arm in ARMS[1:])):
        raise ValueError("Native capability evidence does not match both trained arms")
    response_path = observations.run / "world_assets/causal_response_frozen.json"
    response = json.loads(response_path.read_text())
    assets = load_train_assets(observations.run, response["thresholds"], Control(**response["control"]))
    core = {"dataset": observations.dataset, "algorithm": deployment["algorithm"], "deployment_sha256": sha256(deployment_path),
            "world_sha256": deployment["world_sha256"], "native_retention_sha256": sha256(native),
            "road_conflict_forecast": None, "seed": SEED, "recipe": recipe, "arms": records}
    if "tracker" in deployment:
        core["tracker"] = deployment["tracker"]
    return core, assets, float(native_result["paired_pure_weight_ade_1_5_s_change_m"])


def load_arm(algorithm, arm, rows, device, *, native_lqr=False):
    policy, tracker, _ = published_policy(algorithm, device, native_lqr=native_lqr)
    if arm != ARMS[0]:
        path = resolve_artifact_path(rows[arm]["weights"], base=PROJECT_ROOT)
        if algorithm == "diffusion_planner":
            policy = DiffusionPlannerPolicy.load(path, device=device)
        else:
            policy = load_flow_weights(path, device)
    return policy, tracker


def actual_recordings(observations):
    for meta, scene, reference, actors in recorded_cases(observations):
        if not meta["eligible"]:
            continue
        history = native_history(observations.dataset, meta["recording_id"], meta["frame"], actors)
        case = {**meta, "root_sha256": content_digest(["recording", meta["recording_id"], meta["ego_id"], meta["frame"]]),
                "exogenous_sha256": content_digest(["observed", observations.dataset, meta["instance_id"]])}
        yield case, scene, reference, history


def independent_entries(observations, sealed, references):
    with np.load(references, allow_pickle=False) as data:
        blocks = {key: data[key] for key in ("tail", "natural")}
    for source in ("tail", "natural"):
        for row, ref in zip(sealed["panels"][source], blocks[source], strict=True):
            topo = row["scene"]["topology"]
            graph = observations.graph_for_topology(topo)
            scene = restore_scene(graph, row["scene"])
            meta = {**{key: row[key] for key in ("instance_id", "root_sha256", "exogenous_sha256")},
                    "source": source, "eligible": True, "site_id": graph.spec.site, "variant": graph.spec.variant}
            yield meta, scene, ref[:len(scene.route_keys)], None


def assess_final_world(meta, world, dataset):
    row = assess_world(meta, world)
    if dataset != "inD":
        return row
    steps = round(1 / DT)
    stop = False
    if (world.complete and not row["violation"] and row["terminal_in_mapped_priority_area"]
            and not meta.get("vru_omitted_context", False) and world.frame >= steps):
        trace = world.trace[world.frame - steps + 1:world.frame + 1]
        present = world.present[world.frame - steps + 1:world.frame + 1, 1:]
        nearby = np.linalg.norm(trace[:, 1:, :2] - trace[:, :1, :2], axis=-1) <= 30.
        stop = bool((trace[:, 0, 3] < .5).all() and not (present & nearby).any()
                    and world.references[0, -steps:, 3].mean() > 1.)
    return {**row, "unsupported_intersection_stop_candidate": stop}


def evaluate_all(output, core, assets, sources, device, purpose, batch_size=24, reused=None, arms=ARMS):
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    reused = reused or {}
    for arm in arms:
        label = arm
        if arm in reused:
            tables[arm] = pd.read_csv(reused[arm], low_memory=False)
            continue
        folder = output / "batches" / label
        folder.mkdir(parents=True, exist_ok=True)
        policy, tracker = load_arm(core["algorithm"], arm, core["arms"], device,
                                   native_lqr=core.get("tracker") == "NativeTracker")
        rows = []
        for group, factory in sources.items():
            blocks = iter(factory())
            start = 0
            while True:
                parts = list(islice(blocks, batch_size))
                if not parts:
                    break
                identity = content_digest([core, arm, purpose, [case[0]["instance_id"] for case in parts]])
                path = folder / f"{group}_{start:05d}.json"
                if path.is_file():
                    saved = json.loads(path.read_text())
                    if saved["inputs"] != identity:
                        raise ValueError(f"Cannot resume changed paired inputs under {path}")
                else:
                    worlds = rollout(parts, assets, policy, tracker, mode=purpose)
                    extended = purpose == "final_test" and core.get("recipe") == "conditional_execution"
                    saved = {"inputs": identity, "rows": [assess_final_world(case[0], world, core["dataset"])
                             if extended else assess_world(case[0], world) for case, world in zip(parts, worlds, strict=True)]}
                    tmp = path.with_suffix(".part")
                    tmp.write_text(json.dumps(saved, indent=2) + "\n")
                    tmp.replace(path)
                rows.extend(saved["rows"])
                start += len(parts)
                if start % (8 * batch_size) == 0 or len(parts) < batch_size:
                    print(f"{purpose} {arm} {group}: {start}", flush=True)
        del policy
        table = pd.DataFrame(rows)
        table.to_csv(output / f"{label}.csv", index=False)
        tables[arm] = table
    return tables


def baselines_for_development(root, core):
    if core["recipe"] == "baseline_1000":
        return {}
    origin = root / "baseline_1000/development"
    receipt = origin / "gate_cross_domain_1000.json"
    if not receipt.is_file():
        return {}
    prior = json.loads(receipt.read_text())
    protocol = prior["protocol"]
    keys = ("dataset", "algorithm", "deployment_sha256", "world_sha256", "seed", "development_sha256", "tracker")
    if any(protocol.get(key) != core.get(key) for key in keys):
        raise ValueError("The development cases or deployment changed across recipes")
    arms = [ARMS[0]]
    if protocol["arms"][ARMS[1]]["weights_sha256"] == core["arms"][ARMS[1]]["weights_sha256"]:
        arms.append(ARMS[1])
    sources = {arm: origin / f"{arm}.csv" for arm in arms}
    if any(sha256(path) != prior["executed_tables_sha256"][arm] for arm, path in sources.items()):
        raise ValueError("The original paired development outcomes changed")
    return sources


def write_paired_context(output, tables, dataset, cohorts):
    """Attribute paired violations and contact changes on the shared scene metadata."""
    summaries, contacts = [], []
    for cohort in cohorts:
        official, keep, repaired = exact_align(tables, cohort)
        context = official[["site_id", "variant", "route_turn", "approach_role", "ego_vehicle_class",
                            "map_speed_limit_mps", "initial_speed_mps"]].copy()
        strata = [("site_id", "variant"), ("site_id", "variant", "route_turn")]
        if dataset == "exiD":
            context["speed_band"] = pd.cut(context.initial_speed_mps, [-np.inf, 20., 27.8, 33.3, np.inf], right=False)
            strata.extend([("site_id", "map_speed_limit_mps"), ("ego_vehicle_class",), ("speed_band",), ("approach_role",)])
        if cohort == "recorded":
            context = context.join(official[["recording_id", "vru_omitted_context"]])
            strata.extend([("recording_id",), ("vru_omitted_context",)])
        for arm, before in zip(ARMS[:2], (official, keep), strict=True):
            stable = {"cohort": cohort, "reference": arm}
            for scope in strata:
                for key, members in context.groupby(list(scope), observed=True, dropna=False):
                    values = key if isinstance(key, tuple) else (key,)
                    label = {**stable, "stratification": "/".join(scope), **dict(zip(scope, values, strict=True))}
                    baseline, candidate = before.loc[members.index], repaired.loc[members.index]
                    prior_safe, after_safe = ~baseline.violation.astype(bool), ~candidate.violation.astype(bool)
                    change = {**label, "pairs": len(members), "common_safe_pairs": int((prior_safe & after_safe).sum()),
                              "common_safe_progress_change_m": (candidate.progress_m - baseline.progress_m)[prior_safe & after_safe].mean()}
                    for endpoint in ("violation", "collision", "offroad"):
                        a, b = baseline[endpoint].astype(bool), candidate[endpoint].astype(bool)
                        change.update({f"{endpoint}_before": int(a.sum()), f"{endpoint}_after": int(b.sum()),
                                       f"{endpoint}_eliminated": int((a & ~b).sum()), f"{endpoint}_added": int((~a & b).sum())})
                    summaries.append(change)
                    a_bad, b_bad = baseline.collision.astype(bool), candidate.collision.astype(bool)
                    for transition, subset in (("collision_to_safe", baseline.loc[a_bad & after_safe]),
                                               ("safe_to_collision", candidate.loc[prior_safe & b_bad]),
                                               ("offroad_to_collision", candidate.loc[baseline.offroad.astype(bool) & ~a_bad & b_bad]),
                                               ("collision_before", baseline.loc[a_bad]), ("collision_after", candidate.loc[b_bad])):
                        for (mechanism, sector), amount in subset.groupby(["collision_mechanism", "collision_sector"]).size().items():
                            contacts.append({**label, "transition": transition, "collision_mechanism": mechanism,
                                             "collision_sector": sector, "windows": int(amount)})
    pd.DataFrame(summaries).to_csv(output / "paired_context.csv", index=False)
    pd.DataFrame(contacts).to_csv(output / "paired_contact_attribution.csv", index=False)


def development(observations, recipe, native, device):
    root = policy_directory(observations.run) / "repair"
    panel_path = root / "development.json"
    panel = json.loads(panel_path.read_text())
    location = resolve_artifact_path(panel["qualification"], base=PROJECT_ROOT)
    cases = {source: list(load_panel(observations, location, source)) for source in ("tail", "natural")}
    if identities(list(chain.from_iterable(cases.values()))) != panel["identities"]:
        raise ValueError("Development panel's presealed cases changed")
    core, assets, native_delta = read_protocol(observations, recipe, native)
    core["development_sha256"] = sha256(panel_path)
    output = root / recipe / "development"
    reused = baselines_for_development(root, core)
    tables = evaluate_all(output, core, assets, {k: lambda k=k: cases[k] for k in cases}, device, "development",
                          reused=reused)
    upper = 3000 if observations.dataset == "exiD" else 2500
    lower = 1500
    if observations.dataset == "exiD" and core.get("tracker") == "NativeTracker":
        baseline = tables[ARMS[0]].groupby("source").violation.mean()
        if (baseline < .08).any():
            lower = 2500
    gate = assess_development(tables, native_delta, range(lower, upper + 1, 250))
    gate["protocol"] = core
    gate["reused_development_arms"] = {arm: str(path.relative_to(PROJECT_ROOT)) for arm, path in reused.items()}
    gate["executed_tables_sha256"] = {
        arm: sha256(reused.get(arm, output / f"{arm}.csv")) for arm in ARMS
    }
    if recipe == "conditional_execution":
        write_paired_context(output, tables, observations.dataset, ("tail", "natural"))
        gate["context_tables_sha256"] = {name: sha256(output / name) for name in
                                         ("paired_context.csv", "paired_contact_attribution.csv")}
    address = output / f"gate_cross_domain_{core['arms'][ARMS[2]]['updates']}.json"
    address.write_text(json.dumps(gate, indent=2) + "\n")
    if gate["passed"]:
        (output / "frozen_weights.json").write_text(json.dumps({"gate_sha256": sha256(address), "protocol": core,
              "pairs_per_layer": gate["power"]["selected_pairs_per_layer"]}, indent=2) + "\n")
    print(json.dumps(gate["criteria"], indent=2), flush=True)


def independent(observations, recipe, native, device):
    ad = policy_directory(observations.run)
    output = ad / "independent"
    plan = output / "sealed_panel.json"
    frozen = ad / "repair" / recipe / "development/frozen_weights.json"
    core, assets, _ = read_protocol(observations, recipe, native)
    contract, allocation = json.loads(frozen.read_text()), json.loads(plan.read_text())
    if (allocation["policy_freeze_sha256"] != sha256(frozen) or allocation["world_freeze_sha256"] != core["world_sha256"]
            or allocation["policy_executions_before_seal"] != 0 or allocation["pairs_per_layer"] != contract["pairs_per_layer"]):
        raise ValueError("Independent panel is not sealed for these exact accepted weights and world")
    for path, expected in allocation["history_sha256"].items():
        if sha256(Path(path)) != expected:
            raise ValueError("Historical exclusion material changed")
    references = output / "sealed_references.npz"
    reference_receipt = json.loads((output / "sealed_references.json").read_text())
    if reference_receipt["scene_sha256"] != sha256(plan) or reference_receipt["reference_sha256"] != sha256(references):
        raise ValueError("Independent no-ADS reference changed after sealing")
    generated = list(independent_entries(observations, allocation, references))
    core["sealed_panel_sha256"] = sha256(plan)
    core["python_world_sha256"] = sha256(Path(__file__))
    groups = {k: lambda k=k: (row for row in generated if row[0]["source"] == k) for k in ("tail", "natural")}
    groups["recorded"] = lambda: actual_recordings(observations)
    tables = evaluate_all(output, core, assets, groups, device, "final_test")
    gate = assess_independent(tables)
    if recipe == "conditional_execution":
        official, _, repaired = exact_align(tables, "natural")
        if observations.dataset == "exiD":
            safe_cruise = (~official.violation.astype(bool) & ~repaired.violation.astype(bool)
                           & official.isolated_high_speed_reference & repaired.isolated_high_speed_reference)
            progress = (repaired.progress_m - official.progress_m)[safe_cruise]
            gate["natural_isolated_high_speed"] = {"common_safe_pairs": len(progress),
                                                  "mean_progress_change_m": float(progress.mean()) if len(progress) else None}
            gate["criteria"]["natural_high_speed_progress_holds"] = bool(len(progress) and progress.mean() >= -.5)
        else:
            stops = "unsupported_intersection_stop_candidate"
            added = repaired.loc[repaired[stops] & ~official[stops]]
            gate["natural_intersection_stop_candidates"] = {"official": int(official[stops].sum()),
                "repaired": int(repaired[stops].sum()), "new_candidates": added.index.tolist(),
                "screen": "safe full execution, final second below 0.5 m/s in mapped intersection, no present motor vehicle within 30 m, nominal speed above 1 m/s"}
            gate["criteria"]["natural_no_added_unsupported_intersection_stop"] = added.empty
        gate["passed"] = all(gate["criteria"].values())
    gate.update(dataset=observations.dataset, algorithm=core["algorithm"], sealed_panel_sha256=sha256(plan),
                arms={arm: {"path": str((output / f"{arm}.csv").relative_to(PROJECT_ROOT)),
                            "sha256": sha256(output / f"{arm}.csv")} for arm in ARMS})
    table = pd.concat([result.assign(arm=arm) for arm, result in tables.items()])
    endpoints = {"windows": ("instance_id", "size"), "collision": ("collision", "mean"),
                 "offroad": ("offroad", "mean"), "violation": ("violation", "mean"),
                 "progress_m": ("progress_m", "mean")}
    strata = ["arm", "source", "site_id", "variant"]
    table.groupby(strata, as_index=False).agg(**endpoints).to_csv(output / "by_map_stratum.csv", index=False)
    table.groupby([*strata, "route_turn", "approach_role"], as_index=False).agg(
        **endpoints).to_csv(output / "by_route_stratum.csv", index=False)
    table.groupby([*strata, "map_speed_limit_mps"], as_index=False, dropna=False).agg(
        **endpoints).to_csv(output / "by_map_speed_limit.csv", index=False)
    table.groupby([*strata, "ego_vehicle_class"], as_index=False).agg(
        **endpoints).to_csv(output / "by_vehicle_class.csv", index=False)
    table.loc[table.collision].groupby([*strata, "collision_mechanism", "collision_sector"],
                                      as_index=False).size().to_csv(output / "by_contact_mechanism.csv", index=False)
    table.loc[table.source.eq("recorded")].groupby(
        [*strata, "vru_omitted_context"], as_index=False).agg(**endpoints).to_csv(
        output / "recorded_by_omitted_context.csv", index=False)
    if recipe == "conditional_execution":
        write_paired_context(output, tables, observations.dataset, ("tail", "natural", "recorded"))
        gate["recorded_evaluation"] = "frozen_regression_after_gate_a_diagnostics"
        gate["context_tables_sha256"] = {name: sha256(output / name) for name in
                                         ("paired_context.csv", "paired_contact_attribution.csv")}
    (output / "stage_3_4_result.json").write_text(json.dumps(gate, indent=2) + "\n")


def main(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("development", "independent"))
    parser.add_argument("--run", default=MAPPED_EXIT_WORLD)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    observations = Observations(dataset, domain_run(dataset, args.run))
    runner = development if args.stage == "development" else independent
    runner(observations, args.recipe, args.native, args.device)
