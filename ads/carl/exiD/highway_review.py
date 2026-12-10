"""Record the pre-seal development decision and bind it to the evaluated arms."""

import argparse
import fcntl
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from ads.carl.exiD.highway_base import ROOT, WORLD, arm_weight, read
from ads.carl.exiD.highway_panel import result_table
from ads.common.independent_power import choose_sample_size
from ads.common.native_policy_evaluation import ARMS
from process_dataset.shared.recording_split import sha256

FOCI = ("collision", "offroad", "retention")


DECISIONS = ("targeted_revision", "release_for_independent", "stop_after_development")


EVIDENCE = (
    "paired_results.json",
    "val_retention.json",
    "val_retention.csv",
    "first_terminal_transitions.csv",
    "common_safe_motion.csv",
    "paired_strata.csv",
    "reference_maneuver_receipt.json",
    "reference_maneuvers.csv",
    "interaction_by_target_context.csv",
)


def before_seal(folder):
    independent = folder / "independent"
    if any(
        (independent / p).exists()
        for p in ("sealed_panel.json", "sealed_references.npz", "windows", "paired_results.json")
    ):
        raise ValueError("Independent evaluation already sealed or executed")


def check_focus(focus, tables, retention, dev):
    if focus not in FOCI:
        raise ValueError("A targeted revision requires a specific reviewed deficit")
    if focus == "retention":
        motion = pd.read_csv(dev / "common_safe_motion.csv")
        selected = motion.query("layer == 'natural' and metric in ('progress_m', 'mean_speed_mps')")
        ades = retention["mean_ade_m"]
        if all(ades[ARMS[2]] <= ades[ref] for ref in ARMS[:2]) and not selected.mean_paired_change.lt(0).any():
            raise ValueError("Retention focus requires an observed regular-driving or held-out Val deficit")
    elif not tables[ARMS[2]][focus].any():
        raise ValueError(f"No observed {focus} in the development repair arm")


def freeze_record(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Frozen review changed at {path}")
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as pending:
        try:
            json.dump(record, pending, indent=2, allow_nan=False)
            pending.write("\n")
            pending.flush()
            os.fsync(pending.fileno())
            os.link(pending.name, path)
        finally:
            os.unlink(pending.name)


def reviewed_evidence(stage):
    folder = ROOT / stage
    dev = folder / "development"
    protocol = folder / "paired_training.json"
    recipe = read(protocol)
    hashes = {a: sha256(arm_weight(ROOT, stage, a)) for a in ARMS}
    if (
        not 250 <= recipe["updates"] <= 1000
        or recipe["inference_shield"]
        or recipe["base_sha256"] != hashes["Base"]
        or recipe["repair_weight"] != 0.25
        or recipe["lr"] != [1e-5, 1e-6]
        or recipe["keep_stream"] != sha256(ROOT / "repair/keep_stream.json")
        or recipe["material_sha256"] != sha256(ROOT / "repair/materials.json")
        or recipe["correction_stream"] != sha256(ROOT / "repair/correction_stream.json")
        or recipe["native_replay_windows"] <= 0
        or recipe["teacher_kl"] <= 0
    ):
        raise ValueError("The trained arms differ from the approved protocol")
    tables = {}
    for arm in ARMS:
        r = read(folder / arm / "receipt.json")
        deploy = read(dev / "windows" / arm / "protocol.json")
        if (
            r["updates"] != (0 if arm == "Base" else recipe["updates"])
            or r["protocol_sha256"] != sha256(protocol)
            or r["keep_stream"] != recipe["keep_stream"]
            or r["weights_sha256"] != hashes[arm]
            or deploy["weight_sha256"] != hashes[arm]
            or deploy["world_sha256"] != sha256(WORLD / "world_assets/frozen.json")
        ):
            raise ValueError(f"Deployment differs from the trained {arm}")
        if arm != "Base":
            trace = folder / arm / "training_loss.csv"
            if (
                r["loss_sha256"] != sha256(trace)
                or r["monitor_sha256"] != sha256(folder / arm / "val_monitor.csv")
                or len(pd.read_csv(trace)) != recipe["updates"]
            ):
                raise ValueError(f"Missing training evidence for {arm}")
        tables[arm] = result_table(dev, arm, deploy)
    cohort = ROOT / "repair/retention_cohort.json"
    selected = read(cohort)
    expected = {r["instance_id"] for r in selected["selected"]}
    scores = pd.read_csv(dev / "val_retention.csv").pivot(
        index="instance_id", columns="arm", values="ade_1_5s_m"
    )
    retention = read(dev / "val_retention.json")
    if (
        scores.shape != (128, 3)
        or set(scores.index) != expected
        or set(scores.columns) != set(ARMS)
        or not np.isfinite(scores.to_numpy()).all()
        or retention["weights"] != hashes
        or retention["cohort_sha256"] != sha256(cohort)
        or retention["table_sha256"] != sha256(dev / "val_retention.csv")
        or any(
            not np.isclose(scores[a].mean(), retention["mean_ade_m"][a]) for a in ARMS
        )
    ):
        raise ValueError("Disjoint recorded Val evidence is incomplete")
    origin = read(dev / "origin_action_ade.json")
    forecasts = pd.read_csv(dev / "origin_action_ade.csv").pivot(
        index="instance_id", columns="arm", values="ade_1_5s_m"
    )
    forecast_files = {
        arm: dev / "origin_action" / (arm + ".json") for arm in ARMS
    }
    if (
        origin["cohort_sha256"] != sha256(cohort)
        or forecasts.shape != (128, 3)
        or set(forecasts.index) != expected
        or set(forecasts.columns) != set(ARMS)
        or not np.isfinite(forecasts.to_numpy()).all()
    ):
        raise ValueError("Single-origin forecasts differ from the disjoint Val cohort")
    for arm, path in forecast_files.items():
        receipt = read(path)
        sampled = pd.DataFrame(receipt["windows"]).set_index(
            "instance_id", verify_integrity=True
        )["ade_1_5s_m"]
        if (
            origin["arms"][arm] != sha256(path)
            or receipt["weights_sha256"] != hashes[arm]
            or receipt["cohort_sha256"] != sha256(cohort)
            or set(sampled.index) != expected
            or not np.allclose(sampled.loc[forecasts.index], forecasts[arm])
            or not np.isclose(sampled.mean(), origin["mean_ade_m"][arm])
        ):
            raise ValueError(f"Single-origin forecast changed for {arm}")
    return hashes, tables, retention, origin, forecast_files


def review(stage, decision, rationale, focus):
    if (
        stage not in ("repair", "targeted_repair")
        or decision not in DECISIONS
        or not rationale.strip()
    ):
        raise ValueError("A reviewed rationale and stage decision are required")
    if (decision == "targeted_revision") != bool(focus) or (
        focus and stage != "repair"
    ):
        raise ValueError(
            "Only the first development decision may authorize a single focused revision"
        )
    dev = ROOT / stage / "development"
    with (dev / ".review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before_seal(ROOT)
        hashes, tables, retention, origin, forecast_files = reviewed_evidence(stage)
        paired = read(dev / "paired_results.json")
        if focus:
            check_focus(focus, tables, retention, dev)
        if stage == "targeted_repair":
            auth_path = ROOT / "repair/development/decision.json"
            prior = read(auth_path)
            auth = {"decision_sha256": sha256(auth_path), "focus": prior["focus"]}
            if (
                prior["decision"] != "targeted_revision"
                or read(ROOT / stage / "paired_training.json")["targeted_revision"]
                != auth
            ):
                raise ValueError("The focused revision differs from the first review")
        bindings = {
            name: sha256(dev / name)
            for name in (
                *EVIDENCE,
                "endpoint_evidence.json",
                "early_contact_pairs.csv",
                "origin_action_ade.json",
                "origin_action_ade.csv",
                *(str(p.relative_to(dev)) for p in forecast_files.values()),
            )
        }
        if decision == "release_for_independent":
            effects = {}
            for layer in ("tail", "natural"):
                subset = tables[ARMS[2]].source.eq(layer)
                for ref in ARMS[:2]:
                    for endpoint in ("violation", "collision"):
                        if layer == "tail" or (
                            ref == "Base" and endpoint == "violation"
                        ):
                            effects[f"{layer}/{ref}/{endpoint}"] = (
                                tables[ref].loc[subset, endpoint],
                                tables[ARMS[2]].loc[subset, endpoint],
                            )
            power = choose_sample_size(effects, (3000, 4000, 5000))
            allocation = dev / "frozen_weights.json"
            freeze_record(
                allocation,
                {
                    "dataset": "exiD",
                    "weights": hashes,
                    "rationale": rationale,
                    "pairs_per_layer": power["selected_pairs_per_layer"] or 5000,
                    "power": power,
                    "protocol": {
                        "world_sha256": sha256(WORLD / "world_assets/frozen.json")
                    },
                    "paired_sha256": sha256(dev / "paired_results.json"),
                    "retention_sha256": sha256(dev / "val_retention.json"),
                },
            )
            bindings[allocation.name] = sha256(allocation)
        freeze_record(
            dev / "decision.json",
            {
                "dataset": "exiD",
                "stage": stage,
                "decision": decision,
                "focus": focus,
                "rationale": rationale,
                "weights": hashes,
                "evidence_sha256": bindings,
                "held_out_ade_m": retention["mean_ade_m"],
                "held_out_single_origin_ade_m": origin["mean_ade_m"],
                "endpoint_statistics": paired["statistics"],
                "independent_seals": 0,
                "independent_executions": 0,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("repair", "targeted_repair"))
    cli.add_argument("decision", choices=DECISIONS)
    cli.add_argument("rationale")
    cli.add_argument("--focus", choices=FOCI)
    args = cli.parse_args()
    review(args.stage, args.decision, args.rationale, args.focus)
