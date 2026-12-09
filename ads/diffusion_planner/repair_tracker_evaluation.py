"""Run the closed-loop development gate and front-braking preservation trial."""

import argparse
import fcntl
from pathlib import Path

import torch

from ads.common.setup import REPO_ROOT, load_policy, load_world
from ads.diffusion_planner import repair_tracker_independent
from ads.diffusion_planner.front_brake_policy import RULE, SCHEMA
from ads.diffusion_planner.repair_cohorts import read, reference, save_once, verify
from ads.diffusion_planner.repair_following_suffixes import (
    TRACKING_REPORT as FIT_REPORT,
    TRACKING_WORK as FIT_WORK,
)
from ads.diffusion_planner.repair_student_replay import REPLAY_WORK, compare, replay
from ads.diffusion_planner.repair_tracker_train import REPORT, split_actions

BRAKE_REPORT = FIT_REPORT.parent / "front_braking_preservation"
BRAKE_WORK = FIT_WORK.parent / "front_braking_preservation"
BRAKE_ARM = "protective_front_braking_student"


def main(*, report=REPORT, arm="tracker_student", fit_report=None, candidate=None):
    torch.set_num_threads(1)
    result_path = report / "development_replay.json"
    if result_path.exists():
        result = read(result_path)
        verify(result["protocol"])
        print("Development closed-loop gate:", result["gate_passed"], flush=True)
        return
    action_path = report / "development_actions.json"
    action = read(action_path)
    training = read((fit_report or report) / "conservative_training.json")
    contract = read(verify(training["protocol"]))
    candidate = candidate or training["candidate"]
    comparison = read(verify(contract["development_failure"]))
    inputs = contract.get("development_inputs", comparison["protocol"])
    previous = read(verify(inputs))
    if candidate != action["model"] or contract["official"] != previous["models"]["official"]:
        raise ValueError("Development policies differ from the frozen action comparison")
    if not action["gate_passed"]:
        print("The action gate failed. Development replays are skipped.", flush=True)
        return
    settings = previous["settings"]
    sampler, _, _, assets = load_world(settings)
    del sampler
    if assets != previous["world_assets"]:
        raise ValueError("The paired world changed after the official replays")
    baselines = {
        panel: reference(REPLAY_WORK / "replay" / panel / "official/outcomes.json")
        for panel in previous["panels"]
    }
    spec_path = report / "replay_protocol.json"
    save_once(spec_path, dict(action=reference(action_path), training=training["protocol"],
                             inputs=inputs, baselines=baselines,
                             candidate=candidate, implementation=reference(__file__)))
    results = {}
    for panel, (identities, purpose) in previous["panels"].items():
        before = read(verify(baselines[panel]))
        for identity, item in zip(identities, before, strict=True):
            if "record" in item and (item["record"]["instance_hash"], item["record"]["root_sample_id"]) != (
                    identity["instance_id"], identity["root"]):
                raise ValueError("Official replay belongs to a different physical input")
        after = replay(settings, identities, candidate, arm, purpose, panel)
        result = compare(identities, {"official": before, "student": after})
        results[panel] = result
        print(panel, result["valid_pairs"], result["metrics"].get("collision"), flush=True)
    danger, mixed = results["dangerous_conservative"], results["mixed_tail"]
    collision = mixed["metrics"].get("collision", {})
    offroad = mixed["metrics"].get("offroad", {})
    eligible = (danger["missing_pairs"] == mixed["missing_pairs"] == 0
                and danger["clean_repaired_roots"] >= 2
                and collision["repaired"] > collision["added"]
                and offroad["after"] <= offroad["before"])
    save_once(result_path, dict(
        protocol=reference(spec_path), results=results, gate_passed=eligible))
    print("Development closed-loop gate:", eligible, flush=True)


def deployment(arm, candidate, official):
    verify(candidate)
    verify(official)
    path = BRAKE_WORK / "deployment" / arm / "candidate.json"
    save_once(path, dict(schema=SCHEMA, rule=RULE, candidate=candidate, official=official,
                         implementation=reference(Path(__file__).with_name("front_brake_policy.py"))))
    return reference(path)


def run_front_brake_trial():
    torch.set_num_threads(1)
    training = read(FIT_REPORT / "conservative_training.json")
    contract = read(verify(training["protocol"]))
    replay_ref = reference(FIT_REPORT / "development_replay.json")
    if read(verify(replay_ref))["gate_passed"]:
        raise ValueError("The existing correction passed closed-loop development")
    audit = reference(FIT_REPORT / "protective_reached_actions.json")
    summary = read(verify(audit))["summary"]
    if summary["anchors"] != summary["still_weaker_than_official_by_half"]:
        raise ValueError("The observed action deficit differs from the proposed preservation rule")
    BRAKE_WORK.mkdir(parents=True, exist_ok=True)
    with (BRAKE_WORK / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate = deployment("conservative", training["candidate"], contract["official"])
        sources = [reference(REPO_ROOT / path) for path in (
            "ads/common/setup.py", "ads/common/control.py",
            "ads/diffusion_planner/front_brake_policy.py",
            "ads/diffusion_planner/repair_action_diagnostics.py",
            "ads/diffusion_planner/repair_reached_action_diagnostics.py",
            "ads/diffusion_planner/repair_tracker_evaluation.py",
            "ads/diffusion_planner/repair_tracker_independent.py",
        )]
        save_once(BRAKE_REPORT / "protocol.json", dict(
            training=training["protocol"], previous_development=replay_ref, braking_actions=audit,
            conservative=candidate, rule=RULE, apply_to=["early", "conservative", "recent"],
            sources=sources, implementation=reference(__file__)))
        official = load_policy("diffusion_planner", verify(contract["official"]), device=contract["device"])
        model = load_policy("diffusion_planner", verify(candidate), device=contract["device"])
        actions = split_actions(official, model, contract)
        save_once(BRAKE_REPORT / "development_actions.json", dict(model=candidate, **actions))
        print("Development action gate:", actions["gate_passed"], actions["yaw_mae_root_equal_rad_s"], flush=True)
        del official, model
        main(report=BRAKE_REPORT, arm=BRAKE_ARM, candidate=candidate, fit_report=FIT_REPORT)
    result = BRAKE_REPORT / "development_replay.json"
    if result.exists() and read(result)["gate_passed"]:
        directory = repair_tracker_independent.FINAL
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            repair_tracker_independent.main(
                report=BRAKE_REPORT, work=BRAKE_WORK, arm_name=BRAKE_ARM,
                fit_source=(FIT_WORK, FIT_REPORT), deployment=deployment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front-brake", action="store_true")
    if parser.parse_args().front_brake:
        run_front_brake_trial()
    else:
        main()
