"""Export a repaired checkpoint and its native nuPlan handoff manifest."""

import argparse
import json
from pathlib import Path

import torch

from ads.common.instances import file_hash
from ads.common.reporting import write_json
from ads.common.setup import load_policy
from ads.common.nuplan.assets import PUBLISHED, official_path


def export_policy(algorithm, source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    initial = official_path(algorithm)
    protected = (initial.parent.resolve(), initial.resolve().parent)
    if source == destination or any(
        destination.is_relative_to(parent) for parent in protected
    ):
        raise ValueError(
            "native export must preserve the training checkpoint and official artifact directory"
        )
    load_policy(algorithm, source, device="cpu").export_native(destination)
    sidecar = destination.with_name(destination.name + ".source.json")
    record = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    record.update(
        algorithm=algorithm,
        source_checkpoint=str(source),
        source_sha256=file_hash(source),
        export_sha256=file_hash(destination),
        format="official_native_checkpoint",
    )
    write_json(sidecar, record)
    return record


def export_verified(source, destination, sample, *, device="cpu"):
    """Export DP weights and verify compatibility with the official Config and loader."""
    from ads.diffusion_planner.features import speed_condition
    from ads.diffusion_planner.policy import DiffusionPlannerPolicy
    from ads.diffusion_planner.upstream.model.diffusion_planner import (
        Diffusion_Planner,
    )
    from ads.diffusion_planner.upstream.utils.config import Config
    from ads.common.nuplan.policy import collate

    source, destination = Path(source), Path(destination)
    policy = DiffusionPlannerPolicy.load(source, device=device)
    policy.network.eval()
    policy.export_native(destination)
    args_path = destination.parent / "args.json"
    config = Config(str(args_path), None)
    config.device = str(device)
    native = Diffusion_Planner(config).to(device)
    native.eval()
    payload = torch.load(destination, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix("module."): value
        for key, value in payload["ema_state_dict"].items()
    }
    native.load_state_dict(state, strict=True)
    features = policy.deployment_features(sample["features"])
    expected_inputs = policy.inputs([features])
    if getattr(config, "repair_speed", None):
        features["repair_speed"] = speed_condition(features.pop("speed_measurement"), config.repair_speed)
    inputs = collate([features], policy.device)
    inputs.pop("ego_agent_past", None)
    inputs = config.observation_normalizer(inputs)
    with torch.no_grad():
        torch.manual_seed(20260926)
        _, expected = policy.network(expected_inputs)
        torch.manual_seed(20260926)
        _, actual = native(inputs)
    diff = float((expected["prediction"] - actual["prediction"]).abs().max().item())
    if diff != 0:
        raise AssertionError(f"Official loader output differs by {diff}")
    return {
        "checkpoint": str(destination),
        "checkpoint_sha256": file_hash(destination),
        "args": str(args_path),
        "args_sha256": file_hash(args_path),
        "weights_only_load": True,
        "output_max_abs_difference": diff,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=tuple(PUBLISHED))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            export_policy(args.algorithm, args.source, args.destination), indent=2
        )
    )


if __name__ == "__main__":
    main()
