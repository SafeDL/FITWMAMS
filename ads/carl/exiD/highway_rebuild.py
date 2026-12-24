"""Reproduce highway CaRL adaptation from the retained Train cohort and native weights."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ads.carl.exiD import base_training as trainer
from ads.carl.exiD.highway_base import ADAPTATION, ADMISSION, BASE_SHA
from ads.common.new_ads_cases import freeze
from process_dataset.shared.recording_split import sha256
from tools.artifact_paths import read_artifact_json, relocated_source_digest

OLD_RUNS = (
    "carl_repair", "carl_ramp_repair", "flow_highspeed_repair", "pluto_highspeed_repair",
    "diffusion_highspeed_repair", "planscope_highspeed_repair", "policy_repair_native_tracker",
)


def rebuild(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    output = destination / "base_adaptation"
    recipe = read_artifact_json(ADAPTATION / "recipe.json")
    expected = read_artifact_json(ADAPTATION / "reconstruction.json")
    if (sha256(ADAPTATION / "recipe.json") != expected["recipe_sha256"] or
            sha256(trainer.TRAIN) != recipe["train_cohort_sha256"] or
            sha256(trainer.VAL) != recipe["val_cohort_sha256"] or
            sha256(ADAPTATION / "training_examples.csv") != expected["examples_sha256"] or
            sha256(ADAPTATION / "training_loss.csv") != expected["loss_sha256"]):
        raise ValueError("Retained inputs differ from the frozen recipe or reconstruction receipt")
    registration = trainer.register(destination / "base_admission/preregistration.json")
    if sha256(registration) != expected["recipe_sha256"]:
        current = read_artifact_json(registration)
        checkpoint = Path(current["official"]["checkpoint"])
        if sha256(checkpoint) != recipe["official"]["checkpoint_sha256"]:
            raise ValueError("The relocated official checkpoint differs from the recipe")
        current["official"]["checkpoint"] = recipe["official"]["checkpoint"]
        for function in (trainer.examples, trainer.objective, trainer.register):
            name = function.__name__
            expected_source = recipe["source"][name]
            if current["source"][name] != relocated_source_digest(function.__code__.co_filename, expected_source):
                raise ValueError(f"The adaptation code changed for {name}")
            current["source"][name] = expected_source
        if current != recipe:
            raise ValueError("Registered native model or adaptation implementation changed")
        shutil.copyfile(ADAPTATION / "recipe.json", registration)
    # Train uses the validated recipe bytes for example and checkpoint provenance.
    trainer.train(registration, output)
    log = read_artifact_json(output / "training.json")
    samples = pd.read_csv(output / "training_examples.csv")
    retained = pd.read_csv(ADAPTATION / "training_examples.csv")
    if (not samples.equals(retained) or len(samples) != expected["training_examples"] or
            samples.instance_id.nunique() != expected["train_windows"] or
            sha256(output / "training_examples.csv") != expected["examples_sha256"] or
            sha256(output / "training_loss.csv") != expected["loss_sha256"]):
        raise ValueError("Recomputed features, their source roster or the training trajectory differ")
    checks = {str(r["update"]): sha256(Path(r["path"])) for r in log["checkpoints"]}
    if checks != expected["verified_grid_sha256"] or checks[str(trainer.GRID[-1])] != BASE_SHA:
        raise ValueError("Recomputed native checkpoints differ from the frozen adaptation")
    print("Matched all Train examples, training losses and three native checkpoints", flush=True)


def verify():
    """Trace the rebuild including all input workers and audit reads before discard."""
    with TemporaryDirectory(prefix="fitwmams-highway-rebuild-") as temporary:
        scratch = Path(temporary)
        traces, destination = scratch / "opens.log", scratch / "trained"
        subprocess.run([
            "strace", "-f", "-qq", "-s", "1024", "-yy", "-e", "trace=open,openat,openat2",
            "-o", str(traces), sys.executable, "-m", "ads.carl.exiD.highway_rebuild", str(destination),
        ], check=True)
        calls = 0
        protected = set(OLD_RUNS)
        with traces.open() as log:
            for line in log:
                if "open(" not in line and "openat(" not in line and "openat2(" not in line:
                    continue
                calls += 1
                if any(f"/exiD/runs/{name}/" in line or f"/models/ads/exiD/{name}/" in line
                       or f"/FITWMAMS_models/ads/exiD/{name}/" in line for name in protected):
                    raise ValueError(f"Reconstruction opened an archived path: {line.strip()}")
        if calls == 0:
            raise RuntimeError("No filesystem opens captured for the reconstruction")
        evidence = read_artifact_json(ADAPTATION / "reconstruction.json")
        freeze(ADAPTATION / "standalone_rebuild.json", dict(
            train_cohort_sha256=sha256(ADAPTATION / "train_cohort.json"),
            val_cohort_sha256=sha256(ADMISSION / "val_cohort.json"),
            recipe_sha256=evidence["recipe_sha256"], examples_sha256=evidence["examples_sha256"],
            loss_sha256=evidence["loss_sha256"], checkpoint_sha256=evidence["verified_grid_sha256"],
            unique_train_windows=evidence["train_windows"], training_examples=evidence["training_examples"],
            archived_tree_opens=0, excluded_trial_names=list(OLD_RUNS),
            observation="Linux strace of open/openat/openat2 in the fresh Train rebuild and every descendant process.",
            receipt_sha256=sha256(ADAPTATION / "reconstruction.json"),
        ))
        print("Verified fresh reconstruction without opening any superseded trial, across", calls, "file opens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", help="New directory for native input files and checkpoints")
    args = parser.parse_args()
    if args.destination is None:
        verify()
    else:
        rebuild(args.destination)
