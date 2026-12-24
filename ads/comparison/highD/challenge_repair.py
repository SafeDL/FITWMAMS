"""Stress the already released highD deployments on margin-selected development inputs."""

import json

import pandas as pd

from ads.carl.repair_evaluation import evaluate as evaluate_carl
from ads.common.batch_evaluation import evaluate_paths
from ads.common.instances import file_hash
from ads.comparison.highD.challenge_pool import CACHE, OUT, ROOT, RUN
from ads.diffusion_planner.repair_cohorts import cohort_settings
from tools.artifact_paths import resolve_artifact_path

DEPLOYMENTS = {"carl": "carl_adaptive_matched_tail", "diffusion_planner": "recent"}
FOLDER = OUT / "replication"


def evaluate(model, arm):
    manifest = json.loads((ROOT / model / "repair/independent/freeze.json").read_text())["models"]
    deployment = resolve_artifact_path(manifest[arm]["path"])
    if file_hash(deployment) != manifest[arm]["sha256"]:
        raise ValueError("Changed deployment")
    base = pd.read_csv(FOLDER / f"{model}.csv").set_index("instance", verify_integrity=True)
    if set(base.policy) != {manifest["official"]["sha256"]}:
        raise ValueError("Unexpected Base")
    pool = pd.read_csv(FOLDER / "selection.csv")
    chosen = pool[pool.arm.eq("reserve")]
    ids = chosen.instance
    if model == "carl":
        identities = []
        for r in chosen.itertuples():
            path = CACHE / (r.instance + ".npz")
            identities.append(
                dict(
                    instance_id=r.instance,
                    root=r.root,
                    exogenous_sha256=r.exogenous,
                    path=str(path),
                    file_sha256=file_hash(path),
                )
            )
        results = evaluate_carl(identities, deployment, CACHE / arm, purpose="development", workers=6)
    else:
        results = evaluate_paths(
            [CACHE / (uid + ".npz") for uid in ids],
            deployment,
            CACHE / arm,
            cohort_settings(RUN),
            algorithm=model,
            workers=6,
        )
    rows = []
    for uid, item in zip(ids, results, strict=True):
        row = item["record"]
        if (
            uid != row["instance_hash"]
            or row["policy_stream_id"] != base.at[uid, "policy_stream_id"]
            or not row["environment_valid"]
            or not row["numerical_valid"]
            or row["initial_safety_failure"]
            or (not row["safety_failure"] and row["physics_steps"] != 149)
        ):
            raise ValueError("Unpaired or invalid stress execution")
        rows.append(
            dict(
                instance=uid,
                arm=arm,
                policy=manifest[arm]["sha256"],
                violation=bool(row["collision"] or row["offroad"]),
                **{
                    k: row[k]
                    for k in (
                        "collision",
                        "offroad",
                        "progress_m",
                        "physics_steps",
                        "stalled",
                        "policy_stream_id",
                    )
                },
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(FOLDER / f"{model}_deployment.csv", index=False)
    print(model, base.loc[ids].violation.sum(), table.violation.sum(), flush=True)


if __name__ == "__main__":
    for model, arm in DEPLOYMENTS.items():
        evaluate(model, arm)
