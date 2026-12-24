"""Domain-local paired endpoints and progress on the common nonviolating subset."""

from functools import lru_cache

import numpy as np
import pandas as pd

from ads.comparison.frozen_safety import DIRECTORY
from ads.comparison.highD.shield_attribution import IDENTITY, path_for
from ads.vector_planner.inD import independent

ADS = DIRECTORY.parent
ENDPOINTS = ("collision_or_offroad", "collision", "offroad")


@lru_cache(maxsize=12)
def cohort(dataset, ads, panel, arm, deployment):
    if dataset == "highD":
        if arm == "Official":
            base = ADS / dataset / ads / "repair/independent"
            df = pd.read_csv(base / ("paired.csv" if ads == "carl" else f"{panel}.csv"))
            if ads == "carl":
                df = df[df.panel == panel]
            df = df.rename(columns=lambda k: k.removeprefix("official_"))
        else:
            df = pd.read_csv(path_for(ads, arm, deployment, panel))
        keys = IDENTITY
    elif dataset == "rounD":
        base = ADS / dataset / ads / "independent"
        if panel == "recorded":
            base = base / "measured_history" / arm
        df = pd.read_csv(base / f"{arm}_{panel.removesuffix('_generated')}.csv")
        keys = ["instance_id", "physical_key", "policy_stream", "scene_sha256"]
    else:
        base = (
            ADS / dataset / ads / "independent"
            if dataset == "exiD"
            else independent.ROOT / "20260926"
        )
        df = pd.read_csv(base / f"{arm}.csv", low_memory=False)
        df = df[df.source == panel.removesuffix("_generated")]
        keys = ["instance_id", "root_sha256", "exogenous_sha256"]
    if panel != "recorded" and not df[keys[1]].is_unique:
        raise ValueError(f"Repeated root in {dataset} {panel}")
    df = df.set_index(keys, verify_integrity=True).sort_index()
    df = df.rename(columns={"violation": "collision_or_offroad"})
    if (
        not (df.collision | df.offroad).equals(df.collision_or_offroad)
        or not np.isfinite(df.progress_m).all()
    ):
        raise ValueError("Endpoint or progress missing")
    return df


def pair_row(key, block):
    row = dict(
        zip(
            [
                "dataset",
                "ads",
                "panel",
                "deployment",
                "training_subset",
                "reference",
                "candidate",
            ],
            key,
            strict=True,
        )
    )
    domain, ads, panel, deploy, _, ref, name = key
    a = cohort(domain, ads, panel, ref, deploy)
    b = cohort(domain, ads, panel, name, deploy)
    if not a.index.equals(b.index) or not block.n.eq(len(a)).all():
        raise ValueError(f"Unpaired outcomes {key}")
    safe = ~(a.collision_or_offroad | b.collision_or_offroad)
    row.update(
        n=len(a),
        common_safe=int(safe.sum()),
        before_m=a.progress_m[safe].mean(),
        after_m=b.progress_m[safe].mean(),
        progress_change_m=(b.progress_m - a.progress_m)[safe].mean(),
        scope="fixed_recording_regression"
        if panel == "recorded"
        else "independent_generated",
        interval_method=block.interval_method.unique().item(),
    )
    metrics = block.set_index("metric", verify_integrity=True)
    for field in ENDPOINTS:
        result = metrics.loc[field]
        x, y = a[field], b[field]
        for k, value in {
            "before": x.sum(),
            "after": y.sum(),
            "eliminated": (x & ~y).sum(),
            "added": (~x & y).sum(),
        }.items():
            if value != result[k]:
                raise ValueError(f"{field} {key} {k} mismatch")
            row[f"{field}_{k}"] = value
        for k in [
            "difference_pp",
            "ci95_low_pp",
            "ci95_high_pp",
            "mcnemar_exact_two_sided_p",
        ]:
            if panel != "recorded" or not k.startswith("mcnemar"):
                row[f"{field}_{k}"] = result[k]
    return row


def main():
    frozen = pd.read_csv(DIRECTORY / "paired_safety.csv")
    keys = [
        "dataset",
        "ads",
        "panel",
        "deployment",
        "training_subset",
        "reference",
        "candidate",
    ]
    rows = [pair_row(key, block) for key, block in frozen.groupby(keys, sort=False)]
    for row in rows.copy():
        if row["dataset"] == "highD" and row["panel"] == "tail_generated":
            rows.append(
                {
                    **{k: row[k] for k in keys},
                    "panel": "recorded",
                    "scope": "unavailable_same_protocol",
                }
            )
    frame = pd.DataFrame(rows)
    frame["natural_keep_only"] = np.where(frame.dataset == "highD", "NA", "available")
    frame["recording_scope"] = np.where(
        frame.dataset == "highD", "NA", "reused_fixed_recordings"
    )
    frame.to_csv(
        DIRECTORY / "safety_table.csv", index=False, float_format="%.10g", na_rep="NA"
    )


if __name__ == "__main__":
    main()
