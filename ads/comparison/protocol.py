"""Predeclared comparisons and denominator boundaries for the safety study."""

import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ads.common.new_ads_cases import freeze
from process_dataset.shared.recording_split import SEED, sha256

ADS = Path("results/ads")
TABLES = ADS / "dataset_comparison"
DOMAINS = ("highD", "exiD", "rounD", "inD")


def seed(*keys):
    return int.from_bytes(
        hashlib.sha256("/".join(map(str, (SEED, "safety", *keys))).encode()).digest()[
            :4
        ],
        "big",
    )


def register():
    matrix = TABLES / "execution_matrix.csv"
    src = pd.read_csv(matrix)
    if set(src.dataset) != set(DOMAINS):
        raise ValueError("missing domain")
    data = []
    for row in src.itertuples():
        for stage, value in [
            ("source", row.total_windows),
            ("source_tail", row.population_tail_windows),
            ("represented_tail", row.retained_source_tail_windows),
            ("independent_per_panel_per_planner", row.independent_tail_pairs),
        ]:
            data.append(
                dict(
                    domain=row.dataset,
                    batch="legacy_independent"
                    if stage.startswith("independent")
                    else "source",
                    stage=stage,
                    n=value,
                )
            )
        if row.dataset in ("exiD", "inD"):
            windows = (
                Path("results/hierarchical_world_model")
                / row.dataset
                / "slots/windows.csv"
            )
            w = pd.read_csv(windows, low_memory=False)
            for reason, part in w[w["tail"]].groupby(
                ["slot_reason", "peak_reason"], dropna=False
            ):
                data.append(
                    dict(
                        domain=row.dataset,
                        batch="source_tail",
                        stage="/".join(map(str, reason)),
                        n=len(part),
                    )
                )
    pd.DataFrame(data).to_csv(TABLES / "denominators.csv", index=False, na_rep="NA")
    inputs = [
        matrix,
        TABLES / "denominators.csv",
        Path(__file__).resolve(),
        Path("ads/common/independent_power.py"),
    ]
    inputs += list(Path("results/hierarchical_world_model").glob("*/slots/windows.csv"))
    freeze(
        TABLES / "safety_protocol.json",
        dict(
            seed=SEED,
            environment=[
                platform.python_version(),
                torch.__version__,
                np.__version__,
                pd.__version__,
                torch.version.cuda,
            ],
            inputs={str(p): sha256(p) for p in inputs},
            domains=list(DOMAINS),
            primary="all paired roots, ego collision OR offroad; tail and natural separate; no inference shield",
            enrollment="reject reused roots, physical and exogenous identities before policy rollout; absent historical tensors limit audit to archived identities",
            mechanisms=dict(
                roots_per_domain=1024,
                base=["R", "A", "Route-IDM", "Det", "Emp"],
                repaired=["Det", "Emp"],
                diagnostic="highD correction_off subject to identity check",
                bootstrap=2000,
            ),
            source=dict(
                groups=200, replacement=False, decode=1, bootstrap_recording=2000
            ),
            knots=dict(
                roots=256,
                draws=8,
                relative_rms_tolerance=0.05,
                visible_gap_m=0.5,
                coverage_m=1,
            ),
            search=dict(
                rounds=3,
                roots=80,
                attempt_limit=20000,
                budget=450000,
                arms=["uniform_subset", "equal_cost_adaptive", "cem"],
            ),
            exiD=dict(
                arms=[
                    "Base",
                    "Natural-Keep-Only",
                    "Raw-Tail-BC",
                    "Action-Only",
                    "Full",
                ],
                updates=250,
                slots=12,
                cases=500,
                raw="Train only; last due before peak [5,142], one per recording/ego; proportional site/interaction quotas by largest remainder",
                family=["Full minus Raw-Tail-BC", "Full minus Action-Only"],
                minimum_pp=[1.0, 0.5],
                rationale="one fewer violation per 100 for acquisition; per 200 for loss alone without new acquisition",
                alpha=0.05,
                upper_lt_zero=True,
                discount=0.7,
                joint_lower=0.85,
                n=[3000, 4000, 5000],
                fallback="first only then descriptive at 5000",
                development=448,
            ),
            bias=dict(
                calibration=256,
                n=1024,
                grid_mps2=[
                    0,
                    0.25,
                    0.5,
                    0.75,
                    1.0,
                    1.25,
                    1.5,
                    1.75,
                    2.0,
                    2.5,
                    3.0,
                    4.0,
                ],
                tolerance_pp=0.5,
                min_calibration=200,
                min_evaluation=800,
                selection="minimum absolute median percent residual on triple safe positive-progress pairs, ties lower bias; no tail tuning",
            ),
            diagnostics=dict(
                near_zero_m=5,
                near_m=2,
                closing_mps=0,
                ttc_s=1.5,
                boundary_m=0.25,
                outward_mps=0,
                last_s=0.2,
                reason="one car length denominator; short-horizon Det preview; near-body and edge flags for sensitivity only",
                safety="pause if natural OR either component increases; uncertainty never establishes noninferiority",
                usability="check existing highD avoidable_stop and report low speed <2 m/s for 90% of last 2 s separately by observable opportunity; no cross-domain deployment threshold justified",
                admission="none: no validated stall or minimum progress limits for new deployments; effects only",
            ),
        ),
    )


if __name__ == "__main__":
    register()
