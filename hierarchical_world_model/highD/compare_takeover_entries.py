"""Compare ADS and observed-history takeover entries on the frozen stimulus suite."""

from itertools import product

import numpy as np
import pandas as pd
import torch

from hierarchical_world_model.highD import evaluate_contextual_traffic_response as controlled
from hierarchical_world_model.src.evaluation.traffic import controller_for
from hierarchical_world_model.src.shared_evaluation import load_shared_components, scene_randomness
from hierarchical_world_model.src.tracking import TrackingConfig
from tools.artifact_paths import PROJECT_ROOT


def main():
    torch.set_num_threads(1)
    root = controlled.OUT / "controlled"
    cfg = controlled.load_yaml(PROJECT_ROOT / "hierarchical_world_model/config.yaml")
    population, fit = load_shared_components()
    output, per_case = [], []
    modes = ("frozen_full", "history_full")
    for layout, seed in product(controlled.LAYOUTS, controlled.SEEDS):
        gaps = (12, 24, 36)
        ids = [f"constructed_{layout}_gap{gap}" for gap in gaps]
        sources = [controlled.load(root / "source" / (identity + ".npz")) for identity in ids]
        arrays = {key: np.stack([row[key] for row in sources]) for key in controlled.KEYS}
        plans = np.stack([row["reference_positions"] for row in sources])
        stimuli = np.stack([row["controls"] for row in sources])
        random_ids = [f"synthetic_{7000 + controlled.LAYOUTS.index(layout)}_{gap}_0" for gap in gaps]
        draws = scene_randomness(random_ids, seed=seed)
        blocks = draws.as_dict()
        blocks["diffusion_noise"] = np.zeros_like(blocks["diffusion_noise"])
        draws = draws.replace_arrays(blocks)
        branches = {}
        for mode in modes:
            traces = {}
            for stimulus in ("natural", "intervention"):
                traces[stimulus] = controlled.logged_traffic_rollout(
                    arrays, plans, draws, controller=controller_for(mode, cfg, draws, population, fit),
                    ads_controls=stimuli if stimulus == "intervention" else None,
                    tracking_config=TrackingConfig(**cfg["tracking"]),
                )
            branches[mode] = traces
            for i, identity in enumerate(ids):
                payload = {f"{a}_{key}": data[i] for a, trace in traces.items() for key, data in trace.items()}
                outcome = controlled.paired_metrics(payload, sources[i])
                entered = np.flatnonzero(traces["intervention"]["takeover_started"][i, :, 0])
                output.append(dict(event_id=identity, layout=layout, gap_m=gaps[i], seed=seed, mode=mode,
                                   first_target_takeover_s=float(entered[0] * .04) if len(entered) else None,
                                   **outcome))
        for i, identity in enumerate(ids):
            for stimulus in ("natural", "intervention"):
                a, b = (branches[mode][stimulus] for mode in modes)
                actions = a["actions"][i, :, 0] - b["actions"][i, :, 0]
                per_case.append(dict(event_id=identity, layout=layout, gap_m=gaps[i], seed=seed, stimulus=stimulus,
                                     max_target_acceleration_diff_mps2=np.abs(actions[:, 0]).max(),
                                     max_target_yaw_rate_diff_rps=np.abs(actions[:, 1]).max(),
                                     target_ownership_disagreement_frames=np.count_nonzero(
                                         a["takeover_owned"][i, :, 0] != b["takeover_owned"][i, :, 0]),
                                     target_final_position_difference_m=np.linalg.norm(
                                         a["states"][i, -1, 1, :2] - b["states"][i, -1, 1, :2])))
    frame = pd.DataFrame(output)
    metrics = ["target_owned_precontact", "action_response", "braking_response", "acceleration_response",
               "steering_response", "collision", "response_delay_s", "first_target_takeover_s"]
    frame.groupby(["layout", "mode"])[metrics].agg(["count", "mean"]).to_csv(root / "entry_comparison_summary.csv")
    pairs = pd.DataFrame(per_case).merge(
        frame.pivot(index=["event_id", "seed"], columns="mode", values=metrics)
        .set_axis([f"{mode}_{metric}" for metric, mode in
                   frame.pivot(index=["event_id", "seed"], columns="mode", values=metrics).columns], axis=1).reset_index(),
        on=["event_id", "seed"], validate="many_to_one")
    pairs.to_csv(root / "entry_comparison.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
