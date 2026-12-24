"""Compare the frozen response policy with actions observed in highD."""

import numpy as np
import pandas as pd
import torch

from process_dataset.shared.recording_split import sha256

from ...stochastic_drivers.driver_policy import physical_leader_observation
from .data import DT, OUT, load_arrays, save_json
from .execution import controls
from .metrics import clustered_summary, road_geometry_scores, score


def relation_trajectory(source, target):
    # Score endpoint geometry using the simulated target and the contemporaneous
    # exogenous states, including vehicles that entered after the anchor.
    repeats, steps = target.shape[:2]
    states = np.broadcast_to(
        source["states"][25 : 25 + steps], (repeats, steps, *source["states"].shape[1:])
    ).copy()
    states[:, :, 1] = target
    valid = np.broadcast_to(source["valid"][25 : 25 + steps], states.shape[:-1]).copy()
    dimensions = np.broadcast_to(
        source["dimensions"], (repeats * steps, *source["dimensions"].shape)
    ).copy()
    with torch.no_grad():
        gap, _, _, leader = physical_leader_observation(
            torch.from_numpy(states.reshape(-1, *states.shape[2:])),
            torch.from_numpy(valid.reshape(-1, valid.shape[-1])),
            torch.from_numpy(dimensions),
        )
    return gap[:, 1].numpy().reshape(repeats, steps), leader[:, 1].numpy().reshape(
        repeats, steps
    )


def analyze_behavior():
    cohort = pd.read_csv(OUT / "cohort.csv")
    cohort = cohort[cohort.split == "test"]
    metrics, exposure, distribution = [], [], []
    edges = np.r_[-np.inf, np.linspace(-8, 4, 97), np.inf]
    for row in cohort.to_dict("records"):
        event_id = row["event_id"]
        path = OUT / "runs" / (event_id + ".npz")
        data, source = load_arrays(path), load_arrays(OUT / "sources" / (event_id + ".npz"))
        identity = {
            k: row[k]
            for k in ("event_id", "recording", "class", "urgency", "closing_stratum")
        }
        truth = controls(source["states"][24:-1, 1])
        steps = len(truth)
        earliest = steps
        for mode in ("frozen", "idm_mobil"):
            hit = np.flatnonzero(data[mode + "_rollout_crashed"].any(0))
            if len(hit):
                earliest = min(earliest, int(hit[0]))
        for mode in ("frozen", "idm_mobil"):
            actions = data[mode + "_observed_actions"]
            for j, name in enumerate(("acceleration", "heading_rate")):
                metrics.append(
                    {
                        **identity,
                        "mode": mode,
                        "protocol": "observed",
                        "variable": name,
                        "horizon_s": 0.0,
                        "valid_steps": steps,
                        **score(actions[..., j], truth[:, j]),
                    }
                )
            for label, samples in ((mode, actions[..., 0]),):
                mass = np.histogram(samples, edges)[0] / samples.size
                for j, value in enumerate(mass):
                    distribution.append(
                        {**identity, "mode": label, "bin": j, "mass": value}
                    )
            sim = data[mode + "_rollout_states"]
            departure, _ = road_geometry_scores(source, sim)
            speed = np.linalg.norm(sim[..., 2:4], axis=-1)
            real_speed = np.linalg.norm(source["states"][25:, 1, 2:4], axis=-1)
            gap, lead = relation_trajectory(source, sim)
            real_gap, real_lead = relation_trajectory(
                source, source["states"][None, 25:, 1]
            )
            same = (lead == real_lead) & (lead >= 0)
            common_same = same.all(0)
            # The shared gap mask requires every realization of both methods.
            other = "idm_mobil" if mode == "frozen" else "frozen"
            _, other_lead = relation_trajectory(
                source, data[other + "_rollout_states"]
            )
            common_same &= ((other_lead == real_lead) & (other_lead >= 0)).all(0)
            for horizon in (1.0, 3.0, 5.96):
                count = round(horizon / DT)
                source_complete = steps >= count
                contact_free = earliest >= count
                endpoint = count - 1
                gap_valid = source_complete and contact_free and common_same[endpoint]
                for name, valid, samples, observed in (
                    ("speed", source_complete and contact_free, speed, real_speed),
                    ("gap", gap_valid, gap, real_gap[0]),
                ):
                    values = (
                        score(
                            samples[:, endpoint : endpoint + 1],
                            observed[endpoint : endpoint + 1],
                        )
                        if valid
                        else {
                            k: None
                            for k in (
                                "mse",
                                "crps",
                                "coverage50",
                                "coverage90",
                                "width50",
                                "width90",
                            )
                        }
                    )
                    metrics.append(
                        {
                            **identity,
                            "mode": mode,
                            "protocol": "rollout",
                            "variable": name,
                            "horizon_s": horizon,
                            "valid_steps": int(valid),
                            **values,
                        }
                    )
                exposure.append(
                    {
                        **identity,
                        "mode": mode,
                        "horizon_s": horizon,
                        "source_complete": source_complete,
                        "common_contact_free": source_complete and contact_free,
                        "common_same_leader": gap_valid,
                        "reason": "source_truncated"
                        if not source_complete
                        else "model_contact"
                        if not contact_free
                        else "leader_divergence_or_undefined"
                        if not gap_valid
                        else "valid",
                        "collision_runs": int(
                            data[mode + "_rollout_crashed"].any(1).sum()
                        ),
                        "offroad_runs": int(departure.any(1).sum()),
                        "backend_lane_membership_outside_runs": int(
                            data[mode + "_rollout_offroad"].any(1).sum()
                        ),
                        "runs": len(sim),
                        "paired_precontact_s": earliest * DT,
                        "leader_divergence_fraction": float((~same).mean()),
                        "lateral_displacement_at_least_1_8m_runs": int(
                            (np.abs(sim[..., 1] - source["states"][24, 1, 1]) >= 1.8)
                            .any(1)
                            .sum()
                        ),
                    }
                )
        mass = np.histogram(truth[:, 0], edges)[0] / steps
        for j, value in enumerate(mass):
            distribution.append(
                {**identity, "mode": "observed", "bin": j, "mass": value}
            )
    frame = pd.DataFrame(metrics)
    frame.to_csv(OUT / "event_metrics.csv", index=False)
    pd.DataFrame(exposure).to_csv(OUT / "exposure.csv", index=False)
    pd.DataFrame(distribution).to_csv(
        OUT / "action_distribution_events.csv", index=False
    )
    expanded = pd.concat([frame, frame.assign(**{"class": "all"})], ignore_index=True)
    keys = ["class", "protocol", "variable", "horizon_s"]
    metric_names = ["mse", "crps", "coverage50", "coverage90", "width50", "width90"]
    clustered_summary(expanded, keys + ["mode"], metric_names).to_csv(
        OUT / "summary.csv", index=False
    )
    index = ["event_id", "recording", *keys]
    paired = expanded.pivot(index=index, columns="mode", values=metric_names)
    differences = pd.DataFrame(
        {m: paired[(m, "frozen")] - paired[(m, "idm_mobil")] for m in metric_names}
    ).reset_index()
    differences.to_csv(OUT / "paired_event_differences.csv", index=False)
    clustered_summary(differences, keys, metric_names, paired=True).to_csv(
        OUT / "paired_differences.csv", index=False
    )
    save_json(
        OUT / "analysis_identity.json",
        {
            "source": sha256(__file__),
            "events": len(cohort),
            "scored_runs": len(cohort) * 66,
            "true_rollouts": len(cohort) * 33,
            "censoring": "common precontact prefix of all 32 frozen samples, deterministic baseline and source; same physical leader required for gap",
            "horizon_metrics": "endpoint at 1/3/5.96s, after actual target integration; observed action metrics time-then-event equal",
            "RMSE": "sqrt(mean(event mean squared error of ensemble mean))",
            "CRPS": "empirical all-pairs",
            "bootstrap": "2000 recording clusters; paired same event/mask; no CI below3 recordings",
        },
    )
