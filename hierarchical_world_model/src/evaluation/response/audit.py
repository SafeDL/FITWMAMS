"""Check saved execution, dynamics and the source support for response analyses."""

import inspect
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ...core.dynamics import DynamicsConfig, KinematicTrafficDynamics
from ...highway import _highway_classes
from ...maneuver_initialization import observed_maneuver
from ...stochastic_drivers.driver_policy import physical_leader_observation
from ...stochastic_drivers.raw_data import recording_splits
from ..frozen_assets import verify_frozen_assets, verify_source_archive
from .data import DT, OUT, ROOT, load_arrays, load_recording, save_json, sha
from .metrics import road_geometry_scores


def audit_execution():
    frozen = json.loads((OUT / "execution_freeze.json").read_text())
    verify_frozen_assets(frozen["assets"])
    sources = dict(frozen["sources"])
    selection_paths = [(OUT / name).relative_to(ROOT).as_posix()
                       for name in ("cohort.csv", "selection_protocol.json")]
    verify_frozen_assets({name: sources.pop(name) for name in selection_paths})
    verify_source_archive(OUT / "execution_sources.zip", sources)
    cohort = pd.read_csv(OUT / "cohort.csv")
    plant = KinematicTrafficDynamics(DynamicsConfig(speed_max_mps=100))
    maximum_position = maximum_velocity = 0.0
    finite = first_action_equal = road_steps = 0
    outcomes = []
    statuses = json.loads((OUT / "execution_status.json").read_text())
    for r in cohort.itertuples():
        path = OUT / "runs" / (r.event_id + ".npz")
        status = statuses[r.event_id]
        assert sha(path) == status["output_sha256"]
        source = load_arrays(OUT / "sources" / (r.event_id + ".npz"))
        assert sha(OUT / "sources" / (r.event_id + ".npz")) == status["source_sha256"]
        data = load_arrays(path)
        for mode in ("frozen", "idm_mobil"):
            np.testing.assert_array_equal(
                data[mode + "_observed_actions"][:, 0],
                data[mode + "_rollout_actions"][:, 0],
            )
            first_action_equal += len(data[mode + "_rollout_actions"])
            states, actions = (
                data[mode + "_rollout_states"],
                data[mode + "_rollout_actions"],
            )
            before = np.concatenate(
                [
                    np.broadcast_to(source["states"][24, 1], (len(states), 1, 6)),
                    states[:, :-1],
                ],
                axis=1,
            )
            predicted = plant.step(
                torch.from_numpy(before),
                torch.from_numpy(actions),
                torch.ones(before.shape[:-1], dtype=torch.bool),
                DT,
            ).numpy()
            safe = ~np.maximum.accumulate(data[mode + "_rollout_crashed"], axis=1)
            # A pending upstream swept-collision impact can displace the target
            # in the next step; that step is included in backend contact flags.
            error = predicted - states
            if safe.any():
                maximum_position = max(
                    maximum_position, float(abs(error[..., :2][safe]).max())
                )
                maximum_velocity = max(
                    maximum_velocity, float(abs(error[..., 2:4][safe]).max())
                )
            assert np.isfinite(states).all() and np.isfinite(actions).all()
            finite += int(np.prod(states.shape[:2]))
            road_steps += int(data[mode + "_rollout_road_steps"])
            if r.split == "test":
                lanes = source["map_polylines"]
                lower = (lanes[:, 0, 1] - lanes[:, 0, 4] / 2).min()
                upper = (lanes[:, 0, 1] + lanes[:, 0, 4] / 2).max()
                real_y = source["states"][24:, 1, 1]
                departure, clearance = road_geometry_scores(source, states)
                real_departure, _ = road_geometry_scores(
                    source, source["states"][24:, 1]
                )
                centers = lanes[:, 0, 1]
                initial_lane = abs(centers - real_y[0]).argmin()
                observed_lanes = abs(real_y[:, None] - centers).argmin(-1)
                simulated_lanes = abs(states[..., 1, None] - centers).argmin(-1)
                terminal_distance = abs(
                    states[:, -5:, 1] - centers[simulated_lanes[:, -1, None]]
                )
                settled = (terminal_distance <= 0.35).all(1) & (
                    abs(states[:, -5:, 3]) <= 0.15
                ).all(1)
                outcomes.append(
                    {
                        "event_id": r.event_id,
                        "class": cohort.loc[
                            cohort.event_id == r.event_id, "class"
                        ].iloc[0],
                        "mode": mode,
                        "offroad_runs": int(departure.any(1).sum()),
                        "backend_lane_membership_outside_runs": int(
                            data[mode + "_rollout_offroad"].any(1).sum()
                        ),
                        "maximum_body_road_departure_m": float(
                            np.maximum(-clearance, 0).max()
                        ),
                        "collision_runs": int(
                            data[mode + "_rollout_crashed"].any(1).sum()
                        ),
                        "source_outside_lane_bounds": bool(
                            ((real_y < lower) | (real_y > upper)).any()
                        ),
                        "source_body_road_departure": bool(real_departure.any()),
                        "source_initial_body_road_departure": bool(real_departure[0]),
                        "new_road_departure_runs_given_initial_inside": 0
                        if real_departure[0]
                        else int(departure.any(1).sum()),
                        "source_nearest_lane_changed": bool(
                            (observed_lanes != initial_lane).any()
                        ),
                        "nearest_lane_change_runs": int(
                            (simulated_lanes != initial_lane).any(1).sum()
                        ),
                        "terminal_lane_agreement_fraction": float(
                            (simulated_lanes[:, -1] == observed_lanes[-1]).mean()
                        ),
                        "terminal_settled_fraction": float(settled.mean()),
                        "source_initial_y_m": float(real_y[0]),
                        "source_terminal_y_m": float(real_y[-1]),
                        "simulated_terminal_y_mean_m": float(states[:, -1, 1].mean()),
                    }
                )
    assert maximum_position < 5e-4 and maximum_velocity < 5e-5
    report = {
        "status": "pass",
        "assets_unchanged": True,
        "recorded_execution_sources_verified": True,
        "val_events": int((cohort.split == "val").sum()),
        "test_events": int((cohort.split == "test").sum()),
        "scoring_and_rollout_first_actions_bitwise_equal": first_action_equal,
        "finite_executed_target_frames": finite,
        "highway_road_steps": road_steps,
        "precontact_max_position_integration_residual_m": maximum_position,
        "precontact_max_velocity_integration_residual_mps": maximum_velocity,
    }
    _, road_class, _, _, vehicle_class = _highway_classes()
    report["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "Road_import": str(Path(inspect.getfile(road_class)).relative_to(ROOT)),
        "Vehicle_import": str(Path(inspect.getfile(vehicle_class)).relative_to(ROOT)),
    }
    save_json(OUT / "execution_audit.json", report)
    pd.DataFrame(outcomes).to_csv(OUT / "all_run_outcomes.csv", index=False)
    print(report, flush=True)


def support():
    cohort = pd.read_csv(OUT / "cohort.csv")
    cohort = cohort[cohort.split == "test"]
    rows = []
    for rid, group in cohort.groupby("recording"):
        rec, _, _ = load_recording(int(rid))
        for event in group.itertuples():
            source = load_arrays(OUT / "sources" / (event.event_id + ".npz"))
            s, v, d = source["states"], source["valid"], source["dimensions"]
            g, speed, lv, leader = physical_leader_observation(
                torch.from_numpy(s[24:25]),
                torch.from_numpy(v[24:25]),
                torch.from_numpy(d[None]),
            )
            phase = observed_maneuver(
                SimpleNamespace(
                    current=torch.from_numpy(s[24:25]),
                    current_valid=torch.from_numpy(v[24:25]),
                    history=torch.from_numpy(s[None, :25]),
                    history_valid=torch.from_numpy(v[None, :25]),
                    map_polylines=torch.from_numpy(source["map_polylines"][None]),
                    map_polyline_valid=torch.from_numpy(
                        source["map_polyline_valid"][None]
                    ),
                )
            )
            target = float(phase.target_y[0, 0])
            centers = source["map_polylines"][:, 0, 1]
            width = source["map_polylines"][abs(centers - target).argmin(), 0, 4]
            dx = s[24, :, 0] - s[24, 1, 0]
            neighbor = v[24].copy()
            neighbor[1] = False
            candidate = (
                neighbor & (abs(s[24, :, 1] - target) < width / 2) & (abs(dx) <= 115)
            )
            front, rear = (
                bool((candidate & (dx >= 0)).any()),
                bool((candidate & (dx < 0)).any()),
            )
            raw = rec.get_vehicle_track(event.vehicle).loc[event.frame]
            visible = (front or raw.frontSightDistance >= 115) and (
                rear or raw.backSightDistance >= 115
            )
            topology = (
                "both"
                if front and rear
                else "front"
                if front
                else "rear"
                if rear
                else "none"
            )
            row = {
                "event_id": event.event_id,
                "recording": rid,
                "class": group.loc[group.event_id == event.event_id, "class"].iloc[0],
                "speed_mps": float(speed[0, 1]),
                "gap_m": float(g[0, 1]) if leader[0, 1] >= 0 else None,
                "closing_mps": float(speed[0, 1] - lv[0, 1])
                if leader[0, 1] >= 0
                else None,
                "progress": float(phase.progress[0, 0]),
                "lateral_speed_mps": float(abs(s[24, 1, 3])),
                "history_frames": 25,
                "topology": topology if visible else "unknown_visibility",
                "visible_topology": topology,
                "topology_radius_m": 115,
                "all_recorded_same_direction_neighbors_included": True,
                "front_sight_m": float(raw.frontSightDistance),
                "back_sight_m": float(raw.backSightDistance),
            }
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "source_context.csv", index=False)
    frame.groupby(["class", "topology"]).size().rename("events").reset_index().to_csv(
        OUT / "topology_coverage.csv", index=False
    )
    features = ("speed_mps", "gap_m", "closing_mps", "progress", "lateral_speed_mps")
    train = {k: [] for k in features}
    for rid in recording_splits()["train"]:
        path = (
            ROOT
            / f"natural_dataset/highD/prepared/driver_behavior/interaction_response/recordings/{rid:02d}.npz"
        )
        with np.load(path) as z:
            mask = (z["gap"] > 0) & (z["gap"] < 150)
            for key, value in (
                ("speed_mps", z["speed"]),
                ("gap_m", np.where(mask, z["gap"], np.nan)),
                ("closing_mps", np.where(mask, z["speed"] - z["leader_speed"], np.nan)),
                ("progress", z["progress"]),
                ("lateral_speed_mps", z["lateral_speed"]),
            ):
                train[key].extend(value[np.isfinite(value)].tolist())
    bounds = {
        k: np.quantile(v, [0, 0.005, 0.995, 1]).tolist() for k, v in train.items()
    }
    save_json(
        OUT / "train_support_bounds.json",
        {
            "feature_quantiles": [0, 0.005, 0.995, 1],
            "bounds": bounds,
            "scope": "marginal observed ranges; not joint density, human counterfactual support, or an exclusion rule",
            "unavailable_in_train_response_cache": [
                "neighbor topology",
                "contiguous history length",
            ],
        },
    )
    process = pd.read_csv(OUT.parent / "handover_process/paired_process.csv")
    marked = process.copy()
    for name in features:
        if name not in marked:
            marked[name] = np.nan
        observed = frame[name].dropna()
        marked[name + "_outside_A_range"] = marked[name].notna() & (
            (marked[name] < observed.min()) | (marked[name] > observed.max())
        )
        marked[name + "_outside_Train_range"] = marked[name].notna() & (
            (marked[name] < bounds[name][0]) | (marked[name] > bounds[name][-1])
        )
        marked[name + "_outside_Train_central99"] = marked[name].notna() & (
            (marked[name] < bounds[name][1]) | (marked[name] > bounds[name][2])
        )
        marked[name + "_missing"] = marked[name].isna()
    marked["source_context_status"] = np.where(
        marked.scope == "original_pressure",
        "not_certified_full_context",
        np.where(
            marked.dataset == "controlled",
            "fully_specified_synthetic",
            "qualified_source_or_diagnostic",
        ),
    )
    marked.to_csv(OUT / "handover_support.csv", index=False)
