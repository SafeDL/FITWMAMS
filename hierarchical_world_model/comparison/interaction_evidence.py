"""Reconstruct illustrative physical traces independently of the published aggregates."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from diffusion.highD import data
from diffusion.highD.train import load_checkpoint
from hierarchical_world_model.comparison import branches
from hierarchical_world_model.comparison import deepening_final as final
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.highD.evaluate_bridge_interventions import (
    controls_for_case,
)
from hierarchical_world_model.rounD.world import oriented_box_gap
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src.takeover import TakeoverController
from tools.artifact_paths import PROJECT_ROOT

# Five vehicles present throughout, with front and rear traffic in both lanes.
WINDOW = "nat_11_000480_003920"
RING = "160794d6f0d8740615fe90de9ad19979b4f34195f4176a59ed9959ecc8184012"
DT = 0.04
ONSET = 25


@torch.no_grad()
def deterministic_reference(row, arrays):
    """Decode one zero-latent reference. Never substitute it for the missing Test cache."""
    path = PROJECT_ROOT / "diffusion/highD/config.yaml"
    config = branches.load_yaml(path)
    folder = PROJECT_ROOT / "results/diffusion/highD"
    model, checkpoint = load_checkpoint(
        folder / "checkpoints/best_background_diffusion.pt", device=torch.device("cpu")
    )
    contract = checkpoint["dataset_contract"]
    bundle = data.load_data_bundle(config, path.parent)
    assert bundle.arrays["sequence_id"][row] == arrays["sequence_id"][row]
    dataset = data.BackgroundTrajectoryDataset(bundle, np.array([row]), contract)
    batch = next(iter(torch.utils.data.DataLoader(dataset)))
    condition, mask = batch["condition"], batch["target_mask"]
    residual = model.eval().sample_ddim(
        condition,
        mask,
        inference_steps=config["evaluation"]["ddim_steps"],
        initial_noise=torch.zeros_like(mask, dtype=condition.dtype),
    )
    active = mask[:, 0].reshape(1, 6, 2)[:, :, 0].numpy().astype(bool)
    plan = data.decode_residual_trajectory(
        residual.numpy(), batch["trajectory_reference"].numpy(), active, contract
    )
    truth = arrays["agent_states"][row, 25:174, 1:, :2]
    error = np.linalg.norm(plan[0] - truth, axis=-1)[:, active[0]].mean()
    archived = pd.read_csv(folder / "position_scores.csv").set_index("row_index")
    np.testing.assert_allclose(
        error, archived.at[row, "residual_zero_latent"], atol=2e-4
    )
    return plan


def straight_case(window=WINDOW, *, interventions=True):
    """Replay a five-vehicle window with common exogenous draws at 25 Hz."""
    cfg, arrays, rows, population, fit = pilot.data("highD", "test")
    (row,) = rows[arrays["sequence_id"][rows] == window]
    slots = np.flatnonzero(arrays["agent_valid"][row, 24])
    assert (
        slots.tolist() == [0, 1, 2, 5, 6]
        and arrays["agent_valid"][row, 24:174][:, slots].all()
    )
    admissions = {}
    size = arrays["vehicle_dimensions"][row, slots]
    plan = deterministic_reference(row, arrays)
    draws = branches.scene_randomness(arrays["sequence_id"][[row]], seed=branches.SEED)
    recorded = policy.straight(arrays["agent_states"][row, 24:174][:, slots])
    states, transfers, contacts = {"recorded": recorded}, {}, {}
    modes = ("tracking", "autonomous", "neutral")
    if interventions:
        modes += ("braking", "cut_in", "acceleration")
    for name in modes:
        kind = "neutral" if name in ("tracking", "autonomous") else name
        spec = {
            "kind": kind,
            "row": row,
            "onset_frame": ONSET,
            "brake_dose": 5,
            "source_y": 0,
            "target_y": -3.8,
        }
        controls = controls_for_case(spec, arrays)
        controller = None
        with ExitStack() as stack:
            if name != "tracking":
                cls = (
                    branches.AlwaysAutonomous
                    if name == "autonomous"
                    else TakeoverController
                )
                controller = cls(
                    branches.bridge.sample_theta(population, draws.driver_latent),
                    takeover_config=branches.bridge.TakeoverConfig(**cfg["takeover"]),
                    maneuver_latent=draws.maneuver_latent,
                    **branches.bridge.calibrated_mobil_parameters(fit["mobil"]),
                )
                if name != "autonomous":
                    stack.enter_context(
                        final.dual_gate(
                            "highD",
                            final.final_config("highD"),
                            2,
                            final.final_quantiles("highD"),
                        )
                    )
                    stack.enter_context(
                        patch.object(policy, "encoder_for", final.final_encoder)
                    )
                    stack.enter_context(policy.execute("highD", policy.V2))
            result = branches.highway_rollout(
                arrays,
                np.array([row]),
                plan,
                draws,
                controller=controller,
                ads_controls=controls[None],
                tracking_config=branches.TrackingConfig(**cfg["tracking"]),
            )
        assert result["road_step_calls"][0] == 149
        raw = np.concatenate([result["initial_states"][0, None], result["states"][0]])
        states[name] = policy.straight(raw[:, slots])
        # An admission is decided at the start of a step, a contact at its end.
        collision = result["pairs"][0].any((1, 2)) | result["crashed"][0].any(1)
        contacts[name] = np.flatnonzero(collision) + 1
        if name not in ("tracking", "autonomous"):
            owned = result["takeover_owned"][0][:, slots[1:] - 1]
            transfers[name] = np.where(owned.any(0), owned.argmax(0), -1)
            started = result["takeover_started"][0][:, slots[1:] - 1]
            np.testing.assert_array_equal(
                owned, np.logical_or.accumulate(started, axis=0)
            )
            admissions[name] = {}
            for event in controller.events:
                frame, slot = event["frame"], event["slot"]
                assert slot not in admissions[name] and event["batch"] == 0
                assert result["takeover_started"][0, frame, slot - 1]
                reason = int(result["takeover_reason"][0, frame, slot - 1])
                assert event["paired"] == (reason in (1, 2))
                admissions[name][slot] = (frame, event["source"], event["hop"], reason)
            assert len(admissions[name]) == started.sum()
            np.testing.assert_array_equal(
                states[name][: ONSET + 1], states["neutral"][: ONSET + 1]
            )
    return states, transfers, contacts, size, admissions


def cascade_case():
    """Replay a paired two-hop chain with the original ablation gate and frozen planner."""
    domain = "rounD"
    cases, roster, old = upgrades.panel_inputs(domain)
    item = upgrades.batch_items(cases, roster, domain, list(cases).index(RING))[0]
    directory = upgrades.folder(domain, "cascade")
    scenarios = pd.read_csv(directory / "rounD_scenarios.csv.gz")
    archive = scenarios[scenarios.instance == RING].set_index(
        "method", verify_integrity=True
    )
    events = pd.read_csv(directory / "rounD_events.csv.gz")
    traces = {}
    network = upgrades.bench.mech.panel.joint.traffic.policy("Base").network
    with upgrades.flow_decoder_graph(network):
        for mode in upgrades.HOPS:
            outputs, duration = upgrades.panel_run(domain, [item], mode)
            (output,) = outputs
            row, actual = upgrades.panel_row(
                domain, domain, mode, old, output, duration
            )
            assert row["instance"] == RING
            for key in (
                "physical_steps",
                "npc_npc_collision",
                "background_invalid",
                "handovers",
                "collision",
                "offroad",
                "violation",
                "triggers_hop1",
                "triggers_hop2",
            ):
                assert row[key] == archive.at[mode, key], (mode, key)
            fields = ["frame", "slot", "source", "hop", "paired"]
            expected = events[(events.instance == RING) & (events.method == mode)]
            assert expected[fields].sort_values("frame").to_dict("records") == [
                {key: event[key] for key in fields}
                for event in sorted(actual, key=lambda e: e["frame"])
            ]
            trace = output[1]
            assert trace["visible"].all() and trace["states"].shape[:2] == (150, 4)
            size = trace["size"]
            trace["gap"] = np.array(
                [
                    oriented_box_gap(frame[1, :3], size[1], frame[3, :3], size[3])
                    for frame in trace["states"]
                ]
            )
            assert (trace["gap"].min() <= 0) == row["npc_npc_collision"]
            traces[mode] = trace
    for trace in traces.values():
        np.testing.assert_allclose(trace["states"][:41], traces["hop1"]["states"][:41])
    return traces


def continuation_cases():
    """Replay all forced handovers and control only the prior IDM parameter draw."""
    from hierarchical_world_model.comparison.style_response import ARCHIVE, GROUPS

    roster = final.dc.benchmark_roster("highD", final.dc.recording_split("highD"))
    archive = pd.read_csv(ARCHIVE).set_index(
        ["window", "variant"], verify_integrity=True
    )
    values = {name: [] for name in GROUPS}
    headways = {name: [] for name in GROUPS}
    sample = pilot.points.bridge.sample_theta
    fixed = []

    def shared_theta(population, latent):
        # Zero latent gives the componentwise geometric centre in the training population.
        params = sample(population, np.zeros_like(latent))
        fixed.append(params.reshape(-1, 5)[0])
        assert (params == fixed[0]).all()
        return params

    def collect(jobs, mode, variant):
        for batch, _, states, *_ in pilot.high_batch(jobs, "test", variants=(variant,)):
            job = jobs.iloc[batch]
            observed, visible, size, _ = pilot.case("highD", "test", job.index_id)
            slot = int(job.slot)
            assert visible[50:, slot].all()
            own = states[50:, slot, :4]
            if mode == "population":
                values["recorded"].append(observed[50:, slot, :4])
                headways["recorded"].append(
                    pilot.headway(observed[51:], visible[51:], size, slot)
                )
            gap = pilot.headway(states[51:], visible[51:], size, slot)
            if mode != "fixed":
                label = policy.V1 if mode == "population" else upgrades.FULL
                ref = archive.loc[(job.window, label)]
                delta = own[1:, :2] - observed[51:, slot, :2]
                np.testing.assert_allclose(
                    (np.linalg.norm(delta, axis=1).mean(), own[1:, 3].mean(), gap),
                    (ref.ade_4s, ref.speed, ref.headway),
                    atol=1e-4,
                    equal_nan=True,
                )
            values[mode].append(own)
            headways[mode].append(gap)

    with patch.object(policy, "encoder_for", final.final_encoder):
        for jobs in final.dc.benchmark_batches("highD", roster):
            collect(jobs, "population", policy.V1)
            collect(jobs, "individual", policy.V2)
            with patch.object(pilot.points.bridge, "sample_theta", shared_theta):
                collect(jobs, "fixed", policy.V1)
    cases = {name: np.stack(rows) for name, rows in values.items()}
    assert all(x.shape == (500, 100, 4) for x in cases.values())
    for name in ("fixed", "individual"):
        np.testing.assert_array_equal(cases[name][:, 0], cases["population"][:, 0])
    cases["fixed_theta"] = fixed[0]
    cases.update({f"{k}_headway": np.array(v) for k, v in headways.items()})
    return roster, cases
