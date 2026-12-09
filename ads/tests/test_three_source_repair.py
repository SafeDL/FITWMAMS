"""Regressions for rare correction strata, finite-horizon labels and paired missingness."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ads.common import batch_evaluation
from ads.diffusion_planner.features import speed_condition
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.repair_evaluation import METRICS, paired_comparison, run_case
from ads.diffusion_planner.repair_objective import ActionSampler, near_term_loss, tracker_objective


def test_stratification_fills_a_batch_when_the_conventional_window_has_one_anchor():
    class Pool(list):
        @property
        def metadata(self):
            return self

    pool = Pool(dict(scene_id=f"r{i // 20}", instance_id=f"s{i // 10}", frame_id=i,
                     purpose="repair", action="deceleration" if i < 2 else "mild",
                     stage="start" if i == 0 else "after", critical_window=i == 0) for i in range(50))
    sampler = ActionSampler(pool, 20260926)
    for _ in range(3):
        batch = sampler.draw(32)
        assert len({s["frame_id"] for s in batch}) == 32
    resume = ActionSampler(pool, 20260926, state=deepcopy(sampler.state_dict()))
    assert resume.draw(32) == sampler.draw(32)
    assert sampler.report()["exposures"] == 4 * 32


def test_measured_stop_and_missing_speed_have_different_masks():
    stats = dict(mean=20., std=4.)
    np.testing.assert_array_equal(speed_condition(None, stats), [0., 0.])
    np.testing.assert_array_equal(speed_condition(0., stats), [-5., 1.])
    np.testing.assert_array_equal(speed_condition(24., stats), [1., 1.])


def test_near_loss_weights_time_groups_and_ignores_unobserved_suffixes():
    def sample(count):
        mask = np.arange(80)[None] < count
        return dict(instance_id="fixed", frame_id=0, rear_offset_m=1.4, future_valid=mask,
                    target=np.zeros((1, 80, 3), np.float32))

    speeds = torch.tensor([1.] * 2 + [3.] * 8)
    xy = torch.stack((speeds.cumsum(0) * .1, torch.zeros(10), torch.ones(10), torch.zeros(10)), -1)
    prediction = xy.unsqueeze(0).repeat(3, 1, 1).requires_grad_()
    policy = SimpleNamespace(device=torch.device("cpu"), native_sample=lambda *args, **kwargs: prediction)
    loss = near_term_loss(policy, [sample(10), sample(1), sample(0)], 20260926)
    # Full label: half Huber(1), half Huber(3). Short label: only Huber(1).
    assert float(loss.detach()) == pytest.approx(1.)
    loss.backward()
    assert prediction.grad.isfinite().all()
    assert prediction.grad[1, 1:].count_nonzero() == 0
    assert prediction.grad[2].count_nonzero() == 0


def test_tracker_loss_matches_its_own_rear_axle_labels_on_a_turn():
    time = np.arange(1, 81, dtype=np.float32) * .1
    heading = .08 * time
    pose = np.stack((18 * time, .7 * time**2, heading), -1)
    prediction = torch.tensor(np.stack((pose[:, 0], pose[:, 1], np.cos(heading), np.sin(heading)), -1))[None]
    policy = SimpleNamespace(native_sample=lambda *args, **kwargs: prediction)
    sample = dict(instance_id="turn", frame_id=0, rear_offset_m=1.46, target=pose[None],
                  future_valid=np.ones((1, 80), dtype=bool))
    assert float(tracker_objective(policy, [sample], 20260926)) == pytest.approx(0., abs=1e-8)


def test_successful_keep_supplies_the_tracker_offset_from_the_instance(tmp_path, instance):
    from ads.common.instances import file_hash
    from ads.diffusion_planner.capability_materials import KeepSamples
    from ads.common.nuplan.features import rear_offset

    path, trace = tmp_path / "instance.npz", tmp_path / "trace.npz"
    instance.save(path)
    np.savez(trace, states=np.repeat(instance.event.initial_states[None], 10, axis=0))
    record = dict(safety_failure=False, stalled=False, policy_random_mode="search",
                  policy_stream_id="stream", event_risk=.5)
    entry = dict(instance_path=str(path), trajectory=str(trace), trajectory_sha256=file_hash(trace),
                 record=record, traffic_qualification={"qualified": True})
    sample = KeepSamples({"keep": [entry], "protected_roots": []})[0]
    assert sample["rear_offset_m"] == rear_offset(instance.event.vehicle_dimensions)


def test_missing_candidate_cannot_manufacture_a_repair():
    def result(collision):
        record = dict.fromkeys(METRICS, False)
        record.update(collision=collision, collision_or_offroad=collision, progress_m=10.)
        return {"record": record}
    rows = {"official": [result(True), result(False), result(True)],
            "candidate": [result(False), {"missing": ["read failure"]}, result(True)]}
    stats = paired_comparison(rows, "official", "candidate", [0, 2])
    assert stats["valid_pairs"] == 2
    assert stats["metrics"]["collision"]["repaired"] == 1
    assert stats["worst_case"]["collision"]["added"] == 1
    assert stats["worst_case"]["collision"]["difference_after_minus_before"] == 0.


def test_nonfinite_plan_retries_the_same_case_then_records_both_failures(tmp_path, monkeypatch):
    policy = DiffusionPlannerPolicy(torch.nn.Identity(), {}, device="cpu")
    monkeypatch.setattr(policy, "_predict", lambda obs: np.full((80, 3), np.nan, np.float32))
    jobs = []

    def execute(job):
        jobs.append(job)
        return policy.predict({})

    monkeypatch.setattr(batch_evaluation, "execute", execute)
    outcome = run_case(("case.npz", tmp_path, "final_test"))
    assert jobs == [("case.npz", tmp_path, True), ("case.npz", tmp_path / "same_input_retry", True)]
    assert len(outcome["missing"]) == 2
    assert all("NonFiniteTrajectoryError" in reason for reason in outcome["missing"])


def test_pairing_identity_error_is_fatal(tmp_path, monkeypatch):
    calls = []

    def execute(job):
        calls.append(job)
        raise ValueError("Saved evaluation belongs to another policy/instance")

    monkeypatch.setattr(batch_evaluation, "execute", execute)
    with pytest.raises(ValueError, match="another policy/instance"):
        run_case(("case.npz", tmp_path, "final_test"))
    assert len(calls) == 1


def test_front_brake_policy_retains_official_braking_only_under_front_ttc_trigger(instance):
    from ads.diffusion_planner.front_brake_policy import FrontBrakePolicy

    class FixedSpeedPolicy:
        def __init__(self, target_mps):
            self.target_mps = target_mps
            self.device = "cpu"
            self.decision = 0
            self.calls = 0

        def reset(self, context):
            self.decision = 0

        def predict(self, observation, deterministic=True):
            self.calls += 1
            plan = np.column_stack((np.arange(1, 81) * 0.1 * self.target_mps, np.zeros((80, 2)))).astype(np.float32)
            return plan, None

    states = instance.event.initial_states.copy()
    states[0, :4] = [0.0, 0.0, 30.0, 0.0]
    states[1, :4] = [25.0, 0.0, 20.0, 0.0]  # gap ~ 20.2 m, closing 10 m/s -> TTC ~ 2.02 s <= 6 s
    scene = SimpleNamespace(
        states=states,
        valid=instance.event.valid,
        dimensions=instance.event.vehicle_dimensions,
        geometry=instance.event.geometry,
    )
    candidate = FixedSpeedPolicy(30.0)
    official = FixedSpeedPolicy(10.0)
    wrapper = FrontBrakePolicy(candidate, official)
    chosen, _ = wrapper.predict({"scene": scene})
    # Official requests strong braking while candidate releases it -> official plan retained.
    np.testing.assert_allclose(chosen[0, 0], 1.0, atol=1e-5)
    assert official.calls == 1

    # When front vehicle is opening (no closing TTC), candidate plan is kept without calling official.
    states_safe = states.copy()
    states_safe[1, 2] = 35.0
    scene_safe = SimpleNamespace(
        states=states_safe,
        valid=instance.event.valid,
        dimensions=instance.event.vehicle_dimensions,
        geometry=instance.event.geometry,
    )
    chosen_safe, _ = wrapper.predict({"scene": scene_safe})
    np.testing.assert_allclose(chosen_safe[0, 0], 3.0, atol=1e-5)
    assert official.calls == 1


def test_subset_metadata_and_project_storage():
    from pathlib import Path
    from ads.carl.repair_protocol import WORK as carl_work
    from ads.diffusion_planner.repair_cohorts import CANDIDATES, SUBSET_METADATA, WORK
    from tools.artifact_paths import resolve_artifact_path

    assert tuple(SUBSET_METADATA.keys()) == CANDIDATES
    assert len({row["scientific_id"] for row in SUBSET_METADATA.values()}) == 3
    canonical = Path("/media/hp/DATA/nuplan_workspace")
    alternate = Path("/media/hp/DATA1/nuplan_workspace")
    project = Path(__file__).resolve().parents[2]
    models = project / "results/ads/highD"
    assert WORK == models / "diffusion_planner/repair/execution"
    assert carl_work == models / "carl/repair/execution"
    retention = Path("data/nuplan-v1.1/retention/diffusion_planner/materials.json")
    for recorded_root in (canonical, alternate):
        assert resolve_artifact_path(recorded_root / retention) == (
            project / "results/ads/nuplan/data_protocol" / retention.relative_to("data")
        )
