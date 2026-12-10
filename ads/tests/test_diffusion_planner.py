"""Diffusion planner materials, tracking, and repair tests."""


import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ads.common import batch_evaluation, expert
from ads.diffusion_planner.demonstrations import DemonstrationCache
from ads.common.environment import PolicyEnvironment
from ads.common.instances import UsageLedger, file_hash
from ads.common.nuplan.assets import official_path
from ads.common.nuplan.losses import OBJECTIVES, targets
from ads.common.nuplan.teacher import demonstration
from ads.common.randomness import PolicyRandomContext
from ads.common.reporting import write_json
from ads.common.setup import load_policy
from ads.common.world import FrozenWorldFactory
from ads.diffusion_planner import expert_materials, prepare_data
from ads.common.constraints import constrain_step, project_displacement
from ads.diffusion_planner.features import speed_condition
from ads.diffusion_planner.policy import DiffusionPlannerPolicy
from ads.diffusion_planner.reached_states import (
    ReachedCalls,
    ReachedSamples,
    capture,
    correct,
    query_frame,
    restore,
)
from ads.diffusion_planner.repair import (
    TRAINABLE_PREFIXES,
    UPDATE_RULE,
    configure_local_updates,
    evaluate_losses,
    gradients_at,
    normalized_schedule,
    retention_loss,
    train,
    training_mode,
    valid_counts,
)
from ads.diffusion_planner.repair_evaluation import METRICS, paired_comparison, run_case
from ads.diffusion_planner.repair_objective import (
    ActionSampler,
    near_term_loss,
    tracker_objective,
)
from ads.diffusion_planner.repair_paper_evidence import (
    choose_cases,
    outcome,
    paired_summary,
)
from ads.common.sampling import BalancedSampler

# --- test_diffusion_planner_materials ---

def tracking_report(states, path, success):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=states, controls=np.zeros((len(states) - 1, 2)))
    return {
        "success": success,
        "physics_steps": len(states) - 1,
        "trajectory_path": str(path),
        "trajectory_sha256": file_hash(path),
        "event_risk": 0.1,
        "helper_sha256": file_hash(
            Path(expert_materials.__file__).with_name("label_tracking.py")
        ),
    }


def test_untrackable_positive_expert_is_not_a_learning_label(
    instance, tmp_path, monkeypatch
):
    path = tmp_path / "instance.npz"
    instance.save(path)
    monkeypatch.setattr(expert_materials, "_output", tmp_path, raising=False)
    monkeypatch.setattr(expert_materials, "_factory", SimpleNamespace(steps=0), raising=False)
    monkeypatch.setattr(
        expert_materials, "_ledger", UsageLedger(tmp_path / "usage.sqlite"), raising=False
    )
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]

    def successful(value, factory, budget):
        return expert.TeacherExecution(
            expert.Candidate(0, 20),
            True,
            1,
            100,
            states,
            np.zeros((149, 2), np.float32),
        ), {
            "instance_hash": value.instance_hash,
            "candidates": 1,
            "qualified_demonstration": True,
        }

    monkeypatch.setattr(expert, "successful_expert", successful)
    monkeypatch.setattr(
        expert_materials,
        "check_labels",
        lambda *args, **kwargs: tracking_report(states, kwargs["trace_path"], False),
    )
    report = expert_materials.execute((instance.instance_hash, str(path), instance.assets))
    assert report["expert_success"]
    assert not report["qualified_demonstration"]
    assert report["samples"] == 0
    assert report["new_candidates"] == 1
    assert report["label_tracking_new_executions"] == 1


@pytest.mark.parametrize(
    "expert_success,tracking_success", [(True, True), (True, False), (False, False)]
)
def test_initial_expert_budget_includes_tracking_and_resume(
    instance, tmp_path, monkeypatch, expert_success, tracking_success
):
    path = tmp_path / "instance.npz"
    instance.save(path)
    monkeypatch.setattr(expert_materials, "_output", tmp_path, raising=False)
    monkeypatch.setattr(expert_materials, "_factory", SimpleNamespace(steps=0), raising=False)
    monkeypatch.setattr(
        expert_materials, "_ledger", UsageLedger(tmp_path / "usage.sqlite"), raising=False
    )
    lane = instance.event.geometry.nearest_lane(instance.event.initial_states[0, :2])
    monkeypatch.setattr(
        expert,
        "coarse_candidates",
        lambda event: [expert.Candidate(lane, 10 + i / 10) for i in range(64)],
    )
    monkeypatch.setattr(
        expert,
        "refine_candidates",
        lambda values: [expert.Candidate(lane, 20 + i / 10) for i in range(64)],
    )
    calls = []
    tracking_calls = []
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]

    def execute(value, factory, candidate):
        calls.append(candidate)
        return expert.TeacherExecution(
            candidate, expert_success, 1, 100, states, np.zeros((149, 2), np.float32)
        )

    def check(*args, **kwargs):
        tracking_calls.append(args[0].instance_hash)
        return tracking_report(states, kwargs["trace_path"], tracking_success)

    monkeypatch.setattr(expert, "execute_candidate", execute)
    monkeypatch.setattr(expert_materials, "check_labels", check)
    job = (instance.instance_hash, str(path), instance.assets)
    report = expert_materials.execute(job)
    assert report["candidate_budget"] == len(calls) == 127
    assert len(tracking_calls) == int(expert_success)
    assert report["new_world_executions"] == 127 + int(expert_success)
    assert report["candidate_and_tracking_executions"] <= 128
    assert report["expert_execution_budget"] == 128
    assert report["qualified_demonstration"] == (expert_success and tracking_success)
    if not report["qualified_demonstration"]:
        assert report["samples"] == 0
    resumed = expert_materials.execute(job)
    assert resumed["resumed"]
    assert (
        resumed["candidate_and_tracking_executions"]
        == report["candidate_and_tracking_executions"]
    )
    assert len(calls) == 127
    assert len(tracking_calls) == int(expert_success)
    cached = tmp_path / "experts/inputs" / (instance.instance_hash + ".json")
    previous = json.loads(cached.read_text())
    previous.pop("expert_protocol")
    cached.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="different execution protocol"):
        expert_materials.execute(job)
    assert len(calls) == 127
    assert len(tracking_calls) == int(expert_success)


def test_correction_labels_use_observed_history_and_future(instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    frame = 50
    sample = demonstration(instance, states, "diffusion_planner", frames=[frame])[0]
    assert sample["frame_id"] == frame
    assert sample["instance_id"] == instance.instance_hash
    assert sample["observation"]["history_valid"][:, 0].all()
    assert sample["future_valid"][0].sum() == 39
    np.testing.assert_array_equal(sample["target"][~sample["future_valid"]], 0)


def test_last_decisions_have_partial_labels_without_fabricating_future(instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    samples = demonstration(instance, states, "diffusion_planner")
    last = samples[-1]
    assert last["frame_id"] == 145
    assert last["future_valid"][0].sum() == 1
    np.testing.assert_array_equal(last["target"][~last["future_valid"]], 0)


# --- test_full_native_materials.py: The full-pool protocol processes reserves without replacing historical reports. ---

def candidate(purpose, index):
    return {
        "log": f"{purpose}_{index}",
        "token": str(index),
        "purpose": purpose,
        "session": f"{purpose}_{index}",
        "city": "boston",
        "tags": [],
    }


def test_full_pool_processes_every_reserve_and_resumes(tmp_path, monkeypatch):
    manifest = {
        "scenes": {
            purpose: {
                "selected": [candidate(purpose, 0)],
                "reserve": [candidate(purpose, i) for i in (1, 2, 3)],
            }
            for purpose in prepare_data.COUNTS
        }
    }
    root = tmp_path / "sources"
    root.mkdir()
    manifest_path, config = root / "scenes.json", root / "args.json"
    write_json(manifest_path, manifest)
    write_json(config, {})
    full = root / "diffusion_planner"
    subset = full / "materials_subset.json"
    write_json(subset, {"historical_subset": True})
    subset_before = subset.read_bytes()
    monkeypatch.setattr(prepare_data, "ROOT", root)
    monkeypatch.setattr(prepare_data, "MATERIAL_ROOT", full)
    monkeypatch.setattr(prepare_data, "MATERIAL_REPORT", full / "materials.json")
    monkeypatch.setattr(prepare_data, "MANIFEST", manifest_path)
    monkeypatch.setattr(prepare_data, "CONFIG", config)
    monkeypatch.setattr(prepare_data, "select_scenes", lambda: manifest)
    monkeypatch.setattr(prepare_data, "ProcessPoolExecutor", ThreadPoolExecutor)
    calls = []

    def encode(row, directory):
        calls.append((row["purpose"], row["token"]))
        identity = prepare_data.json_hash([row["log"], row["token"]])
        result = {"scene_id": identity, "source": row}
        if row["token"] == "1":
            return {**result, "excluded": "ValueError: No valid native route"}
        path = directory / (identity + ".npz")
        path.write_bytes(b"feature")
        return {**result, "path": str(path), "sha256": prepare_data.file_hash(path)}

    monkeypatch.setattr(prepare_data, "encode_scene", encode)
    report = prepare_data.prepare(workers=2)
    assert len(calls) == 8
    assert all(report["coverage"][p]["candidates"] == 4 for p in prepare_data.COUNTS)
    assert all(report["coverage"][p]["scenes"] == 3 for p in prepare_data.COUNTS)
    assert len(report["excluded"]) == 2
    assert (full / "materials.json").exists()
    assert subset.read_bytes() == subset_before
    assert prepare_data.prepare(workers=2) == report
    assert len(calls) == 8


def test_reserve_session_leakage_is_rejected():
    a, b = candidate("replay", 1), candidate("development", 1)
    b["session"] = a["session"]
    manifest = {
        "scenes": {
            "replay": {"selected": [], "reserve": [a]},
            "development": {"selected": [b], "reserve": []},
        }
    }
    with pytest.raises(ValueError, match="sessions overlap"):
        prepare_data.all_candidates(manifest)


# --- test_native_noise_masks.py: Native corruption paths retain noise where future labels are unavailable. ---

@pytest.fixture(params=("diffusion_planner",))
def native_policy(request):
    torch.set_num_threads(1)
    policy = load_policy(request.param, official_path(request.param), device="cpu")
    policy.network.train()
    return policy


def sample_for(instance, algorithm):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    return demonstration(instance, states, algorithm)[0]


def decoder_for(policy):
    return policy.network.decoder.decoder.dit


def decoder_valid(policy, sample):
    _, valid = targets([sample], policy.device, 11)
    current = torch.ones_like(valid[:, :, :1])
    return torch.cat((current, valid), dim=2)[..., None].expand(-1, -1, -1, 4)


def test_unobserved_future_keeps_noise_but_has_no_label_gradient(
    native_policy, instance
):
    policy = native_policy
    sample = sample_for(instance, policy.algorithm)
    captured = {}

    def capture_input(module, args):
        captured["input"] = args[0].detach().clone()

    def capture_output(module, args, output):
        output.retain_grad()
        captured["output"] = output

    decoder = decoder_for(policy)
    before = decoder.register_forward_pre_hook(capture_input)
    after = decoder.register_forward_hook(capture_output)
    torch.manual_seed(20260926)
    loss = OBJECTIVES[policy.algorithm](policy, [sample])
    loss.backward()
    before.remove()
    after.remove()
    valid = decoder_valid(policy, sample)
    noisy = captured["input"].reshape(valid.shape)
    gradient = captured["output"].grad.reshape(valid.shape)
    # Present ego's unavailable tail is stochastic input, never a zero trajectory.
    ego_noisy = noisy[:, :1]
    ego_valid = valid[:, :1]
    assert torch.count_nonzero(ego_noisy[~ego_valid]) > 0
    assert torch.count_nonzero(gradient[~valid]) == 0
    assert torch.count_nonzero(gradient[valid]) > 0


def test_unknown_label_values_cannot_change_corruption_or_loss(native_policy, instance):
    policy = native_policy
    sample = sample_for(instance, policy.algorithm)
    changed = deepcopy(sample)
    changed["target"][~changed["future_valid"]] = 100000
    inputs = []
    handle = decoder_for(policy).register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach().clone())
    )
    with torch.no_grad():
        torch.manual_seed(20260926)
        original = OBJECTIVES[policy.algorithm](policy, [sample])
        torch.manual_seed(20260926)
        modified = OBJECTIVES[policy.algorithm](policy, [changed])
    handle.remove()
    torch.testing.assert_close(original, modified, rtol=0, atol=0)
    torch.testing.assert_close(inputs[0], inputs[1], rtol=0, atol=0)


def test_diffusion_partial_neighbor_future_matches_official_objective(instance):
    from ads.diffusion_planner.upstream.loss import diffusion_loss_func

    torch.set_num_threads(1)
    policy = load_policy(
        "diffusion_planner", official_path("diffusion_planner"), device="cpu"
    )
    sample = sample_for(instance, policy.algorithm)
    sample["future_valid"][0] = True
    sample["future_valid"][1, 40:] = False
    sample["target"][0, :, 0] = np.arange(1, 81) * 2.0
    policy.network.train()
    inputs = []
    handle = decoder_for(policy).register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach().clone())
    )
    with torch.no_grad():
        torch.manual_seed(20260926)
        actual = OBJECTIVES[policy.algorithm](policy, [sample])
        target, valid = targets([sample], policy.device, 11)
        future = torch.cat(
            (target[..., :2], target[..., 2:3].cos(), target[..., 2:3].sin()), -1
        )
        future = torch.where(valid[..., None], future, 0)
        torch.manual_seed(20260926)
        losses, _ = diffusion_loss_func(
            policy.network,
            policy.inputs([sample["features"]]),
            policy.network.sde.marginal_prob,
            (future[:, 0], future[:, 1:], ~valid[:, 1:]),
            policy.args.state_normalizer,
            {},
            policy.args.diffusion_model_type,
        )
    handle.remove()
    expected = losses["ego_planning_loss"] + losses["neighbor_prediction_loss"]
    torch.testing.assert_close(inputs[0], inputs[1], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


# --- test_protected_repair_roots.py: Dangerous validation is observed by search but excluded from all learning. ---

def test_search_ancestor_can_be_held_out_before_repair(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(instance, "search")
    ledger.protect_roots([instance.root_sample_id])
    ledger.register(instance, "development")
    child = replace(instance, parent_id=instance.instance_hash)
    with pytest.raises(ValueError, match="Protected"):
        ledger.register(child, "repair")
    cache = DemonstrationCache(
        tmp_path / "experts",
        None,
        algorithm="diffusion_planner",
        candidate_budget=128,
        ledger=ledger,
    )
    with pytest.raises(ValueError, match="Protected"):
        cache.get(child)
    with pytest.raises(ValueError, match="Protected"):
        BalancedSampler(
            [{"scene_id": child.root_sample_id}],
            0,
            protected_roots=[instance.root_sample_id],
        )


def test_ancestor_cannot_be_relabelled_validation_after_learning(instance, tmp_path):
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(instance, "repair")
    with pytest.raises(ValueError, match="already used for repair"):
        ledger.protect_roots([instance.root_sample_id])


# --- test_repair_paper_evidence.py: Paper summaries must retain regressions and distinguish traffic-wide repair. ---

def record(*, collision=False, offroad=False, background=False, progress=100):
    return dict(
        collision=collision,
        offroad=offroad,
        collision_or_offroad=collision or offroad,
        full_traffic_safe=not (collision or offroad or background),
        avoidable_stop=False,
        stalled=False,
        progress_m=progress,
    )


def test_avoiding_ego_contact_is_not_clean_repair_with_background_failure():
    before = record(collision=True)
    assert outcome(before, record()) == "repaired"
    assert outcome(before, record(background=True)) == "persistent"
    assert outcome(before, record(offroad=True)) == "persistent"
    assert outcome(record(), record(collision=True)) == "regression"
    assert outcome(record(), record(offroad=True)) == "regression"


def test_progress_retention_excludes_original_collision_censoring():
    before = [record(collision=True, progress=5), record(progress=100)]
    after = [record(progress=90), record(progress=90)]
    result = paired_summary(before, after)
    assert result["progress"]["paired_mean_change_m"] > 0
    assert result["progress_on_original_safe_inputs"]["n"] == 1
    assert result["progress_on_original_safe_inputs"]["paired_mean_change_m"] == -10
    assert result["progress_on_original_safe_inputs"]["cases_losing_more_than_5m"] == 1


def test_gif_selection_keeps_adverse_cases_and_is_order_invariant():
    identities = [{"instance_id": name} for name in ("b", "a", "c", "d")]
    contexts = [
        dict(instance_id=r["instance_id"], contexts=["rear_closing"])
        for r in identities
    ]
    before = [
        record(collision=True),
        record(collision=True),
        record(collision=True),
        record(),
    ]
    after = [
        record(progress=110),
        record(progress=80),
        record(collision=True),
        record(collision=True),
    ]
    selected, coverage = choose_cases(
        "tail_generated", identities, contexts, dict(official=before, recent=after)
    )
    reverse, _ = choose_cases(
        "tail_generated",
        identities[::-1],
        contexts[::-1],
        dict(official=before[::-1], recent=after[::-1]),
    )
    assert selected == reverse
    assert [r["identity"]["instance_id"] for r in selected] == ["a", "c", "d"]
    assert {r["outcome"] for r in selected} == {"repaired", "persistent", "regression"}
    assert any(r["eligible"] == 0 for r in coverage)


# --- test_diffusion_planner_repair ---


@pytest.fixture
def policy():
    torch.set_num_threads(1)
    return load_policy(
        "diffusion_planner", official_path("diffusion_planner"), device="cpu"
    )


def material(instance):
    states = np.tile(instance.event.initial_states, (150, 1, 1))
    states[:, :, :2] += np.arange(150)[:, None, None] * 0.04 * states[:, :, 2:4]
    sample = demonstration(instance, states, "diffusion_planner")[0]
    sample.update(
        scene_id=instance.instance_hash, domain="synthetic", label_source="expert"
    )
    return sample


def test_initial_optimizer_state_and_raw_match_official_deployment(policy):
    assert policy.optimizer_state is None
    assert policy.repair_state is None
    for name, value in policy.network.state_dict().items():
        assert torch.equal(value, policy.training_state[name])
        assert torch.equal(value, policy.ema_state[name])


def test_native_keep_control_performs_real_updates_without_corrective_labels(
    policy, instance
):
    sample = material(instance)
    before = {n: p.clone() for n, p in policy.network.state_dict().items()}
    report = train(
        policy,
        {"native": [sample], "keep": [sample]},
        updates=1,
        seed=20260926,
        correction_weight=0,
    )
    assert report["gradient_updates"] == 1
    assert report["batch_size"] == 96
    assert report["category_samples"]["correction"] == 0
    assert policy.repair_state["batch_quotas"]["correction"] == 0
    assert "correction" not in policy.repair_state["samplers"]
    changed = [
        n for n, p in policy.training_state.items() if not torch.equal(p, before[n])
    ]
    assert changed and all(n.startswith(TRAINABLE_PREFIXES) for n in changed)


def test_normalized_clock_resume_matches_uninterrupted_raw_and_ema(
    policy, instance, tmp_path
):
    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ("native", "keep", "new_failure")}
    schedule = normalized_schedule(4, 2, 1e-5, 0.999)
    arguments = {
        "seed": 20260926,
        "phase_updates": 4,
        "learning_rate": schedule["learning_rate"],
        "ema_decay": schedule["ema_decay"],
    }
    train(policy, banks, updates=4, **arguments)
    interrupted = load_policy(
        "diffusion_planner", official_path("diffusion_planner"), device="cpu"
    )
    train(interrupted, banks, updates=2, **arguments)
    interrupted.save(tmp_path / "interrupted.pth")
    resumed = load_policy(
        "diffusion_planner", tmp_path / "interrupted.pth", device="cpu"
    )
    train(resumed, banks, updates=2, phase_offset=2, **arguments)
    for name, value in policy.network.state_dict().items():
        assert torch.equal(value, resumed.network.state_dict()[name])
        assert torch.equal(policy.training_state[name], resumed.training_state[name])
    assert policy.repair_state["samplers"] == resumed.repair_state["samplers"]
    assert resumed.repair_state["training_elapsed_s"] > 0


def test_fixed_teacher_constraint_has_live_local_gradients(policy, instance):
    teacher = load_policy(
        "diffusion_planner", official_path("diffusion_planner"), device="cpu"
    )
    teacher.network.eval().requires_grad_(False)
    names = configure_local_updates(policy)
    assert all(name.startswith(TRAINABLE_PREFIXES) for name in names)
    sample = material(instance)
    unchanged = retention_loss(policy, teacher, [sample])
    assert unchanged.item() < 1e-10  # no-grad attention can select a different kernel
    assert unchanged.requires_grad
    with torch.no_grad():
        policy.network.decoder.decoder.dit.final_layer.proj[-1].bias.add_(0.01)
    changed = retention_loss(policy, teacher, [sample])
    assert changed.item() > 0
    changed.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in policy.network.parameters()
        if p.requires_grad
    )
    assert all(p.grad is None for p in teacher.network.parameters())
    assert all(
        p.grad is None for p in policy.network.parameters() if not p.requires_grad
    )
    training_mode(policy, True)
    assert not policy.network.encoder.training
    assert not policy.network.decoder.decoder.dit.route_encoder.training
    assert policy.network.decoder.decoder.dit.blocks[2].training


def test_mixed_repair_preserves_frozen_state_and_restores_native_ema(
    policy, instance, tmp_path
):
    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ("native", "keep", "new_failure")}
    captured = []

    def save(model, update):
        model.save(tmp_path / "policy.pth")
        captured.append(update)

    report = train(policy, banks, updates=2, seed=20260926, checkpoint=save)
    assert captured == [2]
    assert report["frozen_state_unchanged"]
    assert report["batch_size"] == 128
    assert report["category_samples"] == {"native": 128, "keep": 64, "correction": 64}
    assert report["cumulative_updates"] == 2
    assert report['update_rule'] == UPDATE_RULE
    assert any(not torch.equal(value, policy.training_state[name])
               for name, value in policy.network.state_dict().items())
    restored = load_policy("diffusion_planner", tmp_path / "policy.pth", device="cpu")
    assert restored.repair_state == policy.repair_state
    for name, value in policy.network.state_dict().items():
        assert torch.equal(value, restored.network.state_dict()[name])
        assert torch.equal(policy.training_state[name], restored.training_state[name])
    assert restored.optimizer_state is not None
    policy.export_native(tmp_path / "native/model.pth")
    native_payload = torch.load(tmp_path / "native/model.pth", weights_only=True)
    assert native_payload["ads_repair"] is None
    assert native_payload["ads_optimizer"] is None
    native = load_policy(
        "diffusion_planner", tmp_path / "native/model.pth", device="cpu"
    )
    for name, value in policy.network.state_dict().items():
        assert torch.equal(value, native.network.state_dict()[name])
    assert native.optimizer_state is None
    from ads.common.nuplan.export import export_verified

    verified = export_verified(
        tmp_path / "policy.pth", tmp_path / "official_loader/model.pth", sample
    )
    assert verified["weights_only_load"]
    assert verified["output_max_abs_difference"] == 0


def test_native_export_supplies_measured_speed(policy, instance, tmp_path):
    from ads.common.nuplan.export import export_verified

    policy.enable_measured_speed(4.0, 1.5)
    with torch.no_grad():
        policy.network.decoder.speed_projection.weight[:, 1].copy_(
            torch.linspace(-1., 1., policy.args.hidden_dim)
        )
    source = tmp_path / "source.pth"
    policy.export_native(source)
    verified = export_verified(source, tmp_path / "export/model.pth", material(instance))
    assert verified["output_max_abs_difference"] == 0


def test_successful_execution_is_retained_without_native_future_supervision(
    policy, instance, monkeypatch
):
    from ads.diffusion_planner import repair

    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ("native", "keep", "new_failure")}
    for name, samples in banks.items():
        samples[0]["domain"] = name
    banks["keep"][0]["label_source"] = "policy_success"
    bias = policy.network.decoder.decoder.dit.final_layer.proj[-1].bias
    name = next(
        name for name, value in policy.network.named_parameters() if value is bias
    )
    with torch.no_grad():
        bias.add_(0.01)
    deployment = bias.detach().clone()
    policy.ema_state[name] = deployment.clone()
    policy.training_state[name] = deployment.clone() + 0.2
    supervised, retained = [], []

    def native_loss(student, samples, **kwargs):
        supervised.extend(samples)
        return (
            student.network.decoder.decoder.dit.final_layer.proj[-1]
            .bias.square()
            .mean()
        )

    def keep_loss(student, teacher, samples, **kwargs):
        retained.extend(samples)
        assert all(not p.requires_grad for p in teacher.network.parameters())
        return (
            student.network.decoder.decoder.dit.final_layer.proj[-1]
            .bias.square()
            .mean()
        )

    monkeypatch.setattr(repair, "diffusion_loss", native_loss)
    monkeypatch.setattr(repair, "retention_loss", keep_loss)
    report = train(policy, banks, updates=1, seed=20260926)
    assert {s["domain"] for s in supervised} == {"native", "new_failure"}
    assert {s["domain"] for s in retained} == {"native", "keep"}
    assert report["category_samples"]["native"] == 64
    assert report["exposure"]["keep"]["exposures"] == 32
    assert report["successful_reference"] == "official_initial_deployment"


def test_student_and_ema_constraints_use_their_own_saved_precision_displacements(
    policy, instance, monkeypatch
):
    from ads.diffusion_planner import repair
    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ('native', 'keep', 'new_failure')}
    initial = {n: v.clone() for n, v in policy.ema_state.items()}
    references = []
    original_gradients_at = repair.gradients_at

    def checked_gradients(parameters, reference, objectives):
        expected = torch.cat([initial[n].reshape(-1) for n, p in
                              policy.network.named_parameters() if p.requires_grad])
        assert torch.equal(reference, expected)
        references.append(reference.clone())
        return original_gradients_at(parameters, reference, objectives)

    monkeypatch.setattr(repair, 'gradients_at', checked_gradients)
    train(policy, banks, updates=1, seed=20260926, phase_updates=2)
    initial = {n: v.clone() for n, v in policy.ema_state.items()}
    train(policy, banks, updates=1, seed=20260926, phase_updates=2, phase_offset=1)
    assert len(references) == 2
    for row in policy.repair_state['losses']:
        assert row['ema_gradient_reference'] == 'ema_before_update'
        for name in ('student_constraint', 'ema_constraint'):
            assert max(row[name]['actual_normalized_dots'], default=0) <= 1e-9


def test_cannot_resume_projected_legacy_training(policy, instance):
    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ('native', 'keep', 'new_failure')}
    train(policy, banks, updates=1, seed=20260926)
    policy.repair_state['schema'] = 'dp_capability_preserving_repair_full'
    with pytest.raises(ValueError, match='update rule'):
        train(policy, banks, updates=1, seed=20260926)


def test_second_phase_preserves_optimizer_and_changes_only_declared_schedule(
    policy, instance, monkeypatch
):
    from ads.diffusion_planner import repair
    sample = material(instance)
    banks = {name: [deepcopy(sample)] for name in ('native', 'keep', 'new_failure')}

    def loss(student, samples, **kwargs):
        return student.network.decoder.decoder.dit.final_layer.proj[-1].bias.square().mean()

    monkeypatch.setattr(repair, 'diffusion_loss', loss)
    monkeypatch.setattr(repair, 'retention_loss', lambda student, teacher, samples, **kw:
                        loss(student, samples))
    train(policy, banks, updates=2, seed=20260926, learning_rate=5e-6, ema_decay=.9995)
    visits = policy.repair_state['samplers']['native']['visits'][0]
    train(policy, banks, updates=1, seed=20260926, phase_index=2,
          learning_rate=1e-5, ema_decay=.999, critical_visits=4)
    assert policy.repair_state['gradient_updates'] == 3
    assert policy.repair_state['phase_start'] == 2
    assert policy.repair_state['samplers']['native']['visits'][0] == visits + 64
    assert {int(v['step']) for v in policy.optimizer_state['state'].values()} == {3}
    with pytest.raises(ValueError, match='at most two'):
        train(policy, banks, updates=1, seed=20260926, phase_index=3)


def test_fixed_validation_repeats_noise_and_preserves_training_rng(policy, instance):
    sample = material(instance)
    pools = {'native': [sample], 'native_teacher': [sample], 'keep': [sample], 'safe': [sample]}
    rng = torch.get_rng_state().clone()
    first = evaluate_losses(policy, policy, pools)
    assert torch.equal(rng, torch.get_rng_state())
    second = evaluate_losses(policy, policy, pools)
    assert first == second
    assert first['keep']['loss'] == 0
    assert first['native_teacher']['loss'] == 0
    assert first['safe']['valid_ego_neighbor_positions'][0] < 80


def test_only_successful_material_does_not_trigger_a_repair(policy, instance):
    sample = material(instance)
    sample["label_source"] = "policy_success"
    original = deepcopy(policy.network.state_dict())
    report = train(policy, {"keep": [sample]}, updates=1, seed=20260926)
    assert report["gradient_updates"] == 0
    assert report["skipped"] == "no_qualified_demonstrations"
    assert all(
        torch.equal(value, original[name])
        for name, value in policy.network.state_dict().items()
    )


def test_validation_instances_cannot_become_learning_material(instance, tmp_path):
    validation = replace(instance, purpose="development")
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    ledger.register(validation, "development")
    for purpose in ("repair", "search", "final_test"):
        with pytest.raises(ValueError, match="development evaluation"):
            ledger.register(validation, purpose)
    cache = DemonstrationCache(
        tmp_path / "expert", None, algorithm="diffusion_planner", candidate_budget=128
    )
    with pytest.raises(ValueError, match="development"):
        cache.get(validation)


def test_expert_prefers_original_intent_over_higher_progress(instance):
    from ads.common.expert import Candidate, TeacherExecution, expert_rank

    states = np.tile(instance.event.initial_states, (150, 1, 1))
    controls = np.zeros((149, 2), np.float32)
    lane = instance.event.geometry.nearest_lane(states[0, 0, :2])
    normal = TeacherExecution(Candidate(lane, 20), True, 1, 120, states, controls)
    faster = replace(normal, candidate=Candidate(lane, 24), reward=100, progress=144)
    assert expert_rank(normal, instance.event) > expert_rank(faster, instance.event)


def test_world_history_window_preserves_full_policy_history(instance):
    from types import SimpleNamespace

    from conftest import SmallWorld

    from ads.common.environment import PolicyEnvironment

    class HistoryWorld(SmallWorld):
        cfg = SimpleNamespace(history_frames=25)

        def reset(self, *args, **kwargs):
            assert kwargs["initial_history"].shape == (1, 25, 7, 6)
            assert kwargs["initial_history_valid"].shape == (1, 25, 7)
            return super().reset(*args, **kwargs)

    history = np.tile(instance.event.initial_states, (51, 1, 1))
    valid = np.tile(instance.event.valid, (51, 1))
    empirical = replace(
        instance,
        event=replace(
            instance.event, initial_history=history, initial_history_valid=valid
        ),
        source_kind="empirical_natural",
    )
    empirical = replace(
        empirical, event=replace(empirical.event, event_id=empirical.instance_hash)
    )
    env = PolicyEnvironment(
        "diffusion_planner", [empirical], lambda event: HistoryWorld()
    )
    observation, _ = env.reset()
    assert len(empirical.event.initial_history) == 51
    assert observation["history_valid"][:, 0].all()


# --- test_capability_updates.py: Coverage, ancestry weighting and AdamW-displacement retention checks. ---

def test_full_coverage_preserves_reference_learning_rate_mass_and_ema_age():
    from ads.diffusion_planner.repair import normalized_schedule

    reference, learning_rate, decay = 250, 1e-5, 0.999
    mass = learning_rate * np.maximum(0.1, 1 - np.arange(reference) / reference).sum()
    for updates in (250, 500, 21817):
        schedule = normalized_schedule(updates, reference, learning_rate, decay)
        actual = (
            schedule["learning_rate"]
            * np.maximum(0.1, 1 - np.arange(updates) / updates).sum()
        )
        np.testing.assert_allclose(actual, mass, rtol=1e-12)
        np.testing.assert_allclose(
            schedule["ema_decay"] ** updates, decay**reference, rtol=1e-11
        )


def test_scene_coverage_precedes_repetition_and_resume_is_exact():
    samples = [
        {"scene_id": str(i), "instance_id": str(i), "frame_id": j}
        for i in range(20)
        for j in range(3)
    ]
    sampler = BalancedSampler(samples, 20260926)
    first = sampler.draw(20)
    assert len({s["scene_id"] for s in first}) == 20
    state = sampler.state_dict()
    restored = BalancedSampler(samples, 0, state=state)
    assert sampler.draw(61) == restored.draw(61)


def test_more_descendants_do_not_increase_ancestor_weight():
    samples = [
        {"scene_id": root, "instance_id": root + str(i)}
        for root, count in (("a", 100), ("b", 1), ("c", 4))
        for i in range(count)
    ]
    sampler = BalancedSampler(samples, 5)
    sampler.draw(len(samples))
    counts = sampler.report()["root_visits"]
    assert sampler.report()["visited_instances"] == len(samples)
    sampler.draw(600)
    assert {
        n - counts[root] for root, n in sampler.report()["root_visits"].items()
    } == {200}


def test_new_query_material_extends_ancestor_sampler_without_resetting_exposure():
    samples = [{"scene_id": "a", "instance_id": "initial"}]
    sampler = BalancedSampler(samples, 5)
    sampler.draw(5)
    extended = samples + [{"scene_id": "a", "instance_id": "query"}]
    resumed = BalancedSampler(extended, 5, state=sampler.state_dict())
    drawn = resumed.draw(4)
    assert {s["instance_id"] for s in drawn} == {"initial", "query"}
    assert resumed.report()["exposures"] == 9


def test_projection_is_closest_feasible_point_for_two_constraints():
    delta = torch.tensor([2.0, 3.0])
    gradients = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    projected, report = project_displacement(delta, gradients)
    assert torch.allclose(projected, torch.zeros(2, dtype=torch.float64))
    assert report["active_constraints"] == 2
    projected, _ = project_displacement(torch.tensor([-1.0, 2.0]), gradients)
    assert torch.allclose(projected, torch.tensor([-1.0, 0.0], dtype=torch.float64))
    opposite = [torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])]
    projected, _ = project_displacement(delta, opposite)
    assert torch.allclose(projected, torch.tensor([0.0, 3.0], dtype=torch.float64))


def test_constraint_applies_after_adamw_preconditioning_and_decay():
    parameter = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.1)
    gradient = torch.tensor([1.0, 1.0])
    before = parameter.detach().clone()
    parameter.grad = torch.tensor([-1.0, 2.0])
    optimizer.step()
    unconstrained = parameter.detach().clone()
    report = constrain_step([parameter], before, [gradient, torch.zeros(2)])
    assert gradient.dot(parameter.detach() - before) <= 1e-7
    assert np.isfinite(report["actual_step_norm"])
    assert not torch.equal(parameter, before)
    assert not torch.equal(unconstrained, before)


def test_fp32_boundary_rounding_preserves_high_dimensional_updates():
    """A small inward correction keeps useful updates without relaxing GEM."""
    generator = torch.Generator().manual_seed(20260926)
    for _ in range(12):
        before = torch.randn(4096, generator=generator) * 2
        gradients = [torch.randn(4096, generator=generator) for _ in range(2)]
        proposal = torch.randn(4096, generator=generator) * 1e-5
        for gradient in gradients:
            proposal += 1e-4 * gradient / gradient.norm()
        parameter = torch.nn.Parameter(before + proposal)
        ideal, _ = project_displacement(
            parameter.detach().double() - before.double(), gradients
        )
        report = constrain_step([parameter], before, gradients)
        actual = parameter.detach().double() - before.double()
        assert actual.norm() > 0.99 * ideal.norm()
        assert (actual - ideal).norm() < 1e-5
        assert max(report["actual_normalized_dots"]) <= 1e-9
        assert not report.get("rejected_for_rounding", False)


def test_opposite_constraints_keep_representable_tangential_updates():
    parameter = torch.nn.Parameter(torch.tensor([2.25, 0.751]))
    before = torch.tensor([2.0, 0.75])
    report = constrain_step(
        [parameter], before, [torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])]
    )
    assert parameter[0] == before[0]
    assert parameter[1] > before[1]
    assert max(report["actual_normalized_dots"]) <= 1e-9


def test_variable_horizon_gradient_accumulation_matches_full_source(monkeypatch):
    from ads.common.nuplan import losses

    weight = torch.nn.Parameter(torch.tensor(0.7))
    samples = []
    for length in (80, 40, 8, 60):
        valid = np.zeros((2, 80), bool)
        valid[0, :length] = True
        valid[1, : length // 2] = True
        samples.append({"future_valid": valid})

    def batch(policy, rows):
        mask = torch.as_tensor(np.stack([s["future_valid"] for s in rows]))
        future = torch.ones((len(rows), 2, 80, 4))
        trajectory = torch.zeros((len(rows), 2, 81, 4))
        return {}, trajectory, None, future, mask, None, None

    monkeypatch.setattr(losses, "diffusion_batch", batch)
    policy = SimpleNamespace(
        args=SimpleNamespace(diffusion_model_type="x_start"),
        denoise=lambda inputs, trajectory, time: torch.ones_like(trajectory) * weight,
    )
    losses.diffusion_loss(policy, samples).backward()
    expected = weight.grad.clone()
    weight.grad = None
    counts = valid_counts(samples)
    for offset in (0, 2):
        losses.diffusion_loss(
            policy, samples[offset : offset + 2], denominators=counts
        ).backward()
    torch.testing.assert_close(weight.grad, expected)


def test_all_key_and_other_entries_are_covered_and_resume_is_exact():
    samples = [
        {
            "scene_id": str(root),
            "instance_id": str(root),
            "frame_id": frame,
            "critical_window": frame in (1, 2),
        }
        for root in range(12)
        for frame in range(8)
    ]
    sampler = BalancedSampler(samples, 20260926, key_windows=True)
    first = sampler.draw(48)
    assert len({(r["instance_id"], r["frame_id"]) for r in first[:24]}) == 24
    assert all(row["critical_window"] for row in first[:24])
    restored = BalancedSampler(samples, 0, key_windows=True, state=sampler.state_dict())
    assert sampler.draw(96) == restored.draw(96)
    report = sampler.report()
    assert report["unvisited_entries"] == 0
    assert report["minimum_critical_visits"] >= 2


def test_exhausted_ancestors_yield_until_the_entire_pool_is_covered():
    samples = [
        {
            "scene_id": root,
            "instance_id": root + str(i),
            "frame_id": frame,
            "critical_window": frame == 0,
        }
        for root, count in [("many", 600)] + [(f"other{i}", 1) for i in range(31)]
        for i in range(count)
        for frame in (0, 5)
    ]
    sampler = BalancedSampler(samples, 20260926, key_windows=True)
    first = sampler.draw(1262)
    assert len({(r["instance_id"], r["frame_id"]) for r in first}) == 1262
    assert sampler.report()["unvisited_entries"] == 0
    sampler.draw(1262)
    counts = sampler.report()["root_visits"]
    sampler.draw(640)
    increments = [
        n - counts[root] for root, n in sampler.report()["root_visits"].items()
    ]
    assert max(increments) - min(increments) <= 2
    assert sum(increments) == 640


def test_added_queries_are_learned_without_resetting_old_visits():
    samples = [
        {
            "scene_id": "a",
            "instance_id": "initial",
            "frame_id": 0,
            "critical_window": True,
        }
    ]
    sampler = BalancedSampler(samples, 2, key_windows=True)
    sampler.draw(20)
    state = sampler.state_dict()
    extended = samples + [
        {
            "scene_id": "a",
            "instance_id": "query",
            "frame_id": 20,
            "critical_window": True,
        }
    ]
    restored = BalancedSampler(extended, 0, key_windows=True, state=state)
    assert restored.draw(1)[0]["instance_id"] == "query"
    assert restored.report()["exposures"] == 21


def test_full_data_budget_exceeds_old_cap_and_transfers_empty_quota():
    from ads.common.sampling import phase_budget

    native = [None] * 12685
    keep = [None] * 30000
    corrections = [{"critical_window": True} for _ in range(9000)]
    plan = phase_budget(native, keep, corrections)
    assert plan["updates"] == 938
    assert plan["critical_quota"] == 32 and plan["other_quota"] == 0
    assert plan["entries"] == {
        "native": 12685,
        "keep": 30000,
        "critical": 9000,
        "other_correction": 0,
    }


def test_ema_reference_quadratic_counterexample():
    parameter = torch.nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.float64))
    ema = torch.tensor([0.0, 0.5], dtype=torch.float64)

    def native():
        loss = 0.5 * (parameter - 2).square().sum()
        loss.backward()
        return loss.detach()

    def keep():
        loss = 0.5 * (100 * parameter[0].square() + parameter[1].square())
        loss.backward()
        return loss.detach()

    student, _ = gradients_at([parameter], parameter.detach().clone(), [native, keep])
    own_ema, values = gradients_at([parameter], ema, [native, keep])
    assert values == [3.125, 0.125]
    assert torch.equal(own_ema[0], torch.tensor([-2.0, -1.5], dtype=torch.float64))
    assert torch.equal(own_ema[1], torch.tensor([0.0, 0.5], dtype=torch.float64))
    proposal = 0.001 * (parameter.detach() - ema)
    wrong, _ = project_displacement(proposal, student)
    correct, _ = project_displacement(proposal, own_ema)
    assert max(float(g @ wrong) for g in student) <= 1e-10
    assert float(own_ema[1] @ wrong) > 1e-6
    assert max(float(g @ correct) for g in own_ema) <= 1e-10
    assert torch.equal(parameter.detach(), torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("raise_after_backward", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_evaluation_restores_values_gradients_and_rng(
    raise_after_backward, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0], device=device))
    parameter.grad = torch.tensor([7.0, 8.0], device=device)
    original_gradient = parameter.grad
    rng_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state() if device == "cuda" else None

    def objective():
        loss = (parameter * torch.randn_like(parameter)).sum()
        loss.backward()
        if raise_after_backward:
            raise RuntimeError("deliberate objective failure")
        return loss.detach()

    if raise_after_backward:
        with pytest.raises(RuntimeError, match="deliberate objective failure"):
            gradients_at([parameter], torch.zeros(2, device=device), [objective])
    else:
        gradients_at([parameter], torch.zeros(2, device=device), [objective])
    assert torch.equal(parameter.detach(), torch.tensor([3.0, 4.0], device=device))
    assert parameter.grad is original_gradient
    assert torch.equal(parameter.grad, torch.tensor([7.0, 8.0], device=device))
    assert torch.equal(torch.get_rng_state(), rng_before)
    if cuda_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_before)


# --- test_three_source_repair.py: Regressions for rare correction strata, finite-horizon labels and paired missingness. ---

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
    from ads.common.nuplan.features import rear_offset
    from ads.diffusion_planner.capability_materials import KeepSamples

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

    assert tuple(SUBSET_METADATA.keys()) == CANDIDATES
    assert len({row["scientific_id"] for row in SUBSET_METADATA.values()}) == 3
    project = Path(__file__).resolve().parents[2]
    models = project / "results/ads/highD"
    assert WORK == models / "diffusion_planner/repair/execution"
    assert carl_work == models / "carl/repair/execution"


# --- test_reached_states.py: Actual highway backend history restoration and bounded suffix correction. ---

class ConstantSpeedPlanner:
    device = 'cpu'

    def __init__(self, speed):
        self.speed = speed
        self.calls = 0

    def reset(self, context):
        self.random_context, self.decision = context, 0

    def predict(self, observation):
        self.calls += 1
        self.decision += 1
        trajectory = np.zeros((80, 3), np.float32)
        trajectory[:, 0] = np.arange(1, 81) * .1 * self.speed
        return trajectory, None


def test_fixed_single_query_does_not_move_until_a_solution_is_found():
    assert query_frame(range(0, 150, 5), 99) == 70
    assert query_frame(range(0, 150, 5), 30) == 5
    assert query_frame(range(0, 150, 5), 29) is None


def test_highway_snapshot_restores_history_controller_and_next_physical_states(instance):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    env = PolicyEnvironment('diffusion_planner', [instance], factory,
                            purpose='repair', random_events=False)
    obs, _ = env.reset()
    planner = ConstantSpeedPlanner(20)
    planner.reset(PolicyRandomContext('diffusion_planner', 20260926, 'search', instance.instance_hash))
    for _ in range(6):
        obs, _, _, _, _ = env.step(planner.predict(obs)[0])
    snapshot = capture(env, planner)
    saved_obs = deepcopy(obs)
    expected_decision = planner.decision
    obs, _, _, _, _ = env.step(planner.predict(obs)[0])
    expected_states = np.asarray(env.physics_states).copy()
    expected_controls = np.asarray(env.physics_controls).copy()
    restored = restore(env, snapshot, planner)
    assert planner.decision == expected_decision
    for key in saved_obs['features']:
        np.testing.assert_array_equal(saved_obs['features'][key], restored['features'][key])
    np.testing.assert_array_equal(saved_obs['history'], restored['history'])
    env.step(planner.predict(restored)[0])
    np.testing.assert_array_equal(env.physics_states, expected_states)
    np.testing.assert_array_equal(env.physics_controls, expected_controls)


def test_reached_query_combines_solver_tracker_cost_and_resumes_without_policy_calls(
    instance, evt, tmp_path
):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    planner = ConstantSpeedPlanner(45)
    kwargs = {'policy_sha256': 'scripted-test-policy', 'protocol_sha256': 'component-test', 'cap': 128}
    report = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert report['learner_execution']['safety_failure']
    assert report['query_frame'] is not None
    assert report['resources']['used']['ads_executions'] == 2
    assert report['resources']['used']['verification_executions'] <= 128
    assert report['qualified_new_suffix']
    assert report['tensors']['anchors'] > 0
    calls = planner.calls
    resumed = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert resumed == report and planner.calls == calls


def test_validation_sources_never_enter_reached_state_learning(instance, evt, tmp_path):
    with pytest.raises(ValueError, match='protected'):
        correct(instance, ConstantSpeedPlanner(20), FrozenWorldFactory(), evt, tmp_path,
                policy_sha256='test', protocol_sha256='test',
                protected_roots=[instance.root_sample_id])


def test_settled_prefix_calls_resume_without_repeating_the_learner_rollout(
    instance, evt, tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(device='cpu')
    planner = ConstantSpeedPlanner(45)
    original_call = ReachedCalls.call

    def interrupt_before_call(self, *args, **kwargs):
        if self.cursor == 5:
            raise RuntimeError('test interruption at a settled call boundary')
        return original_call(self, *args, **kwargs)

    kwargs = {'policy_sha256': 'scripted-test-policy', 'protocol_sha256': 'component-test', 'cap': 128}
    monkeypatch.setattr(ReachedCalls, 'call', interrupt_before_call)
    with pytest.raises(RuntimeError, match='settled call boundary'):
        correct(instance, planner, factory, evt, tmp_path, **kwargs)
    previous = planner.calls
    monkeypatch.setattr(ReachedCalls, 'call', original_call)
    report = correct(instance, planner, factory, evt, tmp_path, **kwargs)
    assert report['qualified_new_suffix']
    assert planner.calls == previous
    assert report['resources']['used']['ads_executions'] == 2


def test_tracker_failure_or_missing_budget_never_produces_training_labels(instance, evt, tmp_path):
    torch.set_num_threads(1)
    report = correct(instance, ConstantSpeedPlanner(45), FrozenWorldFactory(), evt, tmp_path,
                     policy_sha256='test', protocol_sha256='test', cap=2)
    assert not report['qualified_new_suffix']
    assert report['resources']['used']['verification_executions'] == 2
    assert 'tensors' not in report


def test_suffix_anchors_are_deduplicated_and_validation_connections_are_quarantined(
    instance, evt, tmp_path
):
    torch.set_num_threads(1)
    query = tmp_path / 'query'
    report = correct(instance, ConstantSpeedPlanner(45), FrozenWorldFactory(), evt, query,
                     policy_sha256='test', protocol_sha256='test', cap=128)
    path = tmp_path / 'instance.npz'
    instance.save(path)
    entry = {'instance_path': str(path), 'instance_sha256': file_hash(path),
             'report_path': str(query / 'report.json'), 'report_sha256': file_hash(query / 'report.json')}
    key = report['anchor_exact'][0]
    samples = ReachedSamples([entry, entry], existing_anchors=[key])
    assert len(samples) == len(report['anchor_exact']) - 1
    assert all(row['anchor_exact'] != key for row in samples.metadata)
    assert samples[0]['future_valid'][0].any()
    excluded = ReachedSamples([entry], validation_anchors=[key])
    assert not len(excluded) and len(excluded.quarantined) == 1
