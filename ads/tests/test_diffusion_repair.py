"""DP repair invariants using the official model and synthetic causal scenes."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from ads.common.demonstrations import DemonstrationCache
from ads.common.instances import UsageLedger
from ads.common.setup import load_policy
from ads.diffusion_planner.repair import (
    TRAINABLE_PREFIXES,
    UPDATE_RULE,
    configure_local_updates,
    evaluate_losses,
    normalized_schedule,
    retention_loss,
    train,
    training_mode,
)
from ads.common.nuplan.assets import official_path
from ads.common.nuplan.teacher import demonstration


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
