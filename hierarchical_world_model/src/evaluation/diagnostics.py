"""Read-only controller instrumentation for applicability mechanism diagnosis."""

import torch

from ..stochastic_drivers.driver_policy import physical_leader_observation


class ApplicabilityDiagnostics:
    """Mixin that preserves the policy output and records actual gate inputs."""

    def forward(self, context, **kwargs):
        self._evaluation_step = {}
        output = super().forward(context, **kwargs)
        fields = (
            "pending",
            "physical_release",
            "release_unmasked_score_per_s",
            "reference_velocity_increase_mps",
            "reference_already_accelerates",
            "maneuver_already_started",
            "release_blocked_by_reference",
            "release_blocked_by_maneuver",
            "release_driver_preview",
            "release_reference_mean_acceleration",
            "release_adequacy_gap",
            "release_additional_admission",
        )
        if not hasattr(self, "evaluation_history"):
            self.evaluation_history = {name: [] for name in fields}
        for name in fields:
            value = self._evaluation_step.get(
                name, context.current.new_zeros(context.current_valid[:, 1:].shape)
            )
            self.evaluation_history[name].append(value.detach().cpu().numpy().copy())
        return output

    def _admission(self, context):
        current, valid, dims = (
            context.current,
            context.current_valid,
            context.vehicle_dimensions,
        )
        previous = None
        if self.previous_actual is not None:
            previous = self.previous_actual, self.previous_valid
        elif context.history.shape[1] > 1:
            previous = context.history[:, -2], context.history_valid[:, -2]
        self._evaluation_step["pending"] = valid[:, 1:] & ~self.owned
        if previous is not None:
            past, past_valid = previous
            gap, _, _, leader = physical_leader_observation(current, valid, dims)
            old_gap, old_speed, _, old_leader = physical_leader_observation(
                past, past_valid, dims
            )
            b = torch.arange(len(current), device=current.device)[:, None]
            j = old_leader.clamp_min(0)
            delta = current[b, j, :2] - current[..., :2]
            delta[..., 1] = current[b, j, 1] - past[..., 1]
            angle = torch.atan2(past[..., 3], past[..., 2])
            other_angle = torch.atan2(current[b, j, 3], current[b, j, 2])
            relative = other_angle - angle
            length, width = (dims * 0.5).unbind(-1)
            clearance = (
                abs(-delta[..., 0] * angle.sin() + delta[..., 1] * angle.cos())
                - width
                - length[b, j] * relative.sin().abs()
                - width[b, j] * relative.cos().abs()
            )
            departure = (current[b, j, 1] - past[..., 1]).abs() > (
                past[b, j, 1] - past[..., 1]
            ).abs()
            released = (
                old_leader.ge(0)
                & old_leader.ne(leader)
                & valid
                & past_valid
                & valid[b, j]
                & clearance.gt(0)
                & departure
                & gap.gt(old_gap)
            )
            pending = valid[:, 1:] & ~self.owned
            release = released[:, 1:] & pending
            plan = context.planned_path_xy[:, context.response_index :]
            increase = torch.zeros_like(gap[:, 1:])
            if plan.shape[1] > 1:
                n = min(5, plan.shape[1] - 1)
                initial_v = (
                    plan[:, 0, :, 0] - context.planned_current_xy[..., 0]
                ) / 0.04
                later_v = (plan[:, n, :, 0] - plan[:, n - 1, :, 0]) / 0.04
                increase = later_v - initial_v
            accelerating = increase > 1e-3
            self._evaluation_step.update(
                physical_release=release,
                release_unmasked_score_per_s=torch.where(
                    release, old_speed[:, 1:] / old_gap[:, 1:].clamp_min(1e-3), 0.0
                ),
                reference_velocity_increase_mps=increase,
                reference_already_accelerates=accelerating,
                maneuver_already_started=self.plan_started.clone(),
                release_blocked_by_reference=release & accelerating,
                release_blocked_by_maneuver=release & self.plan_started,
            )
        result = super()._admission(context)
        for name in (
            "release_driver_preview",
            "release_reference_mean_acceleration",
            "release_adequacy_gap",
            "release_additional_admission",
        ):
            value = getattr(self, name, None)
            if value is not None:
                self._evaluation_step[name] = value.clone()
        return result
