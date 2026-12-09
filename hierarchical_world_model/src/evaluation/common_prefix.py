"""Diagnostic branch: one target starts autonomous control at the stimulus.

Until that point it runs exactly the same complete reference-guided prefix,
including the driver random-process evolution. This is a separate diagnostic
baseline, not the always-autonomous model and not a policy repair.
"""

import torch

from ..maneuver_initialization import observed_maneuver
from ..maneuver_initialization import ObservedManeuverTakeover


class StimulusTargetAutonomy(ObservedManeuverTakeover):
    def __init__(self, theta, *, forced_slots, stimulus_frame=25, **kwargs):
        super().__init__(theta, **kwargs)
        slots = torch.as_tensor(
            forced_slots, dtype=torch.long, device=self.theta.device
        )
        if slots.ndim != 1 or ((slots < 0) | (slots >= self.theta.shape[-2])).any():
            raise ValueError("One valid background slot per scene is required")
        self.register_buffer("forced_slots", slots.clone())
        self.stimulus_frame = int(stimulus_frame)

    def _forced_mask(self, context):
        mask = torch.zeros_like(context.current_valid[:, 1:])
        if context.response_index == self.stimulus_frame:
            mask.scatter_(1, self.forced_slots[:, None], True)
        return mask & context.current_valid[:, 1:] & ~self.owned

    def _update_plan_maneuver(self, context):
        super()._update_plan_maneuver(context)
        force = self._forced_mask(context)
        if force.any():
            phase = observed_maneuver(context)
            self.plan_source_y = torch.where(force, phase.source_y, self.plan_source_y)
            self.plan_target_y = torch.where(force, phase.target_y, self.plan_target_y)
            self.plan_progress = torch.where(force, phase.progress, self.plan_progress)
            self.plan_started = torch.where(force, phase.started, self.plan_started)

    def _admission(self, context):
        entered, score, time, neighbor = super()._admission(context)
        return entered | self._forced_mask(context), score, time, neighbor
