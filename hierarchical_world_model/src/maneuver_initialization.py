"""Infer underway motion from observed history and retain it at admission.

Inference uses the existing 0.15 m/s, 0.1 m and 0.25 m motion scales.
The handover controller preserves maneuver intent already present in the reference.
"""

from dataclasses import dataclass

import torch

from .scene_geometry import torch_map_lane_geometry, torch_nearest_lane_geometry
from .takeover import AlwaysAutonomous, TakeoverController


@dataclass(frozen=True)
class ObservedManeuver:
    source_y: torch.Tensor
    target_y: torch.Tensor
    started: torch.Tensor
    progress: torch.Tensor
    valid_history_frames: torch.Tensor


def observed_maneuver(context):
    """Infer only well-observed, directed motion between adjacent centers.

    Five consecutive observations (including current) must have directed
    lateral speed >0.15 m/s; the contiguous suffix must move >0.1 m. Invalid observations
    break the suffix; their numeric contents never contribute. This is an
    initialization proposal, not an annotation of the driver's intention.
    """
    lanes, present, widths = torch_map_lane_geometry(
        context.map_polylines, context.map_polyline_valid
    )
    npc = context.current[:, 1:]
    y, vy = npc[..., 1], npc[..., 3]
    _, center, _, _ = torch_nearest_lane_geometry(y, lanes, present, widths)
    history = context.history[:, :, 1:]
    valid = context.history_valid[:, :, 1:] & torch.isfinite(history).all(-1)
    # The history contract includes current as its last observation. Explicitly
    # enforce agreement rather than silently using a stale or future endpoint.
    aligned = torch.isclose(history[:, -1], npc, atol=1e-4, rtol=1e-5).all(-1)
    suffix = valid.flip(1).long().cumprod(1).sum(1)
    direction = vy.sign()
    enough = suffix.ge(5) & aligned & context.current_valid[:, 1:]
    if history.shape[1] >= 5:
        recent = history[:, -5:]
        moving = (recent[..., 3] * direction[:, None] > 0.15).all(1)
        first = (history.shape[1] - suffix).clamp_max(history.shape[1] - 1)
        past_y = history[..., 1].gather(1, first[:, None]).squeeze(1)
        displacement = (y - past_y) * direction
        cue = enough & moving & displacement.gt(0.1)
    else:
        cue = torch.zeros_like(enough)
    # Last center strictly behind the observed directed motion, with the same
    # departure margin used by reference-maneuver adoption.
    behind = (y[..., None] - lanes[:, None]) * direction[..., None] > 0.25
    distance = (
        (y[..., None] - lanes[:, None])
        .abs()
        .masked_fill(~(behind & present[:, None]), torch.inf)
    )
    source_index = distance.argmin(-1)
    source = lanes.gather(1, source_index)
    separation = (lanes[:, None] - source[..., None]) * direction[..., None]
    max_gap = (widths.gather(1, source_index)[..., None] + widths[:, None]) / 2 + 2.1
    adjacent = present[:, None] & separation.gt(1e-4) & separation.le(max_gap)
    target_distance = separation.masked_fill(~adjacent, torch.inf)
    target = lanes.gather(1, target_distance.argmin(-1))
    extent = (target - source) * direction
    progress_m = (y - source) * direction
    started = (
        cue
        & distance.amin(-1).isfinite()
        & target_distance.amin(-1).isfinite()
        & progress_m.gt(0.25)
        & progress_m.lt(extent - 0.25)
    )
    source = torch.where(started, source, center)
    target = torch.where(started, target, center)
    progress = torch.where(
        started,
        ((y - source) / (target - source).masked_fill(~started, 1)).clamp(0, 1),
        0,
    )
    return ObservedManeuver(source, target, started, progress, suffix)


class ObservedManeuverAutonomous(AlwaysAutonomous):
    """Autonomous from admission, with underway motion inferred from the past."""

    def _update_plan_maneuver(self, context):
        phase = observed_maneuver(context)
        self.plan_source_y = phase.source_y
        self.plan_target_y = phase.target_y
        self.plan_started = phase.started
        self.plan_progress = phase.progress


class ObservedManeuverTakeover(TakeoverController):
    """Retain reference intent; fill absent underway intent from actual history."""

    def _adopt_current_maneuver(self, context, entered, centre):
        phase = observed_maneuver(context)
        use = entered & ~self.plan_started & phase.started
        self.plan_source_y = torch.where(use, phase.source_y, self.plan_source_y)
        self.plan_target_y = torch.where(use, phase.target_y, self.plan_target_y)
        self.plan_progress = torch.where(use, phase.progress, self.plan_progress)
        self.plan_started |= use
        super()._adopt_current_maneuver(context, entered, centre)
