"""Action-balanced corrective batches and differentiable near-term tracker supervision."""

from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from ads.common.randomness import PolicyRandomContext
from ads.diffusion_planner.sampling import BalancedSampler

TRACK_STEPS = 12
YAW_SCALE = 0.08
DT = 0.1


class IndexView:
    def __init__(self, metadata):
        self.metadata = metadata

    def __getitem__(self, index):
        return index


class ActionSampler:
    def __init__(self, samples, seed, *, state=None, protected_roots=()):
        self.samples = samples
        self.metadata = samples.metadata
        self.conventional = BalancedSampler(IndexView(self.metadata), seed, key_windows=True,
                                            state=state["conventional"] if state else None,
                                            protected_roots=protected_roots)
        self.groups = {}
        for i, row in enumerate(self.metadata):
            by_root = self.groups.setdefault(row["action"], {})
            by_seq = by_root.setdefault(row["scene_id"], {})
            by_stage = by_seq.setdefault(row["instance_id"], {})
            by_stage.setdefault(row["stage"], []).append(i)
        self.rng = np.random.default_rng(seed + 1)
        self.queues = {}
        self.visits = Counter()
        self.stratified_visits = Counter()
        if state:
            self.rng.bit_generator.state = state["rng"]
            self.queues = state["queues"]
            self.visits.update(state["visits"])
            self.stratified_visits.update(state["stratified_visits"])

    def next_key(self, prefix, options):
        if not self.queues.get(prefix):
            self.queues[prefix] = self.rng.permutation(sorted(options)).tolist()
        return self.queues[prefix].pop()

    def draw(self, count):
        if count != 32 or len(self.metadata) < count:
            raise ValueError("Action-balanced sampling needs at least 32 distinct eligible anchors")
        indices = []
        for i in self.conventional.draw(16):
            if i in indices:
                critical = self.metadata[i]["critical_window"]
                alternatives = [j for j, row in enumerate(self.metadata)
                                if j not in indices and row["critical_window"] == critical]
                if not alternatives:
                    alternatives = [j for j in range(len(self.metadata)) if j not in indices]
                i = int(self.rng.choice(alternatives))
            indices.append(i)
        while len(indices) < count:
            path = []
            options = self.groups
            for _ in range(4):
                key = self.next_key("/".join(path), options)
                options = options[key]
                path.append(str(key))
            eligible = [i for i in options if i not in indices]
            if eligible:
                least = min(self.stratified_visits[i] for i in eligible)
                i = int(self.rng.choice([i for i in eligible if self.stratified_visits[i] == least]))
                self.stratified_visits[i] += 1
                indices.append(i)
        self.visits.update(indices)
        return [self.samples[i] for i in indices]

    def state_dict(self):
        return dict(conventional=self.conventional.state_dict(), visits=dict(self.visits),
                    stratified_visits=dict(self.stratified_visits), queues=self.queues,
                    rng=self.rng.bit_generator.state)

    def report(self):
        cells = defaultdict(Counter)
        for i, n in self.visits.items():
            row = self.metadata[i]
            cells[(row["action"], row["scene_id"], row["stage"])].update(
                total=n, stratified=self.stratified_visits[i])
        return dict(exposures=sum(self.visits.values()), available_entries=len(self.metadata),
                    visited_entries=len(self.visits), action_root_stage=[
                        dict(action=k[0], root=k[1], stage=k[2], **v) for k, v in sorted(cells.items())])


def near_term_loss(policy, samples, seed):
    contexts = [(PolicyRandomContext("diffusion_planner", seed, "training", s["instance_id"]),
                 s["frame_id"] // 5) for s in samples]
    prediction = policy.native_sample(samples, contexts, track_grad=True)[:, :10]
    target = torch.as_tensor(np.stack([s["target"][0, :10] for s in samples]), device=policy.device)
    mask = torch.as_tensor(np.stack([s["future_valid"][0, :10] for s in samples]), device=policy.device)
    offsets = torch.as_tensor([s["rear_offset_m"] for s in samples], device=policy.device,
                              dtype=prediction.dtype)[:, None, None]
    def center_speed(xy, heading):
        unit = torch.stack((heading.cos(), heading.sin()), dim=-1)
        center = xy + offsets * (unit - unit.new_tensor([1., 0.]))
        return torch.linalg.vector_norm(torch.diff(center, dim=1, prepend=torch.zeros_like(center[:, :1])), dim=-1) / .1
    predicted_speed = center_speed(prediction[..., :2], torch.atan2(prediction[..., 3], prediction[..., 2]))
    label_speed = center_speed(target[..., :2], target[..., 2])
    errors = F.huber_loss(predicted_speed, label_speed, reduction="none", delta=1.)
    mask = mask & torch.cat((torch.ones_like(mask[:, :1]), mask[:, :-1]), dim=1)
    group_loss, valid = [], []
    for span in (slice(None, 2), slice(2, 10)):
        n = mask[:, span].sum(1)
        group_loss.append((errors[:, span] * mask[:, span]).sum(1) / n.clamp_min(1))
        valid.append(n > 0)
    group_count = torch.stack(valid).sum(0)
    return ((torch.stack(group_loss).sum(0) / group_count.clamp_min(1)).sum()
            / (group_count > 0).sum().clamp_min(1))


def center_path(prediction, samples):
    offsets = torch.as_tensor(
        [s["rear_offset_m"] for s in samples],
        device=prediction.device,
        dtype=prediction.dtype,
    )[:, None]
    norm = prediction[..., 2:4].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    direction = prediction[..., 2:4] / norm
    xy = prediction[..., :2] + offsets[..., None] * direction
    return xy, torch.atan2(direction[..., 1], direction[..., 0])


def tracker_signals(xy, heading, samples):
    origin = torch.stack(
        [
            torch.tensor([s["rear_offset_m"], 0.0], device=xy.device, dtype=xy.dtype)
            for s in samples
        ]
    )
    points = torch.cat((origin[:, None], xy[:, :TRACK_STEPS]), dim=1)
    speeds = (points[:, 1:] - points[:, :-1]).norm(dim=-1) / DT
    segment_speeds = torch.stack(
        (speeds[:, :2].mean(-1), speeds[:, 2:10].mean(-1)), dim=-1
    )
    lookahead = points[:, 10] - origin
    distance = lookahead.norm(dim=-1).clamp_min(1.5)
    angle = torch.atan2(lookahead[:, 1], lookahead[:, 0])
    curvature = 2.0 * torch.sin(angle) / distance
    yaw_rate = segment_speeds[:, 0] * curvature
    return segment_speeds, yaw_rate, heading[:, :TRACK_STEPS]


def tracker_objective(policy, samples, seed, *, teacher=None, denominators=None):
    contexts = [
        (
            PolicyRandomContext(
                "diffusion_planner", seed, "training", s["instance_id"]
            ),
            int(s["frame_id"]) // 5,
        )
        for s in samples
    ]
    prediction = policy.native_sample(samples, contexts, track_grad=True)
    xy, heading = center_path(prediction, samples)
    speeds, yaw_rate, _ = tracker_signals(xy, heading, samples)
    if teacher is not None:
        with torch.no_grad():
            ref = teacher.native_sample(samples, contexts, track_grad=False)
            ref_xy, ref_heading = center_path(ref, samples)
            target_speeds, target_yaw, _ = tracker_signals(ref_xy, ref_heading, samples)
            speed_mask = torch.ones_like(target_speeds, dtype=torch.bool)
            yaw_mask = torch.ones_like(target_yaw, dtype=torch.bool)
    else:
        target_speeds, target_yaw, speed_mask, yaw_mask = [], [], [], []
        for s in samples:
            if "tracking_segment_speeds_mps" in s:
                target_speeds.append(np.asarray(s["tracking_segment_speeds_mps"], np.float32))
                speed_mask.append(np.asarray(s["tracking_speed_valid"], bool))
                target_yaw.append(np.float32(s["tracking_yaw_rate_rad_s"]))
                yaw_mask.append(bool(s["tracking_yaw_valid"]))
                continue
            valid = np.asarray(s["future_valid"])[0, :TRACK_STEPS]
            target = np.asarray(s["target"], np.float32)[0, :TRACK_STEPS]
            origin = np.array([s["rear_offset_m"], 0.0], np.float32)
            # Stored nuPlan poses describe the rear axle in its current frame.
            # The tracker measures displacements between consecutive vehicle centres.
            directions = np.stack((np.cos(target[:, 2]), np.sin(target[:, 2])), axis=-1)
            centers = target[:, :2] + s["rear_offset_m"] * directions
            points = np.vstack((origin, centers))
            step_speed = np.linalg.norm(np.diff(points, axis=0), axis=1) / DT
            early_ok, late_ok = bool(valid[:2].any()), bool(valid[2:10].any())
            target_speeds.append([
                step_speed[:2][valid[:2]].mean() if early_ok else 0.0,
                step_speed[2:10][valid[2:10]].mean() if late_ok else 0.0,
            ])
            speed_mask.append([early_ok, late_ok])
            yaw_ok = bool(valid[9] and early_ok)
            lookahead = centers[9] - origin
            dist = max(float(np.linalg.norm(lookahead)), 1.5)
            curv = 2.0 * np.sin(np.arctan2(lookahead[1], lookahead[0])) / dist
            target_yaw.append(float(target_speeds[-1][0] * curv) if yaw_ok else 0.0)
            yaw_mask.append(yaw_ok)
        target_speeds = torch.as_tensor(target_speeds, device=xy.device, dtype=xy.dtype)
        target_yaw = torch.as_tensor(target_yaw, device=xy.device, dtype=xy.dtype)
        speed_mask = torch.as_tensor(speed_mask, device=xy.device, dtype=torch.bool)
        yaw_mask = torch.as_tensor(yaw_mask, device=xy.device, dtype=torch.bool)
    speed_err = F.smooth_l1_loss(speeds, target_speeds, reduction="none") * speed_mask
    yaw_err = (
        F.smooth_l1_loss(yaw_rate / YAW_SCALE, target_yaw / YAW_SCALE, reduction="none")
        * yaw_mask
    )
    n_speed, n_yaw = denominators or (
        int(speed_mask.sum().item()),
        int(yaw_mask.sum().item()),
    )
    total = (prediction * 0.0).sum()
    if n_speed > 0:
        total = total + 0.5 * speed_err.sum() / n_speed
    if n_yaw > 0:
        total = total + 0.5 * yaw_err.sum() / n_yaw
    return total


def tracker_label_counts(samples):
    speed, yaw = 0, 0
    for s in samples:
        if "tracking_speed_valid" in s:
            speed += int(np.asarray(s["tracking_speed_valid"], bool).sum())
            yaw += int(bool(s["tracking_yaw_valid"]))
            continue
        valid = np.asarray(s["future_valid"])[0, :TRACK_STEPS]
        early = bool(valid[:2].any())
        speed += int(early) + int(valid[2:10].any())
        yaw += int(bool(valid[9] and early))
    return speed, yaw
