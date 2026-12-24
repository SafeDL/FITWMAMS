"""Pure data-driven external NPC baselines for Stage M2-C.

1. BC-NPC: noise-augmented 5 Hz closed-loop behavioral cloning (Conv1d + ResMLP).
2. Diffusion-NPC: strictly causal local-rolling 1D conditional diffusion action denoiser
   (8-step = 1.6 s chunk at 5 Hz, 8-step deterministic DDIM replanning every 0.4 s).
Both models condition only on observed history, static attributes and current road geometry.
"""

import math
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_world_model.exid_ind import curved_world as curved
from hierarchical_world_model.rounD import world as ring
from hierarchical_world_model.src import style_encoder as style
from hierarchical_world_model.src.scene_geometry import SceneGeometry
from hierarchical_world_model.src.stochastic_drivers.lane_trajectory import (
    limit_realized_lateral_acceleration,
)
from hierarchical_world_model.src.takeover import TakeoverController

DT_CTRL = 0.20
DT_PHYS = 0.04
ACCEL_MIN = -6.0
ACCEL_MAX = 4.0
DY_MAX = 1.5
CHUNK_STEPS = 8
DIFF_STEPS = 50
DDIM_STEPS = 8
REPLAN_TICKS = 10  # 0.40 s at 25 Hz
HIST_SCALE = (40.0, 2.0, 4.0, 3.0, 1.0, 1.0, 0.2, 4.0, 10.0, 1.0, 1.0)


def cosine_betas(steps=DIFF_STEPS, s=0.008):
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
    alphas_bar = torch.cos(((t / steps) + s) / (1.0 + s) * math.pi * 0.5).square()
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
    return betas.clamp(1e-4, 0.999).float()


def action_from_labels(labels):
    """Extract universal Frenet 5 Hz expert actions (accel m/s^2, dy m/step) from style_train labels."""
    v = labels[..., 16]
    v_next = labels[..., 4]
    e = labels[..., 12]
    e_next = labels[..., 20]
    accel = torch.clamp((v_next - v) / DT_CTRL, ACCEL_MIN, ACCEL_MAX)
    dy = torch.clamp(e_next - e, -DY_MAX, DY_MAX)
    return torch.stack((accel, dy), dim=-1)


def normalize_action(action):
    a = (action[..., 0] - (-1.0)) / 5.0  # [-6, 4] -> [-1, 1]
    dy = action[..., 1] / DY_MAX
    return torch.stack((a, dy), dim=-1)


def denormalize_action(norm_action):
    a = (norm_action[..., 0] * 5.0 - 1.0).clamp(ACCEL_MIN, ACCEL_MAX)
    dy = (norm_action[..., 1] * DY_MAX).clamp(-DY_MAX, DY_MAX)
    return torch.stack((a, dy), dim=-1)


def road_context_from_labels(labels, domain, offset_override=None):
    """Build current observations from the first tick of each training window."""
    v, vd, inv_gap, closing = labels[..., 16:20].unbind(-1)
    if domain == "highD":
        if offset_override is None:
            raise ValueError("highD requires offset_override from the nearest lane at frame 49")
        offset_d = torch.as_tensor(offset_override, dtype=labels.dtype, device=labels.device)
        delay = torch.zeros_like(v)
    elif domain in ("exiD", "rounD", "inD"):
        offset_d = labels[..., 12]
        delay = labels[..., 8]
    else:
        raise ValueError(f"Unknown road domain: {domain}")

    # The common lane center cancels, including for highD lane changes.
    dist_low_safe = labels[..., 13] - labels[..., 12]
    dist_high_safe = labels[..., 14] - labels[..., 12]
    sin_heading_err = torch.clamp(vd / v.clamp_min(0.5), -1.0, 1.0)
    return torch.stack(
        (
            labels[..., 2] * 50.0,
            v / 35.0,
            vd / 4.0,
            inv_gap / 0.2,
            closing / 10.0,
            delay / 10.0,
            offset_d / 2.0,
            dist_low_safe / 4.0,
            dist_high_safe / 4.0,
            sin_heading_err,
        ),
        dim=-1,
    )


class CausalConditionEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.register_buffer("hist_scale", torch.tensor(HIST_SCALE, dtype=torch.float32))
        self.conv = nn.Sequential(
            nn.Conv1d(11, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(2),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(96 + 4 + 10, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, history, static, ctx):
        h = torch.tanh(history / self.hist_scale)
        h_feat = self.conv(h.transpose(1, 2))
        s_feat = static.clamp(-5.0, 5.0)
        c_feat = torch.tanh(ctx)
        return self.proj(torch.cat((h_feat, s_feat, c_feat), dim=-1))


class BCNPC(nn.Module):
    """Anti-drift 5 Hz closed-loop behavioral cloning policy."""

    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = CausalConditionEncoder(hidden)
        self.res1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.res2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, history, static, ctx):
        z = self.encoder(history, static, ctx)
        z = F.silu(z + self.res1(z))
        z = F.silu(z + self.res2(z))
        return torch.tanh(self.head(z))

    @torch.inference_mode()
    def act(self, history, static, ctx):
        return denormalize_action(self.forward(history, static, ctx))


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat((torch.sin(args), torch.cos(args)), dim=-1)


class FiLMResBlock1D(nn.Module):
    def __init__(self, channels, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, 2 * channels)

    def forward(self, x, cond):
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = F.silu(self.norm1(self.conv1(x)) * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class DiffusionNPC(nn.Module):
    """Strictly causal local-rolling 1D FiLM diffusion denoiser."""

    def __init__(self, hidden=128, channels=64):
        super().__init__()
        self.encoder = CausalConditionEncoder(hidden)
        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(32),
            nn.Linear(32, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.in_proj = nn.Conv1d(2, channels, 1)
        self.block1 = FiLMResBlock1D(channels, hidden)
        self.block2 = FiLMResBlock1D(channels, hidden)
        self.block3 = FiLMResBlock1D(channels, hidden)
        self.out_proj = nn.Conv1d(channels, 2, 1)

        betas = cosine_betas(DIFF_STEPS)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", alpha_bar.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_bar", (1.0 - alpha_bar).sqrt())

    def predict_eps(self, x_noisy, t, cond):
        c = cond + self.time_emb(t)
        h = self.in_proj(x_noisy.transpose(1, 2))
        h = self.block1(h, c)
        h = self.block2(h, c)
        h = self.block3(h, c)
        return self.out_proj(h).transpose(1, 2)

    def training_loss(self, x0, history, static, ctx, noise=None, t=None):
        cond = self.encoder(history, static, ctx)
        if t is None:
            t = torch.randint(0, DIFF_STEPS, (x0.size(0),), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alpha_bar[t].view(-1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        x_t = a * x0 + b * noise
        eps = self.predict_eps(x_t, t, cond)
        return F.mse_loss(eps, noise)

    @torch.inference_mode()
    def sample_ddim(self, history, static, ctx, *, steps=DDIM_STEPS, generator=None):
        cond = self.encoder(history, static, ctx)
        batch = cond.size(0)
        x = torch.randn((batch, CHUNK_STEPS, 2), device=cond.device, generator=generator)
        schedule = torch.linspace(DIFF_STEPS - 1, 0, steps, device=cond.device).long().tolist()
        for idx, t_cur in enumerate(schedule):
            t_tensor = torch.full((batch,), t_cur, device=cond.device, dtype=torch.long)
            eps = self.predict_eps(x, t_tensor, cond)
            ab_cur = self.alpha_bar[t_cur]
            x0_pred = ((x - (1.0 - ab_cur).sqrt() * eps) / ab_cur.sqrt().clamp_min(1e-5)).clamp(-1.5, 1.5)
            if idx + 1 == len(schedule):
                x = x0_pred
            else:
                ab_prev = self.alpha_bar[schedule[idx + 1]]
                x = ab_prev.sqrt() * x0_pred + (1.0 - ab_prev).sqrt() * eps
        return denormalize_action(x)


def _dy_to_steer_curved(vehicle, path, state, length, dy, limit):
    s, d, _ = path.to_frenet(state[:3])
    move = max(2.2, float(state[3]) * 0.34)
    target_d = float(d) + float(dy) * (move / max(float(state[3]) * DT_CTRL, 0.5))
    target_pose = path.from_frenet(s + move, target_d)
    rear_target = target_pose[:2] - length / 2.0 * curved.tangent(target_pose[2])
    return float(curved.steer_for_target(vehicle, rear_target, limit))


def _dy_to_yaw_highd(state, dy, max_yaw):
    v = max(float(state[3]), 1.0)
    vd = float(state[3]) * math.sin(float(state[2]))
    yaw = 2.0 * (float(dy) - DT_CTRL * vd) / (DT_CTRL * DT_CTRL * v)
    return float(np.clip(yaw, -max_yaw, max_yaw))


def _build_online_context(
    domain, states, valid, sizes, slot, path, delay, *, geometry=None, scene=None,
):
    own = states[slot]
    row, curvature, offset_d, _ = style.observe(states, valid, sizes, slot, path)
    if domain == "highD":
        y = own[1]
        offset_d = y - geometry.center_y(geometry.nearest_lane(own[:2]))
        low, high = geometry.lateral_bounds
        dist_low_safe = low + sizes[slot, 1] / 2.0 - y
        dist_high_safe = high - sizes[slot, 1] / 2.0 - y
        delay = 0.0
    else:
        if domain == "rounD":
            safe = max(0.0, 1.75 - sizes[slot, 1] / 2.0)
        elif domain in ("exiD", "inD"):
            progress = path.to_frenet(own[:3])[0]
            lane = scene.graph.lanes[int(path.lane(progress))]
            width = lane.polygon.area / lane.path.s[-1]
            safe = max(0.0, (width - sizes[slot, 1]) / 2.0)
        else:
            raise ValueError(f"Unknown road domain: {domain}")
        dist_low_safe = -safe - offset_d
        dist_high_safe = safe - offset_d
        # No conflict gives infinite delay, capped at 10 s in the training labels.
        delay = min(float(delay), 10.0)
    sin_heading_err = float(np.clip(row[1] / max(own[3], 0.5), -1.0, 1.0))
    return np.array(
        [
            curvature * 50.0,
            own[3] / 35.0,
            row[1] / 4.0,
            row[6] / 0.2,
            row[8] / 10.0,
            delay / 10.0,
            offset_d / 2.0,
            dist_low_safe / 4.0,
            dist_high_safe / 4.0,
            sin_heading_err,
        ],
        dtype=np.float32,
    )


def _query_policy(model, mode, inputs, ctx, seed_key, device="cpu"):
    h, st, _ = inputs
    ht = torch.from_numpy(h).unsqueeze(0).to(device)
    st_t = torch.from_numpy(st).unsqueeze(0).to(device)
    ct = torch.from_numpy(ctx).unsqueeze(0).to(device)
    if mode == "bc":
        return model.act(ht, st_t, ct)[0].cpu().numpy()
    gen = torch.Generator(device=device).manual_seed(int(seed_key) & 0x7FFFFFFF)
    return model.sample_ddim(ht, st_t, ct, steps=DDIM_STEPS, generator=gen)[0].cpu().numpy()


@contextmanager
def execute_external(domain, mode, model_loader, seed=20260926):
    """Replace post-handover autonomous NPC execution with BC-NPC or Diffusion-NPC."""
    assert mode in ("bc", "diffusion")
    model = model_loader(domain)
    if domain == "highD":
        original = TakeoverController.forward

        # Keep the common admission path. Bypass both native driver decisions
        # while the controller allocates the action buffer for the learned policy.
        def tracking_acceleration(controller, context, *args):
            return context.base_actions[:, 0, :, 0], None

        def skip_lane_choice(controller, context, actions, **kwargs):
            return actions, None, None

        def run(controller, context, **kwargs):
            frame = context.response_index
            if not frame:
                controller.ext_cache = {}
                controller.ext_geometry = {}
                controller.style_history = []
            current = np.stack(
                (
                    context.current.cpu().numpy()[..., 0],
                    context.current.cpu().numpy()[..., 1],
                    np.arctan2(
                        context.current.cpu().numpy()[..., 3],
                        context.current.cpu().numpy()[..., 2],
                    ),
                    np.hypot(
                        context.current.cpu().numpy()[..., 2],
                        context.current.cpu().numpy()[..., 3],
                    ),
                ),
                -1,
            )
            valid = context.current_valid.cpu().numpy()
            controller.style_history.append((current, valid.copy()))
            controller.style_history = controller.style_history[-46:]
            output = original(controller, context, **kwargs)
            active = output.active.cpu().numpy()
            if not active.any():
                return output
            hist_arr = np.stack([x[0] for x in controller.style_history])
            val_arr = np.stack([x[1] for x in controller.style_history])
            t_idx = len(hist_arr) - 1
            for b, idx in np.argwhere(active):
                slot = int(idx) + 1
                size = context.vehicle_dimensions[b].cpu().numpy()
                key = (int(b), slot)
                entry = controller.ext_cache.get(key)
                if entry is None:
                    entry = dict(start=frame, chunk=None, cmd=np.zeros(2))
                    controller.ext_cache[key] = entry
                age = frame - entry["start"]
                if mode == "bc":
                    need = age % 5 == 0
                else:
                    need = entry["chunk"] is None or age % REPLAN_TICKS == 0
                if need:
                    limit = (
                        float(controller.posted_limits[b])
                        if hasattr(controller, "posted_limits")
                        else 30.0
                    )
                    inputs = style.prefix(
                        hist_arr[:, b], val_arr[:, b], size, slot, t_idx,
                        bool(size[slot, 0] > 7.0), limit, None, None,
                    )
                    if b not in controller.ext_geometry:
                        controller.ext_geometry[b] = SceneGeometry.from_map_polylines(
                            context.map_polylines[b].cpu().numpy(),
                            context.map_polyline_valid[b].cpu().numpy(),
                        )
                    ctx = _build_online_context(
                        "highD", current[b], valid[b], size, slot, None, np.inf,
                        geometry=controller.ext_geometry[b],
                    )
                    out = _query_policy(model, mode, inputs, ctx, seed + 997 * frame + 31 * slot + b)
                    if mode == "bc":
                        entry["cmd"] = np.array(
                            [
                                np.clip(out[0], context.cfg.min_acceleration_mps2, context.cfg.max_acceleration_mps2),
                                _dy_to_yaw_highd(current[b, slot], out[1], context.cfg.max_yaw_rate_rps),
                            ],
                            dtype=np.float32,
                        )
                    else:
                        entry["chunk"] = out
                        entry["chunk_start"] = frame
                if mode == "diffusion":
                    step_idx = min(CHUNK_STEPS - 1, (frame - entry["chunk_start"]) // 5)
                    act = entry["chunk"][step_idx]
                    cmd = np.array(
                        [
                            np.clip(act[0], context.cfg.min_acceleration_mps2, context.cfg.max_acceleration_mps2),
                            _dy_to_yaw_highd(current[b, slot], act[1], context.cfg.max_yaw_rate_rps),
                        ],
                        dtype=np.float32,
                    )
                else:
                    cmd = entry["cmd"]
                output.actions[b, 0, idx].copy_(output.actions.new_tensor(cmd))
            lane = controller.lane_trajectory
            actions = output.actions[:, 0]
            yaw = limit_realized_lateral_acceleration(
                context.current[:, 1:], actions[..., 1], actions[..., 0],
                acceleration_limit=lane.acceleration_limit, jerk_limit=lane.jerk_limit,
            )
            actions[..., 1] = torch.where(
                output.active,
                yaw.clamp(-context.cfg.max_yaw_rate_rps, context.cfg.max_yaw_rate_rps),
                actions[..., 1],
            )
            return replace(
                output,
                delta_ax=actions[..., 0] - context.base_actions[:, 0, :, 0],
                rule_action_ax=None,
            )

        with (
            patch.object(TakeoverController, "driver_acceleration", tracking_acceleration),
            patch.object(TakeoverController, "_autonomous_lane_response", skip_lane_choice),
            patch.object(TakeoverController, "forward", run),
        ):
            yield
        return

    if domain == "rounD":
        orig_step = ring.World.step
        orig_auto = ring.autonomous

        def step(world, *args, **kwargs):
            if not hasattr(world, "ext_cache"):
                world.ext_cache = {}
            frame = world.frame

            def command(vehicles, values, slot, scene, npc, limit, present):
                if not world.switched[slot]:
                    return orig_auto(vehicles, values, slot, scene, npc, limit, present)
                entry = world.ext_cache.get(slot)
                if entry is None:
                    entry = dict(start=frame, chunk=None, cmd=np.zeros(2))
                    world.ext_cache[slot] = entry
                age = frame - entry["start"]
                need = (age % 5 == 0) if mode == "bc" else (entry["chunk"] is None or age % REPLAN_TICKS == 0)
                if need:
                    from hierarchical_world_model.src.style_autonomous import ring_delay

                    inputs = style.prefix(
                        world.trace[: frame + 1], world.present[: frame + 1], world.size,
                        slot, frame, bool(world.size[slot, 0] > 7.0), 13.89, scene.paths[slot],
                        conflict=lambda st, mk: ring_delay(scene, slot, st, mk)[1],
                    )
                    delay = ring_delay(scene, slot, values, present)[1]
                    ctx = _build_online_context("rounD", values, present, world.size, slot, scene.paths[slot], delay)
                    out = _query_policy(model, mode, inputs, ctx, seed + 997 * frame + 31 * slot)
                    if mode == "bc":
                        acc = float(np.clip(out[0], max(-world.assets.control.brake_limit, -values[slot, 3] / DT_PHYS), world.assets.control.accel_limit))
                        steer = _dy_to_steer_curved(vehicles[slot], scene.paths[slot], values[slot], vehicles[slot].LENGTH, out[1], limit)
                        entry["cmd"] = (acc, steer)
                    else:
                        entry["chunk"] = out
                        entry["chunk_start"] = frame
                if mode == "diffusion":
                    step_idx = min(CHUNK_STEPS - 1, (frame - entry["chunk_start"]) // 5)
                    act = entry["chunk"][step_idx]
                    acc = float(np.clip(act[0], max(-world.assets.control.brake_limit, -values[slot, 3] / DT_PHYS), world.assets.control.accel_limit))
                    steer = _dy_to_steer_curved(vehicles[slot], scene.paths[slot], values[slot], vehicles[slot].LENGTH, act[1], limit)
                    return acc, steer
                return entry["cmd"]

            with patch.object(ring, "autonomous", command):
                return orig_step(world, *args, **kwargs)

        with patch.object(ring.World, "step", step):
            yield
        return

    # exiD / inD
    orig_step = curved.CurvedWorld.step

    def step(world, *args, **kwargs):
        if not world.frame:
            world.ext_cache = {}
        frame = world.frame

        def command(scene, states, vehicles, slot, active, assets, corridor):
            entry = world.ext_cache.get(slot)
            if entry is None:
                entry = dict(start=frame, chunk=None, cmd=np.zeros(2))
                world.ext_cache[slot] = entry
            age = frame - entry["start"]
            need = (age % 5 == 0) if mode == "bc" else (entry["chunk"] is None or age % REPLAN_TICKS == 0)
            if need:
                def conflict(values, mask):
                    others = np.flatnonzero(mask & (np.arange(len(mask)) != slot))
                    return curved.gap_proposal(
                        assets.dataset, scene.graph, scene.paths[slot], values[slot], scene.size[slot],
                        [scene.paths[i] for i in others], values[others], distance_cap=72.0,
                    )[1]

                inputs = style.prefix(
                    world.trace[: frame + 1], world.present[: frame + 1], scene.size, slot, frame,
                    bool(scene.classes[slot] != 0),
                    style.local_limit(scene, slot, states[slot], assets.speed_limit),
                    scene.paths[slot], conflict,
                )
                delay = conflict(states, world.present[frame])
                ctx = _build_online_context(
                    domain, states, world.present[frame], scene.size, slot, scene.paths[slot], delay,
                    scene=scene,
                )
                out = _query_policy(model, mode, inputs, ctx, seed + 997 * frame + 31 * slot)
                ctrl = assets.control
                if mode == "bc":
                    acc = float(np.clip(out[0], max(-ctrl.brake_limit, -states[slot, 3] / DT_PHYS), ctrl.accel_limit))
                    steer = _dy_to_steer_curved(vehicles[slot], scene.paths[slot], states[slot], scene.size[slot, 0], out[1], ctrl.steering_limit)
                    entry["cmd"] = np.array([acc, steer], dtype=np.float64)
                else:
                    entry["chunk"] = out
                    entry["chunk_start"] = frame
            if mode == "diffusion":
                step_idx = min(CHUNK_STEPS - 1, (frame - entry["chunk_start"]) // 5)
                act = entry["chunk"][step_idx]
                ctrl = assets.control
                acc = float(np.clip(act[0], max(-ctrl.brake_limit, -states[slot, 3] / DT_PHYS), ctrl.accel_limit))
                steer = _dy_to_steer_curved(vehicles[slot], scene.paths[slot], states[slot], scene.size[slot, 0], act[1], ctrl.steering_limit)
                return np.array([acc, steer], dtype=np.float64)
            return entry["cmd"]

        with patch.object(curved, "autonomous_command", command):
            return orig_step(world, *args, **kwargs)

    with patch.object(curved.CurvedWorld, "step", step):
        yield
