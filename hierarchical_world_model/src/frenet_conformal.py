"""Short-history Frenet prediction and directional, whole-horizon clearance bounds."""

import math

import numpy as np
import torch
from numba import njit
from torch import nn

DT = 0.04
STEPS = 40
NODES = np.arange(5, STEPS + 1, 5)
HISTORY = 10
FLOOR = 0.03
PENETRATION_EPS = 0.02
ALPHAS = (1, 5, 10)
RANGE = 72.0
VEL_CAP = (0.25, 0.15)
ACCEL_CAP = (2.5, 1.0)


def quantile(errors, percent):
    scores = np.asarray(errors)
    if scores.ndim != 1 or not np.isfinite(scores).all() or percent not in ALPHAS:
        raise ValueError("Invalid calibration sample or miscoverage")
    k = ((len(scores) + 1) * (100 - percent) + 99) // 100
    return float(np.partition(scores, k - 1)[k - 1]) if k <= len(scores) else math.inf


@njit(cache=True)
def box_normal(a, b, u, v):
    """Signed Euclidean clearance. Use the minimum translation axis inside."""
    dx, dy = np.float64(b[0]) - np.float64(a[0]), np.float64(b[1]) - np.float64(a[1])
    ca, sa = math.cos(np.float64(a[2])), math.sin(np.float64(a[2]))
    cb, sb = math.cos(np.float64(b[2])), math.sin(np.float64(b[2]))
    u0, u1 = np.float64(u[0]), np.float64(u[1])
    v0, v1 = np.float64(v[0]), np.float64(v[1])
    best = -math.inf
    nx, ny = 1.0, 0.0
    for x, y in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb)):
        z = dx * x + dy * y
        gap = abs(z) - 0.5 * (
            u0 * abs(x * ca + y * sa)
            + u1 * abs(y * ca - x * sa)
            + v0 * abs(x * cb + y * sb)
            + v1 * abs(y * cb - x * sb)
        )
        if gap > best:
            best = gap
            nx, ny = (x, y) if z >= 0 else (-x, -y)
    if best <= 0:
        return best, nx, ny
    # At least one closest point is a vertex. Clamp in the other box's frame.
    dist = math.inf
    for j in range(2):
        if j == 0:
            c, s, r, t, w0, w1, h0, h1, sign = ca, sa, cb, sb, u0, u1, v0, v1, 1.0
        else:
            c, s, r, t, w0, w1, h0, h1, sign = cb, sb, ca, sa, v0, v1, u0, u1, -1.0
        for i in (-0.5, 0.5):
            for k in (-0.5, 0.5):
                x = sign * dx - i * w0 * c + k * w1 * s
                y = sign * dy - i * w0 * s - k * w1 * c
                l, d = x * r + y * t, y * r - x * t
                l -= min(0.5 * h0, max(-0.5 * h0, l))
                d -= min(0.5 * h1, max(-0.5 * h1, d))
                z = l * l + d * d
                if z < dist and z > 0:
                    dist = z
                    nx, ny = sign * (l * r - d * t), sign * (l * t + d * r)
    length = math.sqrt(dist)
    return length, nx / length, ny / length


@njit(cache=True)
def variance(nx, ny, angle, scales):
    c, s = math.cos(np.float64(angle)), math.sin(np.float64(angle))
    nx64, ny64 = np.float64(nx), np.float64(ny)
    return (
        ((nx64 * c + ny64 * s) * np.float64(scales[0])) ** 2
        + ((ny64 * c - nx64 * s) * np.float64(scales[1])) ** 2
    )


@njit(cache=True)
def anisotropic_clearance(a, b, u, v):
    m_euc, cx, cy = box_normal(a, b, u, v)
    s_euc = math.sqrt(variance(cx, cy, a[3], a[4:]))
    if m_euc <= 0.0:
        return m_euc, s_euc, m_euc
    best_g, best_s = m_euc, s_euc
    best_ratio = m_euc / s_euc
    dx, dy = np.float64(b[0]) - np.float64(a[0]), np.float64(b[1]) - np.float64(a[1])
    ca, sa = math.cos(np.float64(a[2])), math.sin(np.float64(a[2]))
    cb, sb = math.cos(np.float64(b[2])), math.sin(np.float64(b[2]))
    u0, u1 = np.float64(u[0]), np.float64(u[1])
    v0, v1 = np.float64(v[0]), np.float64(v[1])
    for x, y in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb)):
        z = dx * x + dy * y
        gap = abs(z) - 0.5 * (
            u0 * abs(x * ca + y * sa) + u1 * abs(y * ca - x * sa)
            + v0 * abs(x * cb + y * sb) + v1 * abs(y * cb - x * sb)
        )
        if gap > 0.0:
            nx, ny = (x, y) if z >= 0.0 else (-x, -y)
            sc = math.sqrt(variance(nx, ny, a[3], a[4:]))
            ratio = gap / sc
            if ratio > best_ratio:
                best_ratio, best_g, best_s = ratio, gap, sc
    return best_g, best_s, m_euc


@njit(cache=True)
def directional_ego(a, b, u, v):
    g, s, _ = anisotropic_clearance(a, b, u, v)
    return g, s


@njit(cache=True)
def conflict(prior, actual, other, u, v, q, eta, single=False):
    for k in range(len(actual)):
        g1, s1, m1 = anisotropic_clearance(actual[k], other[k], u, v)
        if g1 - q * s1 <= 0.0:
            if single:
                return True
            m0 = box_normal(prior[k], other[k], u, v)[0]
            if m0 - m1 > eta or (
                m1 <= 0.0
                and (
                    m0 - m1 > PENETRATION_EPS
                    or (
                        m0 <= 0.0
                        and math.hypot(
                            np.float64(actual[k, 0]) - np.float64(prior[k, 0]),
                            np.float64(actual[k, 1]) - np.float64(prior[k, 1]),
                        )
                        > PENETRATION_EPS
                    )
                )
            ):
                return True
    return False


@njit(cache=True)
def following_pressure(prior, actual, other, u, v, speed_i, q, single=False):
    width = 0.5 * (u[1] + v[1]) + 0.12
    horizon_gap = 0.5 * (u[0] + v[0]) + 0.38 * speed_i + 0.8
    for k in range(len(actual)):
        c, s = math.cos(other[k, 2]), math.sin(other[k, 2])
        dx1, dy1 = actual[k, 0] - other[k, 0], actual[k, 1] - other[k, 1]
        along1 = dx1 * c + dy1 * s
        if along1 <= 0:
            continue
        s_along = math.sqrt(variance(c, s, actual[k, 3], actual[k, 4:]))
        if along1 - q * s_along >= horizon_gap:
            continue
        lat1 = -dx1 * s + dy1 * c
        if abs(lat1) >= width:
            continue
        dpsi = math.atan2(
            math.sin(actual[k, 2] - other[k, 2]), math.cos(actual[k, 2] - other[k, 2])
        )
        if abs(dpsi) >= 0.62:
            continue
        if single:
            return True
        dx0, dy0 = prior[k, 0] - other[k, 0], prior[k, 1] - other[k, 1]
        along0 = dx0 * c + dy0 * s
        lat0 = -dx0 * s + dy0 * c
        if along0 - along1 > 0.7 or abs(lat0) >= width:
            return True
    return False


def release_conflict(actual, prior, other, u, v, zones):
    from hierarchical_world_model.exid_ind.paired_control import arrival

    times = DT * np.arange(1, len(actual) + 1)
    for p, r, gap in zones:
        npc = arrival(other, r, v, times)
        if not np.isfinite(npc):
            continue
        ego_prior = arrival(prior, p, u, times)
        if not np.isfinite(ego_prior):
            continue
        base = abs(ego_prior - npc)
        if base >= gap:
            continue
        ego_actual = arrival(actual, p, u, times)
        now = abs(ego_actual - npc) if np.isfinite(ego_actual) else math.inf
        if now > base + 0.35:
            return True
    return False


@njit(cache=True)
def histories(poses, valid, tangents):
    """Observed suffix only, ending at the decision. Pad cold starts with current data."""
    n, frames = valid.shape
    out = np.zeros((n, HISTORY, 6), np.float32)
    for i in range(n):
        first = frames - 1
        while first > max(0, frames - HISTORY) and valid[i, first - 1]:
            first -= 1
        for t in range(HISTORY):
            f = max(first, frames - HISTORY + t)
            yaw = poses[i, f, 2] - tangents[i]
            out[i, t, 0] = poses[i, f, 3] * math.cos(yaw)
            out[i, t, 1] = poses[i, f, 3] * math.sin(yaw)
            out[i, t, 2] = int(frames - HISTORY + t >= first)
            if f > first:
                span = min(3, f - first)
                inv_dt = 1.0 / (span * DT)
                out[i, t, 3] = (out[i, t, 0] - out[i, t - span, 0]) * inv_dt
                out[i, t, 4] = (out[i, t, 1] - out[i, t - span, 1]) * inv_dt
                a = poses[i, f, 2] - poses[i, f - span, 2]
                out[i, t, 5] = math.atan2(math.sin(a), math.cos(a)) * inv_dt
    return out


@njit(cache=True)
def neighbours(poses, groups, valid, size):
    """Contiguous simultaneous groups. No future availability in these features."""
    out = np.zeros((len(poses), 12), np.float32)
    out[:, 0] = out[:, 2] = out[:, 6] = RANGE
    first = 0
    while first < len(poses):
        stop = first + 1
        while stop < len(poses) and groups[stop] == groups[first]:
            stop += 1
        for i in range(first, stop):
            c, s = math.cos(poses[i, 2]), math.sin(poses[i, 2])
            out[i, 9] = math.atan2(s, c)
            for j in range(first, stop):
                if i == j or not valid[j]:
                    continue
                x, y = poses[j, 0] - poses[i, 0], poses[j, 1] - poses[i, 1]
                along = x * c + y * s
                if abs(x * s - y * c) > 0.5 * (size[i, 1] + size[j, 1]) + 0.3:
                    continue
                k = 0 if along >= 0 else 2
                if abs(along) < out[i, k]:
                    out[i, k] = abs(along)
                    out[i, k + 1] = (
                        poses[j, 3] * math.cos(poses[j, 2] - poses[i, 2]) - poses[i, 3]
                    )
        first = stop
    return out


def route_stitch_pair(path, s0, speed):
    s_end = float(path.s[-1])
    v = max(0.0, float(speed))
    s0_f = float(s0)
    s1 = min(s0_f + 0.8 * v, s_end)
    s2 = min(s0_f + 1.6 * v, s_end)
    poses = path.from_frenet(np.array([s0_f, s1, s2], dtype=np.float64))
    p0 = poses[0]
    c0 = math.cos(float(p0[2]))
    sn0 = math.sin(float(p0[2]))
    out = []
    for sk, pk in ((s1, poses[1]), (s2, poses[2])):
        length = max(0.0, float(sk) - s0_f)
        if length < 1e-3:
            out.append(0.0)
            continue
        dx, dy = float(pk[0]) - float(p0[0]), float(pk[1]) - float(p0[1])
        lat = -dx * sn0 + dy * c0
        angle = float(pk[2]) - float(p0[2])
        dth = math.atan2(math.sin(angle), math.cos(angle))
        arc = (
            length * (1.0 - math.cos(dth)) / dth
            if abs(dth) > 1e-4 else 0.5 * length * dth
        )
        out.append(float(lat - arc))
    return out[0], out[1]


def map_context(paths, sd, speed, context, active, targets=None):
    from hierarchical_world_model.exid_ind.curved_world import conflict_geometry

    outer = (
        np.flatnonzero(active)
        if targets is None
        else targets[active[targets]]
    )
    inner = np.flatnonzero(active)
    for i in outer:
        s = sd[i, 0]
        context[i, 8] = sd[i, 1]
        context[i, 9] = math.atan2(math.sin(sd[i, 2]), math.cos(sd[i, 2]))
        context[i, 10], context[i, 11] = route_stitch_pair(paths[i], float(s), float(speed[i]))
        context[i, 4:6] = paths[i].curvature(s + np.array([0.0, 0.8 * speed[i]]))
        for j in inner:
            if i == j:
                continue
            for a, b in conflict_geometry(paths[i], paths[j]):
                d, e = a - s, b - sd[j, 0]
                if 0 <= d < context[i, 6] and 0 <= e < RANGE:
                    context[i, 6:8] = d, e / max(1.0, speed[j]) - d / max(1.0, speed[i])


class Predictor(nn.Module):
    """Independent longitudinal and lateral predictors with kinematic bounds."""

    def __init__(self):
        super().__init__()
        self.encoder_s = self._encoder(3)
        self.fusion_s = self._fusion(108)
        self.mean_s_raw = nn.Linear(48, 8)
        self.scale_s_raw = nn.Linear(48, 8)
        self.encoder_lat = self._encoder(5)
        self.fusion_lat = self._fusion(104)
        self.mean_lat_raw = nn.Linear(48, 16)
        self.scale_lat_raw = nn.Linear(48, 8)
        self.register_buffer("time", torch.arange(1, 9).float()[None, :, None] * 0.2)
        self.register_buffer("units", torch.tensor([35.0, 2.5, 1.0, 4.0, 2.0, 0.2]))
        self.register_buffer(
            "environment",
            torch.tensor([72.0, 15.0, 72.0, 15.0, 0.02, 0.02, 72.0, 10.0, 2.0, 0.5, 4.0, 4.0]),
        )
        self.register_buffer("vel_cap", torch.tensor(VEL_CAP))
        self.register_buffer("accel_cap", torch.tensor(ACCEL_CAP))

    @staticmethod
    def _encoder(channels):
        return nn.Sequential(
            nn.Conv1d(channels, 16, 3), nn.SiLU(), nn.Conv1d(16, 16, 3), nn.SiLU(), nn.Flatten()
        )

    @staticmethod
    def _fusion(features):
        return nn.Sequential(
            nn.Linear(features, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 48), nn.LayerNorm(48), nn.SiLU(),
        )

    def forward(self, h, x):
        batch = h.size(0)
        if not self.training and h.device.type == "cpu" and batch % 4:
            padding = -batch % 4
            h = nn.functional.pad(h, (0, 0, 0, 0, 0, padding))
            x = nn.functional.pad(x, (0, 0, 0, padding))
        normalized = torch.tanh(h / self.units)
        flag = h[..., 2:3]
        hist_s = torch.cat((normalized[..., :1], flag, normalized[..., 3:4]), -1)
        hist_lat = torch.cat((normalized[..., :2], flag, normalized[..., 4:]), -1)
        x_norm = torch.tanh(x / self.environment)
        enc_s = self.encoder_s(hist_s.transpose(1, 2))
        enc_lat = self.encoder_lat(hist_lat.transpose(1, 2))
        feat_s = self.fusion_s(torch.cat((enc_s, x_norm), 1))
        feat_lat = self.fusion_lat(torch.cat((enc_lat, x_norm[:, 4:]), 1))

        t = self.time
        cap_mean_s = 0.5 * 8.0 * t.square() + 0.5 * t
        mean_s = h[:, -1:, 0:1] * t + cap_mean_s * torch.tanh(self.mean_s_raw(feat_s).unsqueeze(-1))
        mean_lat_raw = self.mean_lat_raw(feat_lat).reshape(-1, 8, 2)
        v_d_eff = h[:, -1:, 1:2].clamp(-2.5, 2.5)
        d_time = 0.8 * (1.0 - torch.exp(-t / 0.8))
        cap_mean_d = 0.5 * 2.5 * t.square() + 0.4 * t
        mean_d = v_d_eff * d_time + cap_mean_d * torch.tanh(mean_lat_raw[..., 0:1])
        mean_psi = 0.6 * t * torch.tanh(mean_lat_raw[..., 1:2])
        mean = torch.cat((mean_s, mean_d, mean_psi), dim=-1)
        cap_scale = self.vel_cap * t + 0.5 * self.accel_cap * t.square()
        scale_raw = torch.stack((self.scale_s_raw(feat_s), self.scale_lat_raw(feat_lat)), dim=-1)
        scale = FLOOR + cap_scale * torch.sigmoid(scale_raw)
        return mean[:batch], scale[:batch]


def decode(route, origin, delta, scales):
    local = np.asarray(origin, dtype=np.float64) + np.asarray(delta, dtype=np.float64)
    if route is None:
        poses = local
        angle = np.zeros_like(local[..., 0])
    else:
        poses = route.from_frenet(*np.moveaxis(local, -1, 0))
        angle = poses[..., 2] - local[..., 2]
    return np.concatenate(
        (poses, angle[..., None], np.asarray(scales, dtype=np.float64)), axis=-1
    )


@njit(cache=True)
def interpolate(start, nodes, n):
    """25 Hz linear interpolation. Only the 2 s sensitivity extends the last slope."""
    out = np.empty((len(start), n, 6))
    for i in range(len(start)):
        for k in range(n):
            j = min(k // 5, 7)
            w = (k + 1 - 5 * j) / 5
            for p in range(6):
                a = start[i, p] if j == 0 else nodes[i, j - 1, p]
                diff = nodes[i, j, p] - a
                if p == 2 or p == 3:
                    diff = math.atan2(math.sin(diff), math.cos(diff))
                value = a + w * diff
                out[i, k, p] = max(FLOOR, value) if p >= 4 else value
    return out


@torch.inference_mode()
def predict(model, poses, valid, groups, n, size, paths=None, targets=None):
    """Only physical observations through the decision and static route geometry."""
    now = poses[:, -1]
    context = neighbours(now, groups, valid[:, -1], size)
    idx = (
        np.arange(len(now), dtype=np.int64)
        if targets is None
        else np.asarray(targets, dtype=np.int64)
    )
    if not len(idx):
        return np.empty((0, n, 6))
    if paths is None:
        local = now[idx, :3]
        angles = np.zeros(len(idx))
    else:
        local_all = np.zeros((len(now), 3), dtype=np.float64)
        need = valid[:, -1].copy()
        need[idx] = True
        for k in np.flatnonzero(need):
            local_all[k] = paths[k].to_frenet(now[k, :3])
        map_context(paths, local_all, now[:, 3], context, valid[:, -1], idx)
        local = local_all[idx]
        angles = now[idx, 2] - local[:, 2]
    features = histories(poses[idx], valid[idx], angles)
    mean, scale = (
        v.numpy()
        for v in model(torch.from_numpy(features), torch.from_numpy(context[idx]))
    )
    if paths is None:
        nodes = decode(None, local[:, None], mean, scale)
    else:
        nodes = np.stack(
            [
                decode(paths[i], a, d, s)
                for i, a, d, s in zip(idx, local, mean, scale, strict=True)
            ]
        )
    start = np.column_stack((now[idx, :3], angles, np.full((len(idx), 2), FLOOR)))
    return interpolate(start, nodes, n)


def arrival_conflict(actual, prior, other, u, v, zones, single):
    from hierarchical_world_model.exid_ind.paired_control import arrival

    times = DT * np.arange(1, len(actual) + 1)
    for p, r, gap in zones:
        npc = arrival(other, r, v, times)
        if not np.isfinite(npc):
            continue
        after = abs(arrival(actual, p, u, times) - npc)
        before = abs(arrival(prior, p, u, times) - npc)
        if after < gap and (single or after + 0.20 < before):
            return True
    return False
