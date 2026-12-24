"""Single-factor predictor, calibration and style objectives for M2-B."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_encoder as style


def seam_loss(theta, history):
    """Use only the current causal observation, including its measured lead gap."""
    last = history[:, -1]
    speed = last[:, 0].clamp_min(0)
    gap = torch.where(last[:, 5] > 0, last[:, 6].clamp_min(1e-8).reciprocal(), 1e4)
    leader = speed - last[:, 8]
    first = style.idm.torch_idm(gap.clamp_min(0.1), speed, leader, theta[:, :5])
    return functional.smooth_l1_loss(first.clamp(-6, 4), last[:, 2])


class CurvatureCalibration:
    """Mondrian scores ordered by predicted actor, with a global sparse-cell prior."""

    @staticmethod
    def strata(x):
        return np.searchsorted([.01,.04], np.abs(x[..., 4:6]).max(-1).astype(float), side="right")

    def __init__(self, scores, groups, alpha):
        self.global_q = fc.quantile(scores, alpha)
        self.cells = []
        for g in range(3):
            local = scores[groups == g]
            n = len(local)
            w = n / (n + 200.)
            raw = fc.quantile(local, alpha) if n else None
            q = self.global_q
            if n and raw != q:
                if np.isfinite(raw):
                    q = w * raw + (1-w) * q
                elif n >= 100:
                    q = np.inf
            self.cells.append(dict(stratum=f"S{g}", n=n, weight=w,
                              q_raw="inf" if raw == np.inf else raw,
                              q="inf" if q == np.inf else q,
                              sparse_fallback=not n or (raw == np.inf and n < 100)))

    @property
    def q(self):
        return np.array([float(c["q"]) for c in self.cells])


def entry_interval(actual, gate, size, times, q):
    """First possible and first certain occupancy on the decision grid."""
    from hierarchical_world_model.exid_ind.paired_control import arrival

    angle = gate[2] - actual[..., 3]
    width = q * np.hypot(np.cos(angle)*actual[..., 4], np.sin(angle)*actual[..., 5])
    low = arrival(actual, gate, (size[0]+2*width,size[1]), times)
    high = arrival(actual, gate, (size[0]-2*width,size[1]), times)
    return low, high


def conformal_arrival_conflict(actual, prior, other, u, v, zones, q_ego, single=False):
    from hierarchical_world_model.exid_ind.paired_control import arrival

    if q_ego == 0:
        return fc.arrival_conflict(actual, prior, other, u, v, zones, single)
    times = fc.DT * np.arange(1, len(actual)+1)
    for p,r,gap in zones:
        npc = arrival(other,r,v,times)
        if not np.isfinite(npc):
            continue
        low, high = entry_interval(actual,p,u,times,q_ego)
        after = max(low-npc, npc-high, 0.)
        before = abs(arrival(prior,p,u,times)-npc)
        if after < gap and (single or after+.20 < before):
            return True
    return False


def ring_conformal_newly_conflicting_arrivals(path_a,path_b,ego,npc,actual,expected,following,size_a,size_b,circulating,gap,q_ego):
    from hierarchical_world_model.rounD import world as ring

    if q_ego == 0:
        return ring.newly_conflicting_arrivals(path_a,path_b,ego,npc,actual,expected,following,size_a,size_b,circulating,gap)
    added = np.zeros(len(actual), bool)
    for entrant, through, a,b, through_length, reverse in (
        (path_a,path_b,ego,npc,size_b[0],False),(path_b,path_a,npc,ego,size_a[0],True)
    ):
        for s,t,p,r in ring.merge_conflict_zones(entrant,through,circulating):
            if np.linalg.norm(a[:2]-p[:2])>18 or np.linalg.norm(b[:2]-r[:2])>22:
                continue
            position = through.to_frenet(b[:3])[0]
            if entrant.to_frenet(a[:3])[0]>s+1.5 or not -through_length<t-position<24 or through.lane(position) not in circulating:
                continue
            if reverse:
                p,r = r,p
            other = ring.occupancy_start(following,r,size_b)
            prior = ring.occupancy_start(expected,p,size_a)
            low,high = entry_interval(actual,p,size_a,ring.FORECAST,q_ego)
            mask = np.isfinite(other) & np.isfinite(low)
            after = np.maximum.reduce([low[mask]-other[mask], other[mask]-high[mask],np.zeros(mask.sum())])
            added[mask] |= (after < gap) & (after+.2 < abs(prior[mask]-other[mask]))
    return added


from numba import njit


@njit(cache=True)
def slow_history(heading,speed,valid,ids,frames,indices,tangents):
    """Sample the contiguous observed suffix. Three 25 Hz ticks per derivative."""
    out = np.zeros((len(indices),8,6),np.float32)
    for i,f in enumerate(indices):
        first = f
        while first>max(f-38,0) and ids[first-1]==ids[f] and valid[first-1] and frames[first-1]==frames[first]-1:
            first-=1
        for k in range(8):
            tick = f-35+5*k
            p = max(first,tick)
            yaw = heading[p]-tangents[i]
            out[i,k,0] = speed[p]*np.cos(yaw)
            out[i,k,1] = speed[p]*np.sin(yaw)
            out[i,k,2] = tick>=first
            lag = min(3,p-first)
            if lag:
                prev = p-lag
                angle = heading[prev]-tangents[i]
                out[i,k,3] = (out[i,k,0]-np.float32(speed[prev]*np.cos(angle)))/(lag*fc.DT)
                out[i,k,4] = (out[i,k,1]-np.float32(speed[prev]*np.sin(angle)))/(lag*fc.DT)
                diff = heading[p]-heading[prev]
                out[i,k,5] = np.arctan2(np.sin(diff),np.cos(diff))/(lag*fc.DT)
    return out


class DualScalePredictor(fc.Predictor):
    def __init__(self):
        super().__init__()
        self.slow_encoder_s = self._slow(3)
        self.slow_encoder_lat = self._slow(5)
        self.slow_proj_s = nn.Linear(48,48)
        self.slow_proj_lat = nn.Linear(48,48)
        for layer in (self.slow_proj_s,self.slow_proj_lat):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _slow(channels):
        return nn.Sequential(nn.Conv1d(channels,12,3),nn.SiLU(),nn.Conv1d(12,12,3),nn.SiLU(),nn.Flatten())

    def features(self,h):
        z = torch.tanh(h/self.units)
        flag = h[...,2:3]
        return (torch.cat((z[...,:1],flag,z[...,3:4]),-1).transpose(1,2),
                torch.cat((z[...,:2],flag,z[...,4:]),-1).transpose(1,2))

    def forward(self,h,x,h_slow=None):
        if h_slow is None:
            h,h_slow = h.split((10,8),dim=1)
        batch = h.size(0)
        if not self.training and h.device.type=="cpu" and batch%4:
            padding = -batch%4
            h = functional.pad(h,(0,0,0,0,0,padding))
            h_slow = functional.pad(h_slow,(0,0,0,0,0,padding))
            x = functional.pad(x,(0,0,0,padding))
        s,lat = self.features(h)
        slow_s,slow_lat = self.features(h_slow)
        env = torch.tanh(x/self.environment)
        feat_s = self.fusion_s(torch.cat((self.encoder_s(s),env),1))
        feat_lat = self.fusion_lat(torch.cat((self.encoder_lat(lat),env[:,4:]),1))
        feat_s = feat_s+self.slow_proj_s(self.slow_encoder_s(slow_s))
        feat_lat = feat_lat+self.slow_proj_lat(self.slow_encoder_lat(slow_lat))
        t = self.time
        cap = .5*8.*t.square()+.5*t
        mean_s = h[:,-1:,0:1]*t + cap*torch.tanh(self.mean_s_raw(feat_s).unsqueeze(-1))
        raw = self.mean_lat_raw(feat_lat).reshape(-1,8,2)
        v = h[:,-1:,1:2].clamp(-2.5,2.5)
        d_time = .8*(1.-torch.exp(-t/.8))
        mean_d = v*d_time+(.5*2.5*t.square()+.4*t)*torch.tanh(raw[...,0:1])
        mean = torch.cat((mean_s,mean_d,.6*t*torch.tanh(raw[...,1:2])),-1)
        scales = torch.stack((self.scale_s_raw(feat_s),self.scale_lat_raw(feat_lat)),dim=-1)
        cap_scale = self.vel_cap*t+.5*self.accel_cap*t.square()
        return mean[:batch],(fc.FLOOR+cap_scale*torch.sigmoid(scales))[:batch]
