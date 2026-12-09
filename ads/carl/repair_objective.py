"""Differentiable CaRL commands and the deployed 25 Hz actuator recurrence."""

from collections import Counter
from copy import deepcopy

import numpy as np
import torch

from ads.common.control import CARL_MAX_STEERING, PHYSICS_DT, CARL_CONTROL_DT

TRAINABLE = ("features_extractor.cnn.18.", "features_extractor.cnn.19.",
             "features_extractor.state_linear.", "features_extractor.linear.",
             "policy_head.", "dist_mu.", "dist_sigma.")
ACCELERATION_FILTER_S = .2
FREE_FLOW_ACCELERATION_INCREMENT = PHYSICS_DT * 3.2 / (PHYSICS_DT + ACCELERATION_FILTER_S)


class CaRLActionSampler:
    """Half critical, half all anchors; cycle maneuver, root, case and stage."""

    def __init__(self, samples, seed, *, protected_roots=(), state=None):
        self.samples = samples
        self.rng = np.random.default_rng(seed)
        self.groups = {'critical': {}, 'all': {}}
        self.visits, self.queues = Counter(), {}
        self.repeat_exposures = 0
        protected = set(protected_roots)
        for i, row in enumerate(samples.metadata):
            if row['scene_id'] in protected or row.get('purpose') in ('development', 'final_test'):
                raise ValueError('Held-out correction entered training')
            for pool in ('all', 'critical') if row['critical_window'] else ('all',):
                node = self.groups[pool]
                for key in (row['action'], row['scene_id'], row['instance_id'], row['stage']):
                    node = node.setdefault(str(key), {})
                node[i] = None
        if not self.groups['critical'] or len(samples.metadata) < 32:
            raise ValueError('Correction needs critical windows and 32 eligible anchors')
        if state:
            if state['keys'] != self.keys():
                raise ValueError('Action sampler material changed')
            self.rng.bit_generator.state = state['rng']
            self.visits = Counter({int(k):v for k,v in state['visits'].items()})
            self.queues = deepcopy(state['queues'])
            self.repeat_exposures = state['repeat_exposures']

    def keys(self):
        return [[r['instance_id'], r['frame_id'], r['action'], r['stage'], r['critical_window']]
                for r in self.samples.metadata]

    def draw(self, count):
        if count != 32:
            raise ValueError('The fixed correction quota is 32')
        indices = []
        action_visits = Counter()
        for i, n in self.visits.items():
            action_visits[self.samples.metadata[i]['action']] += n
        for pool in ['critical'] * 16 + ['all'] * 16:
            node, path = self.groups[pool], pool
            least = min(action_visits[a] for a in node)
            actions = sorted(a for a in node if action_visits[a] == least)
            action = actions[int(self.rng.integers(len(actions)))]
            node, path = node[action], path + '/' + action
            for _ in range(3):
                if not self.queues.get(path):
                    self.queues[path] = self.rng.permutation(sorted(node)).tolist()
                key = self.queues[path].pop()
                node, path = node[key], path + '/' + key
            eligible = [i for i in node if i not in indices]
            # A small case can exhaust its unique frames within a batch.
            if not eligible:
                eligible = [i for i,r in enumerate(self.samples.metadata) if i not in indices
                            and r['action'] == action and (pool == 'all' or r['critical_window'])]
            if not eligible:
                # Oversample a scarce maneuver only after exhausting its
                # distinct anchors; preserve its declared action quota.
                eligible = [i for i,r in enumerate(self.samples.metadata)
                            if r['action'] == action and (pool == 'all' or r['critical_window'])]
                self.repeat_exposures += 1
            least = min(self.visits[i] for i in eligible)
            index = int(self.rng.choice([i for i in eligible if self.visits[i] == least]))
            indices.append(index)
            self.visits[index] += 1
            action_visits[action] += 1
        return [self.samples[i] for i in indices]

    def state_dict(self):
        return dict(keys=self.keys(), visits=dict(self.visits), queues=deepcopy(self.queues),
                    rng=deepcopy(self.rng.bit_generator.state),repeat_exposures=self.repeat_exposures)


def configure(network):
    names=[]
    for name,p in network.named_parameters():
        p.requires_grad_(name.startswith((*TRAINABLE, "interaction_projection.")))
        if p.requires_grad:
            names.append(name)
    if not all(any(n.startswith(prefix) for n in names) for prefix in TRAINABLE):
        raise ValueError("CaRL native architecture differs from the declared trainable modules")
    return names


def actor(network, features):
    latent=network.get_features(features)
    distribution=network.get_action_dist_from_features(latent)[0]
    # Match the native distribution's deterministic dispatch (Beta uses its mean).
    action=network.unscale_action(distribution.get_actions(deterministic=True))
    return action, distribution.distribution


def actuator(action, measurements, length, *, steps=5, speeds=None):
    """Each output is the physical (acceleration, yaw) request consumed by Road.step.

    With recorded speeds, replay uses the same causal state at each physics tick.
    Without them the short open-loop speed recurrence is differentiable too.
    """
    speed=measurements[:,2:4].norm(dim=1)
    acceleration=measurements[:,4]
    steering=measurements[:,6]
    values=[]
    for i in range(steps):
        if speeds is not None:
            speed=speeds[:,i]
        target=action[:,0]*torch.where(action[:,0]>=0,2.4,3.2)
        target=torch.where(speed+target*CARL_CONTROL_DT<0, -speed-.75*acceleration,target).clamp(-3.2,2.4)
        acceleration=acceleration+PHYSICS_DT/(PHYSICS_DT+ACCELERATION_FILTER_S)*(target-acceleration)
        rate=(action[:,1]*CARL_MAX_STEERING-steering)/CARL_CONTROL_DT
        steering=steering+PHYSICS_DT/(PHYSICS_DT+.05)*PHYSICS_DT*rate
        beta=torch.atan(.5*torch.tan(steering))
        requested=2*speed*torch.sin(beta)/length.clamp_min(1e-4)
        yaw=requested.clamp(-.6,.6)
        sine=(yaw*length/(2*speed.abs().clamp_min(1e-4))).clamp(-.999,.999)
        realised=torch.atan(2*torch.tan(torch.asin(sine))).clamp(-CARL_MAX_STEERING,CARL_MAX_STEERING)
        steering=torch.where(requested.abs()>.6,realised,steering)
        values.append(torch.stack((acceleration.clamp(-8,4),yaw),dim=1))
        next_speed=(speed+acceleration*PHYSICS_DT).clamp(0,100.)
        acceleration=torch.where((speed+acceleration*PHYSICS_DT<0)|(speed+acceleration*PHYSICS_DT>100.),
                                  torch.zeros_like(acceleration),acceleration)
        speed=next_speed
    return torch.stack(values,dim=1)


def loss(network, teacher, batch, *, correction=False):
    features=batch["features"]
    action,distribution=actor(network,features)
    with torch.no_grad():
        official,reference=actor(teacher,features)
    target=batch["target"] if correction else official
    measurements=features["measurements"]
    kwargs={"speeds":batch.get("physics_speeds")}
    axes = batch.get("action_mask", torch.ones_like(action, dtype=torch.bool))
    physical_action = torch.where(axes, action, target)
    predicted=actuator(physical_action,measurements,batch["length"],**kwargs)
    desired=actuator(target,measurements,batch["length"],**kwargs)
    # A 0.1 rad/s yaw error is comparable to a 1 m/s² acceleration error.
    scale=action.new_tensor((1.,10.))
    ticks = torch.arange(5,device=action.device)[None,:]<batch["steps"][:,None]
    mask = ticks[..., None] & axes[:, None, :]
    physical = ((predicted-desired)*scale).square()
    aligned = (physical * mask).sum() / mask.sum().clamp_min(1)
    normalized = ((action-target).square()*axes).sum()/axes.sum().clamp_min(1)
    kl = (torch.distributions.kl_divergence(reference,distribution)*axes).sum()/axes.sum().clamp_min(1)
    smoothness = aligned.new_zeros(())
    if not correction and not axes[:, 0].all():
        target_request = action[:, 0] * torch.where(action[:, 0] >= 0, 2.4, 3.2)
        increment = PHYSICS_DT / (PHYSICS_DT + ACCELERATION_FILTER_S) * (target_request - measurements[:, 4])
        # Bound abrupt control changes without cloning an official deceleration.
        excess = (increment.abs() - FREE_FLOW_ACCELERATION_INCREMENT).relu().square()
        free = ~axes[:, 0]
        smoothness = (excess * free).sum() / free.sum()
    total=aligned+.1*normalized+(.001 if correction else .01)*kl+smoothness
    return total,dict(physical=float(aligned.detach()), action=float(normalized.detach()),
                      kl=float(kl.detach()), smoothness=float(smoothness.detach()))
