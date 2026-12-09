"""Relabel the existing verified keep pool using causal braking and steering."""

import numpy as np

from ads.carl.repair_interaction import corridor_context, interaction_features
from ads.carl.repair_protocol import INPUTS, KEEP, OFFICIAL, OUTPUT, WORK, read, reference, save_once, verify
from ads.common.control import carl_action_commands
from ads.common.instances import GeneratedInstance


def requested_accelerations(actions, measurements):
    return np.asarray([
        carl_action_commands(a, steering=m[6], speed=np.linalg.norm(m[2:4]), acceleration=m[4])[0]
        for a, m in zip(actions, measurements, strict=True)
    ])


def anchor_context(event, states, frames):
    geometry = event.geometry
    front, features = [], []
    for frame in frames:
        state = states[int(frame)]
        ahead, rear = corridor_context(event.valid, event.vehicle_dimensions, state)
        front.append(ahead)
        features.append(interaction_features(ahead, rear, geometry, state[0]))
    return front, np.stack(features)


def keep_labels(event, states, actions, frames, measurements):
    front, interaction = anchor_context(event, states, frames)
    target = requested_accelerations(actions, measurements)
    braking = np.asarray([
        (c['gap_m'] is not None and c['gap_m'] < 35.)
        or (c['ttc_s'] is not None and c['ttc_s'] <= 8.) for c in front
    ]) & (target <= -.4)
    lateral = np.abs(actions[:, 1]) >= .025
    critical = braking | lateral
    open_road = np.asarray([
        c['gap_m'] is None or (c['gap_m'] >= 40. and c['closing_mps'] <= 0.) for c in front
    ])
    return dict(critical_window=critical, following_braking=braking, lateral_avoidance=lateral,
                free_flow=open_road, open_road_overbraking=open_road & (target < -.5) & ~critical,
                interaction=interaction, requested_acceleration=target)


def run():
    source = INPUTS / 'keep/materials.json'
    baseline = read(source)
    if baseline['official'] != reference(OFFICIAL):
        raise ValueError('Keep targets belong to another official model')
    report = {key: value for key, value in baseline.items() if key not in ('training', 'validation')}
    report.update(source=reference(source), training=[], validation=[],
                  critical_definition='Front gap <35 m or TTC <=8 s with requested acceleration <=-0.4 m/s², or absolute steering >=0.025',
                  free_flow_definition='No front vehicle or opening/nonclosing front gap >=40 m')
    counts = {}
    for role in ('training', 'validation'):
        totals = dict.fromkeys(('following_braking', 'lateral_avoidance', 'critical_window',
                                'free_flow', 'open_road_overbraking'), 0)
        for i, original in enumerate(baseline[role]):
            row = dict(original)
            path = WORK / 'keep/contextual_labels' / (row['instance_id'] + '.npz')
            if not path.exists():
                instance = GeneratedInstance.load(verify(row['instance']))
                with np.load(verify(row['tensors'])) as data:
                    labels = keep_labels(instance.event, data['states'], data['Y'],
                                         data['frame_id'], data['X/measurements'])
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **labels)
                temporary.replace(path)
            row['anchor_labels'] = reference(path)
            with np.load(path) as data:
                for label in totals:
                    totals[label] += int(data[label].sum())
            report[role].append(row)
            if (i+1)%512 == 0:
                print(f'keep {role}: {i+1}/{len(baseline[role])}', flush=True)
        counts[role] = totals
    report['critical_counts'] = counts
    save_once(KEEP, report)
    return report


def road_edge_retention():
    """Identify successful inward steering close to either outside road edge."""
    path = OUTPUT / 'keep/road_edge_retention.json'
    if path.exists():
        report = read(path)
        verify(report['source'])
        return set(map(tuple, report['anchors']))
    anchors = []
    sides = dict(left=0, right=0)
    for row in read(KEEP)['training']:
        with np.load(verify(row['anchor_labels'])) as labels:
            candidates = labels['lateral_avoidance']
        if not candidates.any():
            continue
        instance = GeneratedInstance.load(verify(row['instance']))
        geometry = instance.event.geometry
        centers = np.asarray([geometry.center_y(i) for i in geometry.lane_ids])
        lower = (centers - geometry.lane_widths / 2).min()
        upper = (centers + geometry.lane_widths / 2).max()
        width = instance.event.vehicle_dimensions[0, 1]
        with np.load(verify(row['tensors'])) as data:
            frames = data['frame_id'][candidates]
            states = data['states'][frames, 0]
            steer = data['Y'][candidates, 1]
        for sign, edge, name in ((1, upper, 'left'), (-1, lower, 'right')):
            clearance = sign * (edge - states[:, 1]) - width / 2
            keep = (clearance <= 1.25) & (sign * states[:, 3] >= .15) & (sign * steer < 0.)
            anchors.extend([row['instance_id'], int(frame)] for frame in frames[keep])
            sides[name] += int(keep.sum())
    save_once(path, dict(source=reference(KEEP), anchors=anchors, sides=sides,
                         maximum_clearance_m=1.25, minimum_outward_speed_mps=.15))
    return set(map(tuple, anchors))


if __name__ == '__main__':
    run()
