"""Compare raw IDM and continuous contact predictions against pinned upstream code.
Pass the Waymax checkout, directory of its extra dependencies, and TwoDimTTC.py.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ads.comparison.protocol import sha256
from hierarchical_world_model.comparison.path_control import follow, leader
from process_dataset.shared.contact_time import ttc


def contact(source):
    upstream = runpy.run_path(source)
    size = np.array([4.5, 1.8])
    cases = dict(
        closing=[20.0, 0, 0, 3, 0],
        parallel=[20, 5, 0, 11, 0],
        crossing=[20, -20, np.pi / 2, 0, 10],
        stationary=[20, 0, 0, 0, 0],
        overlap=[2, 0, 0, 5, 0],
    )
    a = np.tile([0.0, 0.0, 0.0, 10.0, 0.0], (len(cases), 1))
    a[3, 3] = 0.0
    b = np.array(list(cases.values()))
    data = {}
    for key, p in zip("ij", [a, b], strict=True):
        x, y, h, vx, vy = p.T
        for name, val in zip(
            "x y hx hy vx vy length width".split(),
            [x, y, np.cos(h), np.sin(h), vx, vy, *size],
            strict=True,
        ):
            data[name + "_" + key] = val
    raw = upstream["TTC"](pd.DataFrame(data), "values")
    value = ttc(a, b, size, size)
    np.testing.assert_allclose(
        value, np.where(np.array(list(cases)) == "overlap", 0, raw), atol=1e-7
    )
    return pd.DataFrame(
        dict(case=list(cases), local_s=value, upstream_s=raw, source=sha256(source))
    )


def route():
    import jax.numpy as jnp
    from waymax import datatypes
    from waymax.agents import waypoint_following_agent as original

    class Audit(original.IDMRoutePolicy):
        def _compute_lead_velocity(self, vel, collisions, mask):
            self.hit = np.array(collisions[0])
            return super()._compute_lead_velocity(vel, collisions, mask)

        def _compute_lead_distance(self, **kw):
            out = super()._compute_lead_distance(**kw)
            self.gap = float(out[0])
            return out

    policy = Audit(
        lookahead_from_current_position=False,
        max_lookahead=61,
        additional_lookahead_points=0,
    )
    for case, speed in [
        ("free", None),
        ("stopped", 0.0),
        ("decelerating_0", 9.0),
        ("decelerating_1", 7.0),
        ("bend", 5.0),
    ]:
        t = np.arange(61.0)
        path = np.column_stack([t, 0 * t, 0 * t])
        if case == "bend":
            path = np.column_stack(
                [45 * np.sin(t / 45), 45 * (1 - np.cos(t / 45)), t / 45]
            )
        state = np.array(
            [[*path[0], 11.0], [*path[23], speed or 0.0], [*path[37], 8.0]]
        )
        if speed is None:
            state[1:, 1] = 30
        size = np.tile([4.55, 1.81], (3, 1))

        def pack(poses):
            x, y, yaw = jnp.array(poses, dtype=jnp.float32).transpose(2, 0, 1)
            v = jnp.broadcast_to(jnp.asarray(state[:, 3:4], dtype=x.dtype), x.shape)
            return datatypes.Trajectory.zeros(x.shape).replace(
                x=x,
                y=y,
                yaw=yaw,
                valid=jnp.ones_like(x, dtype=bool),
                length=jnp.full_like(x, 4.55),
                width=jnp.full_like(x, 1.81),
                vel_x=v * jnp.cos(yaw),
                vel_y=v * jnp.sin(yaw),
            )

        cur = pack(state[:, None, :3])
        logs = np.repeat(state[:, None, :3], 61, axis=1)
        logs[0] = path
        a = float(policy._get_accel(pack(logs), cur.xyz[:, 0], cur.speed[:, 0], cur)[0])
        index, gap, v = leader(path, state, size, 0, np.ones(3, bool))
        original_index = (
            int(policy.hit[:, policy.hit.any(0).argmax()].argmax())
            if policy.hit.any()
            else -1
        )
        assert index == original_index
        actual = follow(11.0, v, gap)
        np.testing.assert_allclose(
            [actual, gap if index >= 0 else -1], [a, policy.gap], atol=1e-5
        )
        yield dict(
            case=case,
            local_leader=index,
            upstream_leader=original_index,
            gap=gap,
            upstream_gap=policy.gap,
            local_accel=actual,
            upstream_accel=a,
            source=sha256(Path(original.__file__)),
        )


if __name__ == "__main__":
    sys.path.extend(sys.argv[1:3])
    contact(Path(sys.argv[3])).to_csv("results/evt/contact_check.csv", index=False)
    pd.DataFrame(route()).to_csv(
        "results/hierarchical_world_model/dataset_comparison/route_check.csv",
        index=False,
    )
