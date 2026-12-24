"""Show median-time verified development failures against the same-world response."""

import numpy as np
import pandas as pd
import torch

from ads.common.expert import Candidate, execute_candidate
from ads.common.instances import GeneratedInstance, file_hash
from ads.common.setup import REPO_ROOT
from ads.common.world import FrozenWorldFactory
from ads.comparison.highD.challenge import CACHE, OUT
from ads.comparison.paired_replays import replay

FOLDER = OUT / "replication"


def frames(item, arm, states, flags=None):
    event = item.event
    ticks, slots = np.nonzero(np.broadcast_to(event.valid, states.shape[:2]))
    x, y, vx, vy = states[ticks, slots, :4].T
    length, width = event.vehicle_dimensions[slots].T
    bits = np.zeros((*states.shape[:2], 2), bool)
    if flags is not None:
        bits[1:] = flags
    return pd.DataFrame(
        dict(
            instance_id=item.instance_hash,
            arm=arm,
            slot=slots,
            time_s=ticks * 0.04,
            x_m=x,
            y_m=y,
            heading_rad=np.arctan2(vy, vx),
            speed_mps=np.hypot(vx, vy),
            length_m=length,
            width_m=width,
            autonomous_npc=False,
            contact=bits[ticks, slots, 0],
            offroad=bits[ticks, slots, 1],
        )
    )


def example(model, outcome, factory):
    data = pd.read_csv(FOLDER / f"{model}_checks.csv")
    selected = data[data.strict & data.arm.eq("reserve")].merge(
        pd.read_csv(FOLDER / f"{model}.csv"), on="instance", suffixes=("", "_record"), validate="one_to_one"
    )
    selected = selected[selected[outcome]].sort_values(["physics_steps", "block"])
    if selected.empty:
        raise ValueError(f"Missing verified examples for {model} {outcome}")
    row = selected.iloc[len(selected) // 2]
    uid = row.instance
    item = GeneratedInstance.load(CACHE / f"{uid}.npz")
    response = pd.read_csv(FOLDER / "response_checks.csv")
    (case,) = response[response.verified & response.instance.eq(uid)].itertuples()
    teacher = execute_candidate(item, factory, Candidate(int(case.lane), float(case.speed)))
    if (
        not teacher.success
        or not np.isclose(case.progress_m, teacher.progress)
        or len(teacher.controls) != 149
    ):
        raise ValueError("Could not reproduce the successful witness")
    trace = CACHE / model / f"{uid}.npz"
    if file_hash(trace) != row.trace:
        raise ValueError("Trace hash mismatch")
    with np.load(trace) as baseline:
        np.testing.assert_allclose(baseline["states"][0], teacher.states[0], atol=1e-6)
        flags = np.stack([baseline["diagnostic_crashed"], baseline["diagnostic_offroad"]], axis=-1)
        base = frames(item, "Base", baseline["states"], flags)
        if not base.loc[base.slot.eq(0), "contact" if outcome == "collision" else "offroad"].any():
            raise ValueError("Unconfirmed event")
    result = pd.concat([base, frames(item, "Verified response", teacher.states)], ignore_index=True)
    path = FOLDER / f"challenge_{model}_{outcome}.csv"
    result.to_csv(path, index=False)
    return replay(("highD", model, path, uid, None))


if __name__ == "__main__":
    torch.set_num_threads(1)
    factory = FrozenWorldFactory(REPO_ROOT / "hierarchical_world_model/config.yaml", device="cpu")
    cases = [("carl", "collision"), ("carl", "offroad"), ("diffusion_planner", "collision")]
    summary = pd.DataFrame([example(model, event, factory) for model, event in cases])
    summary.to_csv(FOLDER / "replays.csv", index=False)
    print(summary[["ads", "frames", "gif"]].to_string(index=False))
