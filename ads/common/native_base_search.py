"""Shared physical-step budgets and verified witness traces for exiD and inD."""

import numpy as np

from ads.common.new_ads_cases import freeze
from hierarchical_world_model.exid_ind.curved_qualification import encode_scene
from process_dataset.shared.recording_split import sha256

BUDGET, EXTENDED = 450_000, 600_000


def save_case(folder, entry, base, choices, witnesses):
    starts = {start for start, _, _ in witnesses.values()}
    if len(starts) != 1:
        raise ValueError("Verified witnesses must share one intervention frame")
    meta, scene, plan, _ = entry
    dest = folder / meta["instance_id"]
    dest.mkdir(parents=True, exist_ok=True)
    arrays = {"reference": plan}

    def store(prefix, world):
        arrays.update(
            {
                prefix + "_trace": world.trace[: world.frame + 1],
                prefix + "_commands": world.commands[: world.frame],
                prefix + "_present": world.present[: world.frame + 1],
            }
        )

    store("base", base)
    actions = {"base": choices}
    for name, (_, world, decisions) in witnesses.items():
        actions[name] = decisions
        store(name, world)
    temporary = dest / "traces.part.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(dest / "traces.npz")
    freeze(
        dest / "case.json",
        {
            **meta,
            "scene": encode_scene(scene),
            "actions": actions,
            "intervention_frame": starts.pop(),
            "traces_sha256": sha256(dest / "traces.npz"),
        },
    )
    return str(dest)
