"""Recover the exact pre-K condition in the original variable-width generation batches."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison import knot_scales as scales
from ads.comparison.highD import safety_stream as src
from ads.comparison.highD.traffic_modes import s


def recover():
    torch.set_num_threads(1)
    dest = scales.output("highD")
    roster = src.DEST / "streams.csv"
    assert src.sha256(roster) == src.read(src.DEST / "seal.json")["streams"]
    origins = pd.read_csv(roster).query("panel=='knots'")
    model = src.load_world(src.cohort_settings("highD_safety"))[0]
    item = s.GeneratedInstance.load(src.CACHE / (origins.instance.iloc[0] + ".npz"))
    source = src.GeneratedSource(
        model,
        item.assets,
        master_seed=src.SEED,
        purpose=src.PURPOSE,
        stream=origins.prior.unique().item(),
        source_kind="tail_generated",
    )
    original = model._compose
    saved = []

    def capture(scenario, **kwargs):
        result = original(scenario, **kwargs)
        for j, check in enumerate(result.qualification):
            if check["qualified"]:
                saved.append(
                    (
                        scenario.c0[j].copy(),
                        scenario.slot_mask[j].copy(),
                        scenario.vehicle_dimensions[j].copy(),
                    )
                )
        return result

    with patch.object(model, "_compose", capture):
        items = [x for _ in range(8) for x in source.sample(32)]
    assert len(saved) == len(items) == len(origins) == 256
    for x, row in zip(items, origins.itertuples(), strict=True):
        original = s.GeneratedInstance.load(src.CACHE / (row.instance + ".npz"))
        assert original.instance_hash == row.instance and x.root_sample_id == row.root
        assert x.instance_hash == row.instance
        assert src.physical(x) == row.physical
        assert src.array_hash(x.event.exogenous_state.as_dict(), {}) == row.exogenous
    c0, mask, size = map(np.stack, zip(*saved, strict=True))
    np.savez_compressed(
        dest / "contexts.npz",
        c0=c0,
        mask=mask,
        size=size,
        instance=origins.instance.to_numpy(str),
    )
    print(
        "Restored",
        len(items),
        "exact generated instances from",
        source.index,
        "draws",
        flush=True,
    )


if __name__ == "__main__":
    recover()
