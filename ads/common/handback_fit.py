"""Deterministic sampling and checkpoint verification shared by repair learners."""

import json

import numpy as np
import pandas as pd
import torch

from ads.comparison.protocol import SEED, freeze, seed, sha256


def draws(pool, batch, updates):
    rng = np.random.default_rng(SEED)
    post = np.random.default_rng(seed("handback", "return"))
    count = batch * updates
    assert 0 < len(pool) <= count
    ids = np.concatenate(
        [
            rng.permutation(len(pool))
            for _ in range((count + len(pool) - 1) // len(pool))
        ]
    )
    queues = {}
    for i in ids[:count]:
        data, k = pool[i]
        assert 0 < k <= len(data)
        if not queues.get(i):
            queues[i] = list(rng.permutation(k))
        j = queues[i].pop()
        after = post.integers(k, len(data)) if k < len(data) else -1
        yield int(i), int(j), int(after)


def sample(pool, indices):
    values = [pool[i][0][j] for i, j, _ in indices]
    values.extend(pool[i][0][k] for i, _, k in indices if k >= 0)
    return values


def mean(loss, n):
    assert loss.ndim == 1 and n <= len(loss) <= 2 * n
    return (loss[:n].sum() + 0.25 * loss[n:].sum()) / n


def complete(dest):
    path = dest / "receipt.json"
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    assert receipt["protocol"] == sha256(dest.parent / "protocol.json")
    assert receipt["weight"] == sha256(dest / "weights.pth")
    assert not receipt["shield"]
    return True


def save(dest, state, stream, log):
    path = dest / "weights.pth"
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    reloaded = torch.load(pending, map_location="cpu", weights_only=True)
    assert all(
        torch.equal(v.detach().cpu(), reloaded[k]) and torch.isfinite(v).all()
        for k, v in state.items()
    )
    pending.replace(path)
    pd.DataFrame(stream, columns=["case", "correction", "post"]).to_csv(
        dest / "draws.csv", index=False
    )
    pd.DataFrame(log).to_csv(dest / "updates.csv", index=False)
    freeze(
        dest / "receipt.json",
        {
            "protocol": sha256(dest.parent / "protocol.json"),
            "weight": sha256(path),
            "updates": len(log),
            "shield": False,
        },
    )
