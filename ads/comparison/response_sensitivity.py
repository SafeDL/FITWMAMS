"""Compare logged trajectories up to the first difference in handover events."""

import numpy as np


def prefix(emp, det):
    """Audit logged arrays only. No saved state is restored or charged as a speedup."""
    length = [len(t["states"]) - 1 for t in (emp, det)]
    common = min(length)

    def events(t):
        h = t["handover"]
        if h.dtype == bool:
            return set(zip(*np.nonzero(h), strict=True))
        return {tuple(row) for row in h}

    first = min((i for i, _ in events(emp) ^ events(det)), default=None)
    stop = common if first is None else first
    assert 0 <= stop <= common
    equal = first is not None or length[0] == length[1]
    diff = emp["states"][: stop + 1] - det["states"][: stop + 1]
    changes = np.flatnonzero(np.any(diff != 0, axis=(1, 2)))
    for name in ("states", "visible", "commands"):
        if name in emp:
            n = stop if name == "commands" else stop + 1
            equal &= np.array_equal(emp[name][:n], det[name][:n])
    return {
        "steps": sum(length),
        "no_split": first is None,
        "split_at": first,
        "prefix_match": equal,
        "first_change": changes[0] if len(changes) else None,
        "max_pos_m": np.linalg.norm(diff[:, :, :2], axis=2).max(),
        "reusable": stop if equal else 0,
    }
