"""Supplementary highD interventions and independently archived negative controls."""

import numpy as np
import pandas as pd

from hierarchical_world_model.comparison.factual_preservation import (
    INTEGRATED,
    SLOTS,
    WORLD,
    cache,
)

ACTIONS = ("neutral", "braking", "cut_in", "acceleration")
CSV = INTEGRATED / "selective_response.csv"
SUMMARY = WORLD.parent / "dataset_comparison/handover_deepening/integrated"
DOMAINS = ("highD", "exiD", "rounD", "inD")
REASONS = {1: "conflict", 2: "conflict", 4: "following", 5: "release"}


def rebuild():
    """Save the five actors through first contact, without any post-contact states."""
    import torch

    from hierarchical_world_model.comparison.interaction_evidence import (
        DT,
        ONSET,
        WINDOW,
        straight_case,
    )

    torch.set_num_threads(1)
    states, transfers, contacts, sizes, events = straight_case()
    rows = []
    for action in ACTIONS:
        end = (
            int(contacts[action][0])
            if len(contacts[action])
            else len(states[action]) - 1
        )
        for j, slot in enumerate(SLOTS):
            event = events[action].get(slot)
            start, source, hop, reason = event if event else (-1, -1, 0, 0)
            if j:
                assert start == transfers[action][j - 1]
            for f, (x, y, yaw, speed) in enumerate(states[action][: end + 1, j]):
                rows.append(
                    {
                        "window": WINDOW,
                        "action": action,
                        "slot": slot,
                        "frame": f,
                        "time_from_onset_s": round((f - ONSET) * DT, 2),
                        "x_m": x,
                        "y_m": y,
                        "yaw_rad": yaw,
                        "speed_mps": speed,
                        "length_m": sizes[j, 0],
                        "width_m": sizes[j, 1],
                        "autonomous": 0 <= start <= f,
                        "trigger": REASONS[reason] if f == start else "",
                        "source_slot": source if f == start else -1,
                        "hop": hop if f == start else 0,
                        "scene_first_contact": bool(len(contacts[action]) and f == end),
                    }
                )
    table = pd.DataFrame(rows)
    measure(table)
    table.to_csv(CSV, index=False)
    print(CSV)


def measure(table):
    """Use the common time interval from onset to the first contact in any branch."""
    (key,) = table.window.unique()
    (idx,) = np.flatnonzero(cache("sequence_id") == key)
    geometry = cache("map_polylines")[idx, :, 0][:, [1, 4]]
    lanes = geometry[(geometry[:, 1] > 0) & (geometry[:, 0] < 2)]
    assert len(lanes) == 3
    sizes = cache("vehicle_dimensions")[idx, list(SLOTS)]
    assert set(table.action) == set(ACTIONS)
    onsets = table.loc[table.time_from_onset_s == 0, "frame"].unique()
    assert len(onsets) == 1, "All vehicles must have the same action onset"
    onset = onsets[0]
    end = table.frame[table.scene_first_contact].min()
    assert end > onset
    times = np.arange(end - onset + 1) / 25
    states, starts = {}, {}
    for action in ACTIONS:
        block = table[table.action == action].sort_values(["frame", "slot"])
        n = block.frame.max() + 1
        np.testing.assert_array_equal(block.frame, np.repeat(np.arange(n), len(SLOTS)))
        np.testing.assert_array_equal(block.slot, np.tile(SLOTS, n))
        np.testing.assert_allclose(block.time_from_onset_s, (block.frame - onset) / 25)
        np.testing.assert_allclose(
            block[["length_m", "width_m"]], np.tile(sizes, (n, 1))
        )
        assert n >= end + 1 and (
            n == 150 or block.scene_first_contact.sum() == len(SLOTS)
        )
        assert (block.frame[block.scene_first_contact] == n - 1).all()
        state = (
            block[["x_m", "y_m", "yaw_rad", "speed_mps"]]
            .to_numpy()
            .reshape(n, len(SLOTS), 4)
        )
        assert np.isfinite(state).all()
        if action == "neutral":
            prefix = state[: onset + 1]
        np.testing.assert_array_equal(state[: onset + 1], prefix)
        states[action] = state[onset : end + 1]
        starts[action] = {}
        for j, slot in enumerate(SLOTS):
            actor = block[block.slot == slot]
            events = actor[actor.trigger.fillna("").ne("")]
            if events.empty:
                assert not actor.autonomous.any()
                continue
            (event,) = events.itertuples()
            assert (
                event.frame >= onset
                and slot
                and event.source_slot == 0
                and event.hop == 1
            )
            assert event.trigger in REASONS.values()
            np.testing.assert_array_equal(actor.autonomous, actor.frame >= event.frame)
            if event.frame <= end:
                starts[action][j] = (event.frame - onset, event.trigger)
    return times, states, starts, sizes, lanes[lanes[:, 0].argsort()]


def controls():
    """Keep the single-branch margin probe separate from actual additional handovers."""
    source = pd.read_csv(SUMMARY / "coverage.csv")
    sample = source[
        (source.stratum == "overall")
        & (source.split == "test")
        & source.method.str.startswith("M2-Final")
    ].set_index("domain", verify_integrity=True)
    parallel = sample.loc[list(DOMAINS), ["parallel", "directional"]]
    summary = pd.read_csv(SUMMARY / "spatial_factual.csv")
    summary = summary[summary.method.str.startswith("M2-Final")].set_index(
        "domain", verify_integrity=True
    )
    assert pd.isna(summary.at["highD", "spatial_windows"])
    counts = {}
    for domain in DOMAINS[1:]:
        raw = pd.read_csv(
            WORLD.parent / domain / "handover_deepening/integrated/spatial.csv.gz"
        )
        assert raw.window.is_unique and raw.prefix.all()
        added = raw.neutral.lt(0) & raw.stimulated.ge(0)
        np.testing.assert_array_equal(raw.added, added)
        first, second = (int((added & raw.hop.eq(k)).sum()) for k in (1, 2))
        assert first + second == added.sum()
        counts[domain] = (len(raw), first, second)
        expected = summary.loc[
            domain,
            ["spatial_windows", "spatial_hop1_triggers", "spatial_hop2_triggers"],
        ]
        np.testing.assert_array_equal(counts[domain], expected)
    return parallel, pd.DataFrame.from_dict(
        counts, orient="index", columns=["windows", "direct", "indirect"]
    )


if __name__ == "__main__":
    rebuild()
