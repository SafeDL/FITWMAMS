import numpy as np

from hierarchical_world_model.highD.evaluate_contextual_traffic_response import (
    constructed_source, first_contact, sustained, contact_geometry, LAYOUTS,
)


def test_source_topologies_and_information_prefix():
    for layout in LAYOUTS:
        for gap in (12, 24, 36):
            s = constructed_source(layout, gap)
            active = s["agent_valid"][24]
            assert active.sum() == (3 if layout.endswith("both") else 2)
            assert np.array_equal(s["agent_valid"], np.broadcast_to(active, (174, 7)))
            assert np.all(s["reference_positions"][:, ~active[1:]] == 0)
            assert np.all(s["agent_states"][:25, 1, 1] == 0)
            assert np.all(s["controls"][:25] == 0)
            if layout.startswith("lane_change"):
                assert abs(s["reference_positions"][-1, 0, 1] - 3.6) < 1e-6
            if layout == "lane_change_rear":
                assert s["agent_states"][24, 0, 0] < 0


def test_response_requires_three_precontact_actions():
    mask = np.zeros(40, bool)
    mask[25:27] = True
    assert sustained(mask) is None
    mask[27] = True
    assert sustained(mask) == 25
    # Censor a contact-producing third action: it must not count as response.
    assert sustained(mask[:27]) is None
    trace = {"crashed": np.zeros((40, 7), bool), "pairs": np.zeros((40, 7, 7), bool)}
    assert first_contact(trace) == 40
    trace["crashed"][27, [0, 1]] = True
    assert first_contact(trace) == 27


def test_backend_contact_without_overlap_has_explicit_basis():
    trace = {"crashed": np.zeros((2, 7), bool), "pairs": np.zeros((2, 7, 7), bool),
             "states": np.zeros((2, 7, 6))}
    trace["states"][:, :, 2] = 20
    trace["states"][0, 1, 0] = -5
    trace["crashed"][0, [0, 1]] = True
    r = contact_geometry(trace, np.array([True, True, False, False, False, False, False]))
    assert r["first_contact_class"] == "ego_rear"
    assert r["contact_pair_basis"] == "two_backend_crash_flags"
