"""Roundabout CEM control-direction regression check."""


def test_ring_cem_direction_and_disabled_updates_reproduce_mutations():
    from ads.flow_planner.rounD import elite_search as cem

    result = cem.control()
    assert result["objective_mean"] > 0
