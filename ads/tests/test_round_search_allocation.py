import json

import numpy as np

from ads.flow_planner.rounD.search_allocation import CostBalancedRoots


def test_terminal_exploration_uses_still_safe_roots():
    population = CostBalancedRoots()
    population.register_context(0, "verified-root", 1.)
    population.register(0, "collision-proof")
    population.account("verified-root", 600, True)
    population.register_context(1, "failed-without-proof", .97)
    population.register_context(2, "safe-risky-root", .84)
    population.safe_status.add(2)
    population._exploratory_round(np.random.default_rng(20260926))
    assert set(population.current) == {0, 2}


def test_root_yield_uses_charged_physical_steps_and_survives_checkpoint():
    population = CostBalancedRoots()
    population.account("cheap", 320, True)
    population.account("slow", 1300, True)
    population.account("slow", 680, False)
    assert population.rate("cheap") > population.rate("slow")
    state = json.loads(json.dumps(population.state()))
    copy = CostBalancedRoots()
    copy.recent, copy.successes, copy.safe_status = (
        state["recent"], state["successes"], state["safe_status"]
    )
    copy.load_costs()
    assert copy.rate("cheap") == population.rate("cheap")
    assert copy.rate("slow") == population.rate("slow")
