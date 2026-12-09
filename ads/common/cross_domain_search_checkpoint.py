"""Preserve the inherited root cost allocator across search checkpoints."""

from collections import defaultdict, deque
import copyreg

from ads.flow_planner.rounD.search_allocation import CostBalancedRoots


def empty_cost_window():
    return deque(maxlen=12)


def restore_cost_balancer(state):
    pool = CostBalancedRoots()
    pool.__dict__.update(state)
    pool.recent = defaultdict(empty_cost_window, pool.recent)
    return pool


def reduce_cost_balancer(pool):
    state = {**vars(pool), "recent": dict(pool.recent)}
    return restore_cost_balancer, (state,)


def register_cost_balancer():
    copyreg.pickle(CostBalancedRoots, reduce_cost_balancer)
