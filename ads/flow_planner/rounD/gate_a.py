"""Build closed-loop rounD worlds with the frozen causal handover rule."""

from functools import lru_cache

from hierarchical_world_model.rounD.causal_response_validation import (
    CausalResponseWorld,
)
from hierarchical_world_model.rounD.fixed_interaction_evaluation import configuration
from hierarchical_world_model.rounD.followup_interaction_regression import (
    selected_roles,
)
from hierarchical_world_model.rounD.world_evaluation import assets


@lru_cache(maxsize=1)
def world_setup():
    control, thresholds, rule, _ = configuration()
    return assets(control, thresholds), rule, selected_roles()


def make_world(scene, reference, model, *, history=None):
    _, rule, all_roles = world_setup()
    return CausalResponseWorld(scene, reference, model, rule=rule, historical=history, all_roles=all_roles)
