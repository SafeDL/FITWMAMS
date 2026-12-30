"""Frozen exiD road network and maneuver strata for CaRL."""

from normalizing_flow.exid_ind.curved_conditions import domain_run
from tools.dataset_paths import MAPPED_EXIT_WORLD

WORLD = domain_run("exiD", MAPPED_EXIT_WORLD)
TASKS = ("free_mainline", "merge", "exit", "curved_onramp")
