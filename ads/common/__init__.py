"""Complete generated instances and causal execution shared by tested ADS."""

from tools.dataset_paths import MAPPED_EXIT_WORLD, NATIVE_TRACKER_REPAIR


def policy_directory(world_run):
    return world_run.parent / (NATIVE_TRACKER_REPAIR if world_run.name == MAPPED_EXIT_WORLD else "policy_repair")
