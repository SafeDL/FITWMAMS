"""Build the native Flow Planner observation on the Lanelet2 world."""

from ads.flow_planner.rounD.gate_a_adapters import observe_native_map


def observe(world):
    value = observe_native_map(world)
    value["features"]["ego_dimensions"] = world.size[0].copy()
    return value
