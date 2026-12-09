"""Initial defects are measured before any ADS action and remain in the cohort."""

from hierarchical_world_model.src.scene_geometry import initial_state_geometry


def initial_safety(event):
    """Return ego overlap/offroad and NPC overlap/offroad before any action."""
    return tuple(
        bool(value)
        for value in initial_state_geometry(
            event.initial_states, event.valid, event.vehicle_dimensions, event.geometry
        )
    )
