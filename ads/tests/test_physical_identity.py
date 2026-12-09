"""Naming/padding and signed zeros do not create additional physical failures."""

from dataclasses import replace

import numpy as np

from ads.common.physical_identity import near_physical_hash, physical_hash


def trace(instance):
    s = np.tile(instance.event.initial_states, (20, 1, 1))
    s[:, :, :2] += np.arange(20)[:, None, None] * 0.04 * s[:, :, 2:4]
    return s, np.zeros((19, 2), np.float32)


def test_actor_slot_permutation_and_padding_do_not_multiply_failures(instance):
    s, u = trace(instance)
    permutation = np.array([0, 2, 1, 3, 4, 5, 6])
    renamed = replace(
        instance,
        event=replace(
            instance.event,
            valid=instance.event.valid[permutation],
            vehicle_dimensions=instance.event.vehicle_dimensions[permutation],
        ),
    )
    assert physical_hash(instance, s, u) == physical_hash(renamed, s[:, permutation], u)
    s[:, ~instance.event.valid] = 999
    assert physical_hash(instance, s, u) == physical_hash(renamed, s[:, permutation], u)


def test_signed_zero_is_the_same_physical_action(instance):
    s, u = trace(instance)
    assert physical_hash(instance, s, u) == physical_hash(instance, s, -u)


def test_actual_vehicle_shape_and_motion_remain_part_of_identity(instance):
    s, u = trace(instance)
    changed = s.copy()
    changed[5, 1, 0] += 0.1
    assert physical_hash(instance, s, u) != physical_hash(instance, changed, u)
    dims = instance.event.vehicle_dimensions.copy()
    dims[1, 0] += 0.2
    other = replace(instance, event=replace(instance.event, vehicle_dimensions=dims))
    assert physical_hash(instance, s, u) != physical_hash(other, s, u)


def test_near_sensitivity_is_translation_invariant_and_preserves_motion(instance):
    s, u = trace(instance)
    moved = s.copy()
    moved[:, :, :2] += np.array([128, -16])
    assert near_physical_hash(instance, s, u) == near_physical_hash(instance, moved, u)
    moved[:, 1, 0] += 3
    assert near_physical_hash(instance, s, u) != near_physical_hash(instance, moved, u)
