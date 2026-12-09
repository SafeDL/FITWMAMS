"""Nominal qualification uses the physical script and swept body geometry."""

import numpy as np

from hierarchical_world_model.src.evaluation.opportunities import (
    critical_lane_neighbors,
    corridor_clearance,
    integrate_prescribed_ego,
    scripted_controls,
    swept_body_clearance,
)


def test_prescribed_ego_geometry_can_add_a_different_nearest_neighbor():
    source = np.zeros((2, 4, 6), np.float32)
    source[:, :, 0] = [0, -20, 10, 40]
    source[:, :, 1] = [0, 0, 3.6, 3.6]
    valid = np.ones((2, 4), bool)
    ids = np.array([100, 101, 102, 103])
    old = critical_lane_neighbors(source, valid, ids, [0, 3.6], (0, 1))
    prescribed = source.copy()
    prescribed[:, 0, :2] = [20, 3.6]
    new = critical_lane_neighbors(prescribed, valid, ids, [0, 3.6], (0, 1))
    assert 103 not in old
    assert 103 in new


def test_nominal_integration_is_acceleration_aware_and_physically_limited():
    s = np.array([0.0, 0.0, 20.0, 0.0, 0.0, 0.0], np.float32)
    u = np.tile([100.0, 0.0], (25, 1)).astype(np.float32)
    result = integrate_prescribed_ego(s, u, np.array([4.8, 1.8]))
    np.testing.assert_allclose(result[-1, :4], [22.0, 0.0, 24.0, 0.0], atol=1e-5)


def test_script_prefix_is_identical_and_release_is_a_real_lateral_motion():
    log = np.zeros((150, 6), np.float32)
    log[:, 0] = np.arange(150) * 0.8
    log[:, 2] = 20
    natural = scripted_controls(log, "null")
    changed = scripted_controls(log, "corridor_release", source_y=0.0, target_y=3.6)
    np.testing.assert_array_equal(changed[:25], natural[:25])
    actual = integrate_prescribed_ego(log[0], changed, np.array([4.8, 1.8]))
    assert 3.4 < actual[-1, 1] < 3.8
    follower = log.copy()
    follower[:, 0] -= 30
    clear, _ = corridor_clearance(
        follower, actual, np.array([4.8, 1.8]), np.array([4.8, 1.8])
    )
    assert clear[25] < 0 and clear[-1] > 0


def test_swept_check_catches_between_endpoint_collision():
    ego = np.array([[0, 0, 20, 0, 0, 0], [0, 0, 20, 0, 0, 0]], float)
    other = np.array([[[-10, 0, 20, 0, 0, 0]], [[10, 0, 20, 0, 0, 0]]], float)
    gap, _ = swept_body_clearance(
        ego, other, np.ones((2, 1), bool), np.array([4.0, 2.0]), np.array([[4.0, 2.0]])
    )
    assert gap < 0


def test_equal_velocity_gap_and_validity_do_not_get_zero_padding_actors():
    ego = np.array([[0, 0, 20, 0, 0, 0], [0.8, 0, 20, 0, 0, 0]], float)
    other = np.array(
        [
            [[20, 0, 20, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            [[20.8, 0, 20, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
        ],
        float,
    )
    valid = np.array([[True, False], [True, False]])
    gap, _ = swept_body_clearance(
        ego, other, valid, np.array([4.0, 2.0]), np.array([[4.0, 2.0], [4.0, 2.0]])
    )
    assert abs(gap - 16.0) < 1e-10
