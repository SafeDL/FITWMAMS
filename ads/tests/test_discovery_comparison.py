"""Generated traffic metrics preserve source meaning and active participants."""


def test_generated_distribution_uses_displacements_and_ignores_inactive_slots(
    instance, tmp_path
):
    from dataclasses import replace

    import numpy as np

    from ads.comparison.highD.generated_distribution import accepted_conditions

    metadata = {**instance.source_metadata, "road_projection_delta": [0.0] * 26}
    value = replace(instance, purpose="development", source_metadata=metadata)
    path = tmp_path / "input.npz"
    value.save(path)
    sample, report, motion = accepted_conditions([path], instance.assets)
    assert report["c0_roundtrip_max_absolute_error"] < 1e-5
    np.testing.assert_allclose(sample.c0[0, :2], [20, 0])
    np.testing.assert_allclose(sample.c0[0, 4:6], [-1, 0])
    np.testing.assert_allclose(
        sample.trajectory_constraint[0, 0, ::2],
        np.array([2.0, 4.0, 5.96]) * 19,
        atol=1e-5,
    )
    assert not sample.trajectory_constraint[0, 1:].any()
    assert not sample.trajectory_constraint_valid[0, 1:].any()
    np.testing.assert_allclose(motion[0, 0, 0], 19, atol=1e-4)
    assert not motion[0, 1:].any()


def test_accepted_knot_metrics_keep_unequal_source_and_generated_populations():
    import numpy as np

    from normalizing_flow.src.scenario import ScenarioBatch
    from ads.comparison.highD.generated_distribution import accepted_knot_metrics

    real = np.broadcast_to(np.arange(8)[:, None, None], (8, 6, 6)).copy()
    generated = np.broadcast_to(np.arange(10)[:, None, None], (10, 6, 6)).copy()
    arrays = {
        "trajectory_constraint": real,
        "trajectory_constraint_valid": np.ones_like(real, bool),
    }
    sample = ScenarioBatch(
        c0=np.zeros((10, 26)),
        slot_mask=np.ones((10, 6), bool),
        trajectory_constraint=generated,
        trajectory_constraint_valid=np.ones_like(generated, bool),
        vehicle_dimensions=np.ones((10, 7, 2)),
    )
    metrics = accepted_knot_metrics(arrays, np.arange(8), sample)
    assert len(metrics["per_feature"]) == 36
    np.testing.assert_allclose(metrics["mean_ks"], 0.2)
    np.testing.assert_allclose(metrics["mean_wasserstein"], 1.0)


def test_dense_motion_summaries_match_constant_velocity_and_ignore_padding():
    import numpy as np

    from ads.comparison.highD.generated_distribution import dense_motion_features

    origin = np.zeros((1, 6, 2))
    time = np.arange(1, 150)[None, :, None] * 0.04
    positions = np.zeros((1, 149, 6, 2))
    positions[..., 0] = time * 20
    positions[..., 1] = time
    active = np.zeros((1, 6), bool)
    active[0, 0] = True
    features = dense_motion_features(origin, positions, active, window=21)
    np.testing.assert_allclose(
        features[0, 0], [np.sqrt(401), 0, 0, 0, 5.96, 5.96], atol=1e-4
    )
    assert not features[0, 1:].any()


def test_source_motion_maps_flow_rows_to_the_matching_canonical_sequences():
    from types import SimpleNamespace

    import numpy as np

    from ads.comparison.highD.generated_distribution import source_motion

    states = np.zeros((2, 174, 7, 6), np.float32)
    valid = np.zeros((2, 174, 7), bool)
    for sequence, speed in enumerate((10, 20)):
        states[sequence, 24:, 1, 0] = np.arange(150) * 0.04 * speed
        states[sequence, 24:, 1, 2] = speed
        valid[sequence, 24:, 1] = True
    bundle = SimpleNamespace(
        arrays={
            "agent_states": states,
            "agent_valid": valid,
            "sequence_id": np.array(["flow1", "flow0"]),
        },
        flow_row_for_sequence=np.array([1, 0]),
        flow_arrays={
            "slot_mask": np.array([[True, False, False, False, False, False]] * 2)
        },
    )
    filtered, raw, active, digest = source_motion(bundle, np.array([0, 1]), window=21)
    np.testing.assert_allclose(filtered[:, 0, 0], [20, 10], atol=1e-4)
    np.testing.assert_allclose(raw[:, 0, 0], [20, 10], atol=1e-4)
    assert active[:, 0].all() and not active[:, 1:].any()
    assert len(digest) == 64
