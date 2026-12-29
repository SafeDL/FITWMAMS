"""Compare highD recorded and sampled scenario conditions before admission."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import ks_2samp, spearmanr

from process_dataset.shared.interaction_retention import straight_intrusion
from process_dataset.shared.multi_topology_evt import OPTIONS
from process_dataset.shared.safety_envelope_risk import smoothmax_axis
from tools.artifact_paths import PROJECT_ROOT, read_artifact_json

from .constraints import KNOT_TIMES_S
from .features import SLOT_NAMES, build_feature_schema, initial_states_from_c0

DATA = PROJECT_ROOT / "natural_dataset/highD/prepared/scenario_conditions"
FLOW = PROJECT_ROOT / "results/normalizing_flow/highD"
EVT = PROJECT_ROOT / "results/evt/highD"
REPORT = FLOW / "reports/tail_consistency.csv"
LANES = ("same", "left", "right")
FRONT = [SLOT_NAMES.index(f"{lane}_front") for lane in LANES]
REAR = [SLOT_NAMES.index(f"{lane}_rear") for lane in LANES]
RANGE_M = 150
NEAR_M = 20
BINS = {
    "positions": (np.arange(-7.25, 7.5, 0.5), np.arange(-RANGE_M, RANGE_M + 1, 5)),
    "leader": (np.arange(-20, 21), np.arange(0, 151, 5)),
    "pairs": (np.arange(-20, 26), np.arange(-100, 126, 5)),
}


def initial_intrusion(c0, mask, dimensions):
    """Instantaneous s(0) with the highD envelope, before temporal aggregation."""
    states = initial_states_from_c0(c0, mask)
    # Parallel-road pose has zero yaw. Inactive slots must not enter the smooth maximum.
    pose = np.insert(states[..., :4], 2, 0, axis=-1)
    scores = np.full(mask.shape, -np.inf, dtype=np.float32)
    for j, present in enumerate(mask.T):
        scores[present, j] = straight_intrusion(
            pose[present, 0],
            pose[present, j + 1],
            dimensions[present, 0].T,
            dimensions[present, j + 1].T,
        )
    return smoothmax_axis(scores, OPTIONS.pair_smooth_beta, axis=1, empty_value=0)


@dataclass(frozen=True)
class Conditions:
    mask: np.ndarray
    relative: np.ndarray
    knots: np.ndarray
    intrusion: np.ndarray

    @property
    def positions(self):
        """Lateral offset (positive left) and longitudinal offset (positive ahead)."""
        return self.relative[self.mask, 1], self.relative[self.mask, 0]

    @property
    def second_distance(self):
        """Range needed to reach at least two neighbors, including empty scenes."""
        distances = np.where(self.mask, abs(self.relative[..., 0]), np.inf)
        return np.partition(distances, 1, axis=1)[:, 1]

    @property
    def leader(self):
        j = FRONT[0]
        lead = self.relative[self.mask[:, j], j]
        return -lead[:, 2], lead[:, 0]

    @property
    def paired_lanes(self):
        return self.mask[:, FRONT] & self.mask[:, REAR]

    @property
    def pairs(self):
        """Track the two original neighbors in each lane, even if either changes lane."""
        both = self.paired_lanes
        speed = self.relative[..., 2]
        travel = self.knots[..., -2]
        closing = (speed[:, REAR] - speed[:, FRONT])[both]
        contraction = (travel[:, REAR] - travel[:, FRONT])[both]
        return closing, contraction


def _conditions(source, key):
    mask = source["slot_mask"]
    c0 = source[key]
    sizes = source["vehicle_dimensions"]
    knots = source["trajectory_constraint"]
    np.testing.assert_array_equal(
        source["trajectory_constraint_valid"], np.broadcast_to(mask[..., None], knots.shape)
    )
    assert np.isfinite(c0).all() and np.isfinite(knots[mask]).all()
    assert (sizes[:, 0] > 0).all() and (sizes[:, 1:][mask] > 0).all()
    relative = c0[:, 2:].reshape(len(mask), len(SLOT_NAMES), 4)
    return Conditions(mask, relative, knots, initial_intrusion(c0, mask, sizes))


def load_groups():
    """Keep the full natural population, its actual EVT subset and all released draws."""
    schema = read_artifact_json(DATA / "dataset_schema.json")
    assert tuple(schema["feature_names"]) == build_feature_schema().feature_names
    assert tuple(schema["long_horizon_constraint"]["knot_times_s"]) == KNOT_TIMES_S
    fit = read_artifact_json(FLOW / "reports/evaluation_summary.json")
    with np.load(DATA / "dataset.npz") as source:
        natural = _conditions(source, "features")
        tail = source["is_evt_tail"]
        threshold = read_artifact_json(EVT / "evt_model.json")["u"]
        np.testing.assert_array_equal(tail, source["event_risk"] > threshold)
        ids = pd.read_csv(EVT / "manifests/evt_tail_all.csv", usecols=["event_id"]).event_id
        np.testing.assert_array_equal(np.sort(ids), np.sort(source["segment_id"][tail]))
    observed = Conditions(
        natural.mask[tail], natural.relative[tail], natural.knots[tail], natural.intrusion[tail]
    )
    with np.load(PROJECT_ROOT / fit["generated_samples"]) as source:
        generated = _conditions(source, "c0")
    assert len(natural.mask) == schema["num_samples"] == 96_055
    assert tail.sum() == fit["final_fit_events"] == fit["target_events"] == len(generated.mask)
    return natural, observed, generated


def bin_masses(group, feature):
    """Fraction per cell and in each longitudinal overflow bin, using the full denominator."""
    x, y = getattr(group, feature)
    x_edges, y_edges = BINS[feature]
    counts = np.histogram2d(x, y, bins=(x_edges, y_edges))[0]
    assert np.all((x >= x_edges[0]) & (x <= x_edges[-1]))
    outside = np.array([(y < y_edges[0]).sum(), (y > y_edges[-1]).sum()])
    assert counts.sum() + outside.sum() == len(x)
    assert feature == "positions" or not outside.any()
    return counts.T / len(x), outside / len(x)


def spatial_density(group):
    """Percent per square metre, with a common 0.25 m lateral and 2.5 m longitudinal kernel."""
    lateral, longitudinal = group.positions
    x, y = BINS["positions"]
    # Ten grid cells per raw bin, with the same half-bin bandwidth in each dimension.
    xs = np.linspace(x[0], x[-1], 10 * (len(x) - 1) + 1)
    ys = np.linspace(y[0], y[-1], 10 * (len(y) - 1) + 1)
    area = (xs[1] - xs[0]) * (ys[1] - ys[0])
    counts = np.histogram2d(lateral, longitudinal, (xs, ys))[0]
    density = gaussian_filter(counts.T, sigma=5, mode="reflect") * (100 / len(lateral) / area)
    _, outside = bin_masses(group, "positions")
    np.testing.assert_allclose(density.sum() * area / 100 + outside.sum(), 1)
    return density


def _mass_vector(group, feature):
    cells, outside = bin_masses(group, feature)
    return np.r_[cells.ravel(), outside]


def statistics(groups):
    """Descriptive distances to the fitted tail, without treating nested samples as independent."""
    real = groups[1]
    reference = {key: _mass_vector(real, key) for key in BINS}
    rows = []
    for name, group in zip(("natural", "recorded_tail", "generated"), groups, strict=True):
        mask = group.mask
        near = group.second_distance <= NEAR_M
        beyond = mask & (abs(group.relative[..., 0]) > RANGE_M)
        row = {
            "source": name,
            "scenes": len(mask),
            "neighbors": mask.sum(),
            "neighbors_behind_150m": (group.positions[1] < -RANGE_M).sum(),
            "neighbors_ahead_150m": (group.positions[1] > RANGE_M).sum(),
            "scenes_beyond_150m": beyond.any(axis=1).sum(),
            "scenes_ge2_within_20m": near.sum(),
            "fraction_ge2_within_20m": near.mean(),
            "scenes_positive_s0": (group.intrusion > 0).sum(),
            "scenes_with_pairs": group.paired_lanes.any(axis=1).sum(),
            "s0_ks_to_tail": ks_2samp(group.intrusion, real.intrusion).statistic,
        }
        for count, n in enumerate(np.bincount(mask.sum(axis=1), minlength=7)):
            row[f"scenes_{count}_neighbors"] = n
        for feature in BINS:
            diff = _mass_vector(group, feature) - reference[feature]
            row[f"{feature}_tv_to_tail"] = np.abs(diff).sum() / 2
        for feature in ("leader", "pairs"):
            speed, distance = getattr(group, feature)
            row[f"{feature}_n"] = len(distance)
            row[f"{feature}_spearman"] = spearmanr(speed, distance).statistic
        for key, values in (
            ("s0", group.intrusion),
            ("leader_separation_m", group.leader[1]),
            ("pair_contraction_m", group.pairs[1]),
        ):
            for percentile in (5, 50, 95):
                row[f"{key}_p{percentile}"] = np.percentile(values, percentile)
        rows.append(row)
    return pd.DataFrame(rows)
