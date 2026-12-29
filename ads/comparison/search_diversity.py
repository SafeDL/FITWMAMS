"""Describe distinct failures in the same single-run cohorts as Table VII."""

import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from ads.comparison.closed_loop_figures import BANDS, GROUPS
from ads.comparison.highD.search_efficiency import BUDGET, HIGH, HZ, METHODS, SUMMARY
from process_dataset.shared.recording_split import SEED, sha256

CSV = SUMMARY.with_name("search_diversity.csv")
SITES = SUMMARY.with_name("search_diversity_sites.csv")
SITE_DOMAINS = ("exiD", "inD")
INTERACTIONS = (
    "uninteractive_offroad",
    "single_hop_counterfactual",
    "social_game",
    "cascade_two_hop",
)
CELLS = [(name, band) for name in INTERACTIONS for band in BANDS]
MODES = ["collision_only", "offroad_only", "both"]
X = np.linspace(-10, 10, 401)
Y = np.linspace(-150, 150, 601)
AREA = (X[1] - X[0]) * (Y[1] - Y[0])


def summary():
    data = pd.read_csv(SUMMARY).set_index(["group", "method"], verify_integrity=True)
    order = pd.MultiIndex.from_product([GROUPS, METHODS], names=data.index.names)
    assert set(data.index) == set(order)
    assert data.physical_steps.eq(BUDGET).all() and data.run.eq(0).all()
    assert data.overlap.eq(0).all()
    return data.loc[order]


def checked(path, receipt, name):
    file = path / name
    if sha256(file) != receipt[name]:
        raise ValueError(f"Changed search evidence: {file}")
    return file


def cases(group, method, row):
    folder = (
        "supply/discovery/0"
        if row.source_stage == "supply"
        else (f"discovery/{row.source_stage}/0/{method}")
    )
    path = HIGH.parent / row.domain / row.planner / "closed_loop" / folder
    receipt = json.loads((path / "receipt.json").read_text())
    spec = json.loads(checked(path, receipt, "protocol.json").read_text())
    assert spec["domain"] == row.domain and spec["planner"] == row.planner
    assert spec["master"] == SEED and spec["stream"] == row.stream
    assert spec["world"] == "M2-Final" and spec["frequency_hz"] == HZ
    assert spec["limit"] == BUDGET and spec["run"] == 0 and spec["method"] == method
    data = pd.read_csv(checked(path, receipt, "attempts.csv.gz"), low_memory=False)
    assert data.physical_steps.sum() == BUDGET
    distinct = data[data.F].sort_values("f_at").drop_duplicates("outcome_sha256")
    assert len(distinct) == row.F and distinct.Q.sum() == row.Q
    assert set(distinct.attempt) == set(data.loc[data.new_failure, "attempt"])
    assert distinct.world_valid_prefix.all() and distinct.outcome_sha256.notna().all()
    seeds = distinct.root_id.value_counts()
    assert len(seeds) == row.unique_roots and seeds.sum() == row.F
    np.testing.assert_allclose(seeds.max() / row.F, row.max_single_root_share)
    assert (
        distinct.groupby(["causal_class", "risk_band"]).ngroups == row.covered_cells_12
    )
    assert spec.get("group", spec["domain"]) == group
    return distinct, path, receipt, spec["weight"]


def partition(distinct):
    collision, road = (distinct[key].astype(bool) for key in ("collision", "offroad"))
    assert (collision | road).all()
    counts = (
        distinct.assign(
            collision_only=collision & ~road,
            offroad_only=road & ~collision,
            both=road & collision,
            extrapolated=distinct.risk_band_raw.eq("extrapolation"),
            beyond_support=distinct.risk_band_raw.eq("OOS"),
        )
        .groupby(["causal_class", "risk_band"])[
            [*MODES, "extrapolated", "beyond_support"]
        ]
        .sum()
    )
    result = counts.reindex(CELLS, fill_value=0)
    assert result[MODES].to_numpy().sum() == len(distinct)
    return result.reset_index()


def trajectory_mass(paths):
    """One vote per failure, divided equally across neighbors and 31 phases."""
    weights = []
    for points in paths:
        assert (
            points.shape[0] == 31 and points.shape[2] == 2 and np.isfinite(points).all()
        )
        size = points.shape[0] * points.shape[1]
        if size:
            weights.append(np.full(size, 1 / (len(paths) * size)))
    flat = np.concatenate([p.reshape(-1, 2) for p in paths])
    if not len(flat):
        return np.zeros((len(Y) - 1, len(X) - 1)), 0.0
    weights = np.concatenate(weights)
    hist = np.histogram2d(flat[:, 0], flat[:, 1], bins=(Y, X), weights=weights)[0]
    return hist, weights.sum() - hist.sum()


def density(hist):
    # Match the 0.25 m lateral and 2.5 m longitudinal kernel in the highD front end.
    smoothed = gaussian_filter(hist, sigma=5, mode="reflect") * 100 / AREA
    np.testing.assert_allclose(smoothed.sum() * AREA / 100, hist.sum(), atol=1e-12)
    return smoothed


def path_set(key, row):
    distinct, path, receipt, _ = cases(*key, row)
    return _measure_paths(row, distinct, path, receipt)


def _measure_paths(row, distinct, path, receipt):
    """Preserve the archive order and the exact window used by Table VII."""
    from ads.failure_search.submodular_coverage import RADII, SubmodularCoverage

    cov = SubmodularCoverage()
    paths, neighbors = {}, []
    representatives = set()
    for record in distinct.sort_values("attempt").itertuples():
        file = checked(path, receipt, f"traces/{record.attempt:06d}.pkl.gz")
        trace = pd.read_pickle(file)
        shape = trace["shape"]
        cov.add(record.root_id, (record.risk_band, record.causal_class), shape)
        count = cov.summary()["per_radius_counts"][1.0]
        if count > len(representatives):
            representatives.add(record.attempt)
        assert count == len(representatives)
        xy = trace["student"]["states"][:, 0, :2].astype(float)
        end = round(shape["duration_s"] * HZ)
        assert end == len(xy) - 1 - int(row.domain == "rounD" or record.collision)
        np.testing.assert_allclose(xy[end] - xy[0], shape["ego"][-1])
        paths[record.attempt] = xy[: end + 1]
        if row.domain == "highD":
            geometry = trace["entry"].event.geometry
            assert geometry.lateral_bounds == (-6.0, 6.0)
            np.testing.assert_array_equal(geometry.lane_widths, [4, 4, 4])
            np.testing.assert_array_equal(xy[0], [0, 0])
            neighbors.append(shape["npc"])
        elif row.domain == "rounD":
            assert record.topology == 0
        else:
            assert row.domain in SITE_DOMAINS
            meta, layout = trace["entry"][:2]
            assert meta["instance_id"] == record.instance_id
            assert meta["site_id"] == record.site_id
            assert layout["topology"] == record.topology
    for radius in RADII:
        assert cov.summary()["per_radius_counts"][radius] == row[f"covered_{radius:g}m"]
    field = None
    if neighbors:
        assert all(p.shape[1] > 0 for p in neighbors)
        hist, outside = trajectory_mass(neighbors)
        np.testing.assert_allclose(hist.sum() + outside, 1)
        field = density(hist)
    return paths, representatives, field


def site_data(rows):
    """Compute representatives on the full run before separating the native maps."""
    from normalizing_flow.exid_ind.curved_conditions import Observations
    from tools.dataset_paths import world_directory

    counts, panels = [], {}
    for domain in SITE_DOMAINS:
        strata = Observations(domain, world_directory(domain)).strata
        weight = None
        for method in METHODS:
            row = rows.loc[(domain, method)]
            data, path, receipt, frozen = cases(domain, method, row)
            if weight is None:
                weight = frozen
            assert frozen == weight
            assert data.groupby("root_id").topology.nunique().eq(1).all()
            paths, reps, _ = _measure_paths(row, data, path, receipt)
            assert set(data.topology) == set(range(len(strata)))
            for topology, site in enumerate(strata):
                subset = data[data.topology.eq(topology)]
                assert subset.site_id.eq(site["site"]).all()
                tracks = {i: paths[i] for i in subset.attempt}
                retained = reps.intersection(tracks)
                panels[domain, topology, method] = tracks, retained
                counts.append(
                    {
                        "domain": domain,
                        "planner": row.planner,
                        "method": method,
                        "topology": topology,
                        "site_id": site["site"],
                        "variant": site["variant"],
                        "F": len(tracks),
                        "covered_1m": len(retained),
                        "single_frame": sum(len(t) == 1 for t in tracks.values()),
                    }
                )
    table = pd.DataFrame(counts)
    sums = table.groupby(["domain", "method"])[["F", "covered_1m"]].sum()
    np.testing.assert_array_equal(sums, rows.loc[sums.index, sums.columns])
    return table, panels


def example(representatives):
    """C1's collision, the first similar trajectory and the first new representative."""
    import shapely

    from ads.comparison.highD import search_lineage as lineage
    from ads.failure_search.trajectory_diversity import distance
    from hierarchical_world_model.comparison.cascade_response import boxes

    data = lineage.attempts()
    first = lineage.first_collision(data)[0][-1]
    anchor = data.loc[first]
    same = data[
        data.new_failure
        & data.root_id.eq(anchor.root_id)
        & data.risk_band.eq(anchor.risk_band)
        & data.causal_class.eq(anchor.causal_class)
    ]
    assert same.index[0] == first and first in representatives
    repeated = same.index[~same.index.isin(representatives)][0]
    novel = same.index[same.index.isin(representatives)][1]
    assert first < repeated < novel
    cases = {}
    for idx in (first, repeated, novel):
        record = same.loc[idx]
        assert record.collision and not record.offroad
        trace = pd.read_pickle(lineage.verified(f"traces/{idx:06d}.pkl.gz"))
        assert trace["outcome_sha256"] == record.outcome_sha256
        event = trace["entry"].event
        dims = event.vehicle_dimensions[event.valid].astype(float)
        states = trace["student"]["states"][:, event.valid].astype(float)
        assert len(states) == record.ads_steps + 1
        yaw = np.arctan2(states[:, :, 3], states[:, :, 2])
        pose = np.dstack((states[:, :, :2], yaw))
        bodies = boxes(pose[-1], dims)
        (peer,) = np.flatnonzero(shapely.distance(bodies[0], bodies[1:]) < 1e-5) + 1
        point = shapely.shortest_line(bodies[0], bodies[peer]).coords[0]
        if idx == first:
            reference = trace["shape"]
        gap = distance(reference, trace["shape"])
        assert (idx == novel) == (gap > 1.0)
        cases[idx] = {
            "pose": pose,
            "dims": dims,
            "peer": peer,
            "point": np.asarray(point),
            "separation": gap,
            "time": record.ads_steps / HZ,
        }
    return cases


def validate(cells, rows):
    assert cells.index.droplevel([2, 3]).unique().equals(rows.index)
    assert len(cells) == len(rows) * len(CELLS)
    assert cells[[*MODES, "extrapolated", "beyond_support"]].ge(0).all().all()
    for key, cases in cells.groupby(level=[0, 1], sort=False):
        row = rows.loc[key]
        block = cases.droplevel([0, 1])
        assert block.index.tolist() == CELLS
        n = block[MODES].sum(axis=1)
        assert n.sum() == row.F and n.gt(0).sum() == row.covered_cells_12
        assert (block.extrapolated + block.beyond_support).le(n).all()
        assert (
            (block.extrapolated + block.beyond_support)[
                block.index.get_level_values("risk_band") != "B3"
            ]
            .eq(0)
            .all()
        )


def read():
    rows = summary()
    cells = pd.read_csv(CSV, index_col=["group", "method", "causal_class", "risk_band"])
    validate(cells, rows)
    modes = cells[MODES].groupby(level=[0, 1], sort=False).sum()
    shares = cells[MODES].sum(axis=1).to_numpy().reshape(len(rows), len(CELLS))
    return rows, modes, shares * 100 / rows.F.to_numpy()[:, None]


def rebuild():
    rows = summary()
    weights, parts = {}, []
    for (group, method), row in rows.iterrows():
        distinct, _, _, weight = cases(group, method, row)
        assert weights.setdefault(group, weight) == weight
        parts.append(partition(distinct).assign(group=group, method=method))
    data = pd.concat(parts, ignore_index=True).set_index(
        ["group", "method", "causal_class", "risk_band"]
    )
    validate(data, rows)
    sites, _ = site_data(rows)
    data.to_csv(CSV)
    sites.to_csv(SITES, index=False)
    print(CSV, SITES, sep="\n")


if __name__ == "__main__":
    rebuild()
