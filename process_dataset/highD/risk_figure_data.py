"""Read existing risk-construction evidence and inspect image-renderer text."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.text import Text

from process_dataset.shared.risk_construction import RESULTS, write_json

ROOT = Path(__file__).resolve().parents[2]


def text_qa(fig):
    """Inspect the actual PNG renderer's text extents without creating a PDF."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside_ticks = set()
    for axis in fig.axes:
        coordinates = [axis.xaxis, axis.yaxis]
        if hasattr(axis, "zaxis"):
            coordinates.append(axis.zaxis)
        for coordinate in coordinates:
            low, high = sorted(coordinate.get_view_interval())
            for tick in [*coordinate.get_major_ticks(), *coordinate.get_minor_ticks()]:
                if not low <= tick.get_loc() <= high:
                    outside_ticks.update((id(tick.label1), id(tick.label2)))
    texts = []
    for item in fig.findobj(Text):
        if (
            id(item) in outside_ticks
            or not item.get_visible()
            or not item.get_text().strip()
        ):
            continue
        box = item.get_window_extent(renderer)
        if box.width and box.height:
            texts.append((item.get_text(), box, item.get_fontsize()))
    clipped = [
        text
        for text, box, _ in texts
        if box.x0 < 0
        or box.y0 < 0
        or box.x1 > fig.bbox.width
        or box.y1 > fig.bbox.height
    ]
    overlaps = []
    for i, (left, a, _) in enumerate(texts):
        for right, b, _ in texts[i + 1 :]:
            width = min(a.x1, b.x1) - max(a.x0, b.x0)
            height = min(a.y1, b.y1) - max(a.y0, b.y0)
            if width > 1 and height > 1:
                overlaps.append([left, right])
    report = {
        "backend": "Matplotlib Agg",
        "export": "PNG only, per user instruction",
        "pdf_generated": False,
        "minimum_text_size_pt": min(size for _, _, size in texts),
        "clipped_text": clipped,
        "text_overlap_candidates": overlaps,
    }
    if clipped or report["minimum_text_size_pt"] < 5:
        raise ValueError(f"Figure text fails the image export contract: {report}")
    return report


def reference_pca(real, generated, real_valid, generated_valid, *, name):
    """Fit one masked, standardized reference projection and retain every row.

    Absent actors have no physical measurement. Mean imputation after consulting
    the validity mask gives a zero standardized coordinate, rather than treating
    the dataset's physical zero placeholders as observed states.
    """
    from sklearn.decomposition import PCA

    real, generated = (np.asarray(x, dtype=np.float64) for x in (real, generated))
    real_valid, generated_valid = (
        np.asarray(x, dtype=bool) for x in (real_valid, generated_valid)
    )
    if (
        real.ndim != 2
        or generated.ndim != 2
        or real.shape[1] != generated.shape[1]
        or real.shape != real_valid.shape
        or generated.shape != generated_valid.shape
    ):
        raise ValueError("PCA features and validity masks must have matching widths")
    if not all(
        np.isfinite(x[m]).all()
        for x, m in [(real, real_valid), (generated, generated_valid)]
    ):
        raise ValueError("PCA received non-finite observed conditions")
    counts = real_valid.sum(axis=0)
    if np.any(counts < 2):
        raise ValueError("Every reference PCA feature needs at least two observations")
    mean = np.where(real_valid, real, 0).sum(axis=0) / counts
    scale = np.sqrt(np.where(real_valid, (real - mean) ** 2, 0).sum(axis=0) / counts)
    if np.any(scale < 1e-10):
        raise ValueError("Constant PCA features need an explicit scientific rule")
    standardized = [
        np.where(valid, (values - mean) / scale, 0)
        for values, valid in [(real, real_valid), (generated, generated_valid)]
    ]
    model = PCA(n_components=3, svd_solver="full", whiten=False).fit(standardized[0])
    scores = [model.transform(x) for x in standardized]
    np.savez_compressed(
        RESULTS / f"{name}_pca.npz",
        real_scores=scores[0],
        generated_scores=scores[1],
        feature_mean=mean,
        feature_scale=scale,
        pca_center=model.mean_,
        components=model.components_,
        explained_variance_ratio=model.explained_variance_ratio_,
    )
    pd.concat(
        [
            pd.DataFrame(points, columns=["PC1", "PC2", "PC3"]).assign(
                population=population, population_row=np.arange(len(points))
            )
            for points, population in zip(scores, ["highD_tail", "joint_prior"])
        ],
        ignore_index=True,
    ).to_csv(RESULTS / f"{name}_pca.csv", index=False)
    metadata = {
        "feature_count": real.shape[1],
        "real_n": len(real),
        "generated_n": len(generated),
        "reference_valid_counts": counts.tolist(),
        "generated_valid_counts": generated_valid.sum(axis=0).tolist(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "retained_variance_ratio": float(model.explained_variance_ratio_.sum()),
        "real_projected_sd": scores[0].std(axis=0).tolist(),
        "generated_projected_sd": scores[1].std(axis=0).tolist(),
        "generated_to_real_projected_sd_ratio": (
            scores[1].std(axis=0) / scores[0].std(axis=0)
        ).tolist(),
        "fit_population": "All 2964 observed highD tail conditions only",
        "preprocessing": "Per-feature mean and population SD from valid real entries only; absent entries replaced by that real mean before the shared projection",
        "projection": "One full-SVD PCA per feature block; both populations share reference centering, scaling and axes; no whitening",
        "excluded_rows": 0,
        "excluded_features": 0,
        "population_row_definition": "Observed rows follow source dataset is_evt_tail==True in original order; generated rows follow the released sample file in original order",
        "scope": "Descriptive low-dimensional target-fit comparison, not complete distribution equality or diffusion-plan validation",
        "source_data": f"{name}_pca.csv",
        "projection_parameters": f"{name}_pca.npz",
    }
    return scores, metadata


def prior_evidence():
    audit = json.loads(
        (
            ROOT / "results/ads/highD/validation/whole_traffic.json"
        ).read_text()
    )
    projection = json.loads(
        (
            ROOT
            / "results/ads/highD/validation/road_geometry/road_projection.json"
        ).read_text()
    )["flow"]
    fit = json.loads(
        (ROOT / "results/normalizing_flow/highD/reports/evaluation_summary.json").read_text()
    )
    segments = pd.read_csv(
        ROOT / "results/evt/highD/natural_segments.csv",
        usecols=["event_risk", "peak_instant_risk"],
    )
    production = json.loads((ROOT / "results/evt/highD/evt_summary.json").read_text())
    count = production["num_tail_segments"]
    risk_top = np.argsort(segments.event_risk.to_numpy(), kind="stable")[-count:]
    peak_top = np.argsort(segments.peak_instant_risk.to_numpy(), kind="stable")[-count:]
    tail_rows = np.flatnonzero(segments.event_risk.to_numpy() > production["u"])
    evidence = {
        "fixed_released_prior_samples": {
            "attempted": projection["attempted_scenes"],
            "valid_after_projection": projection["returned_scenes"],
            "invalid_returned": projection["invalid_returned"],
            "rejected": projection["rejected_unrepresentable"],
            "valid_return_fraction_per_attempt": projection["returned_scenes"]
            / projection["attempted_scenes"],
            "scope": "Deterministic initial-state repair audit of released draws; not a new generation experiment",
        },
        "fit": {
            "target_tail_events": fit["target_events"],
            "c0_mean_ks": fit["distribution"]["c0"]["mean_ks"],
            "knot_mean_ks": fit["distribution"]["k"]["mean_ks"],
            "scope": "Goodness of fit to the all-tail training population, not recording holdout",
        },
        "released_population_ranking_audit": {
            "events": len(segments),
            "selected_events": count,
            "POT_tail_equals_same_risk_top_k": set(tail_rows) == set(risk_top),
            "peak_and_exposure_top_k_intersection": len(set(peak_top) & set(risk_top)),
            "peak_and_exposure_replaced_events": len(set(risk_top) - set(peak_top)),
        },
        "qualified_generation": audit["qualified_generation"],
        "source_files": [
            "results/ads/highD/validation/whole_traffic.json",
            "results/ads/highD/validation/road_geometry/road_projection.json",
            "results/normalizing_flow/highD/reports/evaluation_summary.json",
            "results/evt/highD/evt_summary.json",
            "results/evt/highD/natural_segments.csv",
        ],
    }
    write_json(RESULTS / "joint_prior_evidence.json", evidence)
    return evidence

