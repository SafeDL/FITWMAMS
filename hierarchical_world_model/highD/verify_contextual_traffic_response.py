"""Read-only post-execution checks for the contextual traffic evidence."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hierarchical_world_model.highD.evaluate_contextual_traffic_response import (
    OUT,
    load,
    paired_metrics,
)
from hierarchical_world_model.src.evaluation.frozen_assets import (
    verify_frozen_assets,
    verify_source_archive,
)
from hierarchical_world_model.src.evaluation.response.data import sha


def main():
    expected = json.loads((OUT / "execution_identity.json").read_text())
    verify_frozen_assets(expected["assets"])
    verify_source_archive(
        OUT / "execution_source_snapshot.zip", expected["execution_sources"]
    )
    frame = pd.read_csv(OUT / "controlled/paired_event_metrics.csv")
    assert len(frame) == 147 and frame.event_id.nunique() == 21
    prefix_checks = 0
    source_checks = 0
    random_checks = 0
    metric_checks = 0
    payloads = {}
    for r in frame.itertuples():
        path = OUT / "controlled/runs" / r.mode / str(r.seed) / (r.event_id + ".npz")
        p = load(path)
        s = load(OUT / "controlled/source" / (r.event_id + ".npz"))
        payloads[r.event_id, r.mode, r.seed] = p
        for arm in ("natural", "intervention"):
            assert int(p[arm + "_road_step_calls"]) == 149
            assert np.array_equal(p[arm + "_initial_states"], s["agent_states"][24])
            source_checks += 1
        for field in ("states", "actions"):
            assert np.array_equal(
                p["natural_" + field][:25], p["intervention_" + field][:25]
            )
            prefix_checks += 1
        m = paired_metrics(p, s)
        for k in (
            "action_response",
            "collision",
            "related_fraction_precontact",
            "progress_m",
            "unowned_frames",
            "exact_unowned_frames",
        ):
            assert np.isclose(m[k], getattr(r, k), rtol=0, atol=1e-12)
            metric_checks += 1
        assert m["unowned_frames"] == m["exact_unowned_frames"]
    for (eid, mode, seed), p in payloads.items():
        if mode == "history_full":
            q = payloads[eid, "history_autonomous", seed]
        elif mode == "tracker":
            q = payloads[eid, "history_full", seed]
        else:
            continue
        for k, v in p.items():
            if k.startswith("random_") or k == "reference_positions":
                assert np.array_equal(v, q[k])
                random_checks += 1
    inputs = json.loads((OUT / "highd_reanalysis/input_hashes.json").read_text())
    assert all(sha(ROOT / p) == v for p, v in inputs.items())
    replay = json.loads((OUT / "controlled/replay.json").read_text())
    assert replay["all_exact"]
    figure_root = OUT.parent / "figures"
    all_figures = json.loads((figure_root / "figure_manifest.json").read_text())
    names = (
        "controlled_traffic_topologies",
        "controlled_topology_response",
        "selective_interaction_and_progress",
        "context_dependent_lane_change",
    )
    figures = {name: all_figures[name] for name in names}
    for stem, info in figures.items():
        path = ROOT / info["path"]
        assert sha(path) == info["sha256"]
        with Image.open(path) as im:
            assert abs(im.info["dpi"][0] - 300) < 0.1
        alignment = info["quality"]["alignment"]
        assert alignment["verdict"] == "PASS"
        rendered = info["quality"]["render"]
        assert rendered["collisions"]["verdict"] == "PASS"
        assert rendered["fonts"]["all_times_new_roman"]
    result = {
        "passed": True,
        "paired_runs": len(frame),
        "design_cells": 21,
        "execution_integrations": 294,
        "replay_integrations": 42,
        "source_initial_state_and_step_checks": source_checks,
        "natural_intervention_prefix_checks": prefix_checks,
        "paired_mode_random_reference_checks": random_checks,
        "saved_metric_recomputations": metric_checks,
        "unchanged_highd_inputs": len(inputs),
        "frozen_assets": len(expected["assets"]),
        "pngs_verified": len(figures),
        "replay_all_recorded_arrays_exact": True,
        "scope": "Only constructed mechanism cases and read-only existing highD results; no human counterfactual labels or new ADS execution",
    }
    (OUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
