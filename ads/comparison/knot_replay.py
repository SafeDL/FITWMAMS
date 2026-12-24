"""Recover fixed-initial-state pairs and verify rounD departures in the original batches."""

import json
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ads.comparison import knot_execution as k
from ads.comparison.protocol import sha256
from ads.flow_planner.rounD.exit_audit import instrument
from hierarchical_world_model.rounD.world import World


def setup(domain):
    k.domain = domain
    k.dest = k.scale.output(domain)
    spec = json.loads((k.dest / "scale.json").read_text())
    execution = json.loads((k.dest / "execution.json").read_text())
    assert execution["runner"] == sha256(Path(k.__file__))
    assert execution["scale"] == sha256(k.dest / "scale.json")
    k.factor = spec["physical"]
    assert spec["covariance"] == sha256(k.dest / "train_covariance.csv")
    k.cov = np.loadtxt(k.dest / "train_covariance.csv", delimiter=",")
    if domain == "highD":
        source = k.high.DEST / "streams.csv"
        k.origins = pd.read_csv(source).query("panel=='knots'").to_dict("records")
        assert execution["contexts"] == sha256(k.dest / "contexts.npz")
        with np.load(k.dest / "contexts.npz") as arr:
            k.contexts = dict(arr)
    else:
        source = k.ring.OUT / "knots/roots.json"
        k.origins = k.ring.read(source)["cases"]
    assert execution["roster"] == sha256(source) and len(k.origins) == 256


def choose(frame):
    clean = frame[frame.admitted & frame.clean.eq(True)].copy()
    usable = clean[clean.violation.eq(True) | clean.steps.eq(149)]
    pairs = usable.groupby(["origin", "arm"]).violation.nunique().unstack()
    both = pairs.eq(2).all(axis=1)
    return min(pairs.index[both])


def project_ring(scene, batch):
    from normalizing_flow.rounD.conditions import corridor_knots

    out = np.zeros_like(batch)
    n = len(scene.routes)
    for dest, proposal in zip(out, k.scale.undo(batch), strict=True):
        constrained = k.scale.ring.constrain_knots(scene, proposal[:n])
        knots = corridor_knots(constrained)
        dest[:n, :3] = knots[:, 1:, 0] - knots[:, :1, 0]
        dest[:n, 3:] = knots[:, 1:, 1]
    return out


@torch.inference_mode()
def projection(domain):
    """Measure changes before any soft-reference or ADS execution, on the old draws."""
    setup(domain)
    rows = []
    for i, source in enumerate(k.origins):
        if domain == "highD":
            key = source["instance"]
            path = k.high.CACHE / (key + ".npz")
            assert k.high.sha256(path) == source["file_sha256"]
            event = k.high.s.GeneratedInstance.load(path).event
            z = event.exogenous_state.k_base_latent
            c0, mask = (k.contexts[name][i : i + 1] for name in ("c0", "mask"))
            assert k.contexts["instance"][i] == key
            model = k.sampler(domain).flow
            others = int(mask.sum())
        else:
            key = source["instance_id"]
            _, scene, _ = k.ring.entry(source)
            model = k.sampler(domain)[0]
            c0 = [scene]
            z = np.array(source["latent"]["knots"], np.float32)[None]
            mask = (np.arange(k.scale.ring.SLOTS) < len(scene.routes))[None]
            others = int((scene.activity[1:, 0] == 0).sum())
        x, latent, delta = k.scale.variations(
            domain, model, c0, mask, z, k.noise(i, z.shape[-1]), k.cov
        )
        raw, roster = k.labels(x, mask, latent, delta)
        batch = np.concatenate([x, raw])
        if domain == "highD":
            constrained = k.scale.straight.project_constraint(
                batch, np.repeat(mask, len(batch), 0), np.repeat(c0, len(batch), 0)
            )
        else:
            constrained = project_ring(scene, batch)
        projected = k.scale.rms(constrained[1:] - constrained[0], mask)
        correction = k.scale.rms(constrained[1:] - raw, mask)
        for r, value, change in zip(roster, projected, correction, strict=True):
            rows.append(
                {
                    **r,
                    "origin": key,
                    "initial_neighbors": others,
                    "projected_rms_m": value,
                    "projection_change_m": change,
                }
            )
    data = pd.read_csv(k.dest / "proposals.csv")
    result = data.merge(
        pd.DataFrame(rows),
        on=["origin", "arm", "draw"],
        suffixes=("", "_replay"),
        validate="1:1",
    )
    assert len(result) == len(data) == 4096
    np.testing.assert_allclose(result.rms_m, result.pop("rms_m_replay"), atol=1e-5)
    result[
        [
            "origin",
            "arm",
            "draw",
            "initial_neighbors",
            "projected_rms_m",
            "projection_change_m",
        ]
    ].to_csv(k.dest / "projection.csv.gz", index=False)
    for arm, subset in result.groupby("arm"):
        admitted = subset[subset.admitted]
        print(
            domain,
            arm,
            len(admitted),
            int((subset.initial_neighbors == 0).sum()),
            int((subset.projected_rms_m < 1e-5).sum()),
            int((admitted.common_steps < 5).sum()),
            int(admitted.max_gap_change.le(0.5).sum()),
            subset.projected_rms_m.median(),
            flush=True,
        )


@torch.inference_mode()
def high_pair():
    setup("highD")
    frame = pd.read_csv(k.dest / "proposals.csv")
    origin = choose(frame)
    i = next(i for i, r in enumerate(k.origins) if r["instance"] == origin)
    item, items, _rows = k.high_proposals(i)
    context = k.PolicyRandomContext(
        "diffusion_planner", k.high.SEED, "development", origin
    )
    with patch.object(k.high.s, "PolicyRandomContext", return_value=context):
        episodes = list(
            k.high.evaluate(
                items,
                "diffusion_planner",
                k.high.policy("diffusion_planner", "official"),
                k.high.Factory("Emp", 0.0),
            )
        )
    by = {e.instance.instance_hash: e for e in episodes}
    chosen = (
        frame[frame.origin.eq(origin) & frame.clean.eq(True)]
        .sort_values("draw")
        .drop_duplicates(["arm", "violation"])
    )
    assert len(chosen) == 4
    records = []
    for r in chosen.itertuples():
        ep = by[r.instance]
        assert (
            ep.info["safety_failure"] == r.violation
            and len(ep.environment.physics_diagnostics) == r.steps
        )
        event = ep.instance.event
        np.testing.assert_array_equal(event.initial_states, item.event.initial_states)
        for f, states in enumerate(ep.environment.physics_states):
            for slot in np.flatnonzero(event.valid):
                x, y, vx, vy = states[slot, :4]
                records.append(
                    {
                        "origin": origin,
                        "instance": r.instance,
                        "arm": r.arm,
                        "draw": r.draw,
                        "violation": r.violation,
                        "collision": r.collision,
                        "frame": f,
                        "slot": slot,
                        "x": x,
                        "y": y,
                        "vx": vx,
                        "vy": vy,
                        "length": event.vehicle_dimensions[slot, 0],
                        "width": event.vehicle_dimensions[slot, 1],
                    }
                )
    pd.DataFrame(records).to_csv(k.dest / "paired_tracks.csv.gz", index=False)
    print(origin, len(records), flush=True)


@torch.inference_mode()
def ring_batch(i):
    output = cache / f"{i:04}.pkl"
    if output.exists():
        return
    source = k.origins[i]
    possible = (k.ring.entry(source)[1].activity[:, 1] < 149).any()
    events = []
    if possible:
        original = World.__init__
        worlds = []

        def collect(w, *a, **kw):
            original(w, *a, **kw)
            instrument(w)
            worlds.append(w)

        with patch.object(World, "__init__", collect):
            key, _, rows, _ = k.record_ring(i)
        assert source["instance_id"] == key
        expected = proposals[proposals.origin.eq(key)].set_index(["arm", "draw"])
        for row in rows:
            old = expected.loc[row["arm"], row["draw"]]
            assert (
                old.admitted == row["admitted"]
                and old.admission_steps == row["admission_steps"]
            )
            if row["admitted"]:
                for col in (
                    "instance",
                    "violation",
                    "collision",
                    "offroad",
                    "clean",
                    "steps",
                    "verified",
                    "witness_steps",
                ):
                    assert row[col] == old[col], (i, col, row[col], old[col])
        for index, w in enumerate(worlds):
            events.extend(
                dict(origin=key, execution=index, mode=w.mode, **e)
                for e in w.departures
            )
    tmp = output.with_suffix(".tmp")
    pd.to_pickle((source["instance_id"], bool(possible), events), tmp)
    tmp.replace(output)


def round_exits():
    global cache, proposals
    setup("rounD")
    cache = Path("/tmp") / ("knot_departures_" + sha256(Path(__file__))[:16])
    cache.mkdir(exist_ok=True)
    proposals = pd.read_csv(k.dest / "proposals.csv")
    with get_context("fork").Pool(6) as pool:
        for count, _ in enumerate(pool.imap_unordered(ring_batch, range(256)), 1):
            if count % 16 == 0:
                print(count, flush=True)
    parts = [pd.read_pickle(cache / f"{i:04}.pkl") for i in range(256)]
    pd.DataFrame(
        [
            {"origin": key, "replayed": possible, "departures": len(rows)}
            for key, possible, rows in parts
        ]
    ).to_csv(k.dest / "exit_coverage.csv", index=False)
    events = pd.DataFrame([e for _, _, rows in parts for e in rows])
    events.to_csv(k.dest / "departures.csv.gz", index=False)
    verify_admission(k.dest)


def verify_admission(folder):
    events = pd.read_csv(folder / "departures.csv.gz")
    check = pd.read_csv(folder / "proposals.csv").query("admission_steps > 0").copy()
    check["execution"] = check.groupby("origin").cumcount()
    hits = events[events.ego | events.background]
    assert hits["mode"].eq("reference").all() and not hits.ego.any()
    affected = hits.merge(check, on=["origin", "execution"], how="left", validate="m:1")
    assert affected.admitted.eq(False).all()
    assert affected.reason.str.contains("background_collision", na=False).all()
    affected.to_csv(folder / "exit_admission.csv", index=False)
    print(len(affected), affected.origin.nunique())


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "projection":
        for domain in ("highD", "rounD"):
            projection(domain)
    else:
        {"highD": high_pair, "rounD": round_exits}[sys.argv[1]]()
