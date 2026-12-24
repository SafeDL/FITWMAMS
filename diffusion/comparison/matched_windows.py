"""Last observed NPC positions and equal-draw coverage on matched factual windows."""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ads.comparison.intervals import Clusters, interval
from ads.comparison.protocol import DOMAINS
from diffusion.comparison import eight_curves as curves
from diffusion.comparison import eight_highd as straight
from diffusion.comparison.multidraw import ROOT


def distances(positions, target, visible):
    """The best draw is selected separately for each metric, once per window."""
    i = np.flatnonzero(visible.any(1))
    end = visible.shape[1] - 1 - visible[i, ::-1].argmax(1)
    delta = np.linalg.norm(positions - target, axis=-1)
    return delta[:, visible].mean(1), delta[:, i, end].mean(1)


def scores(ade, fde):
    assert len(ade) == len(fde) == 9
    return {
        f"{method}_{key}": v
        for key, values in (("ade", ade), ("fde", fde))
        for method, v in (
            ("pchip", values[0]),
            ("first", values[1]),
            ("best8", values[1:].min()),
            ("mean8", values[1:].mean()),
        )
    }


def highway(frame):
    offset = 0
    for b, n, arrays, batch, tracks, active in straight.replay():
        truth = batch["future_states"].numpy()[:, :, 1:, :2]
        ade, fde = straight._errors(tracks, truth, active)
        for j in np.flatnonzero(active.any(1)):
            index = batch["row_index"][j].item()
            assert frame.row_index.iloc[offset] == index
            yield {
                "window": str(arrays["sequence_id"][index]),
                **scores(np.delete(ade[j], 1), np.delete(fde[j], 1)),
            }
            offset += 1
        if b % 10 == 0:
            print("highD", b, n, flush=True)


def curved(d, frame):
    events = obs = None
    if d == "rounD":
        events = {
            r["event_id"]: SimpleNamespace(**r)
            for r in curves.ring.read_events().query("split=='test'").to_dict("records")
        }
        model = curves.ring.References("cuda")
    else:
        obs = curves.lane.Observations(d, curves.ce.evidence_world(d))
        model = curves.lane.ReferenceSampler(obs, torch.device("cuda"))
    for offset in range(0, len(frame), 64):
        cases = list(frame.iloc[offset : offset + 64].itertuples())
        draws, zero, settings = curves.draw_batch(d, cases, model, events, obs)
        for j, case in enumerate(cases):
            _, base, _, samples, truth, valid = curves.reconstruct(
                d, case, draws[:, j], zero[j], settings, events, obs
            )
            assert case.original_frame_weight == valid.sum()
            pos = np.stack([r[1:, :, :2] for r in (base, *samples)])
            key = (
                case.event_id
                if d == "rounD"
                else f"{case.recording_id}:{case.ego_id}:{case.frame}"
            )
            yield {"window": key, **scores(*distances(pos, truth, valid))}
        print(d, offset + len(cases), flush=True)


@torch.inference_mode()
def replay(d):
    archive = pd.read_csv(ROOT / d / "eight_draws.csv")
    values = pd.DataFrame(highway(archive) if d == "highD" else curved(d, archive))
    assert len(values) == len(archive) and values.window.is_unique
    for col, original in (
        ("pchip_ade", "pchip"),
        ("first_ade", "residual_single_draw"),
        ("mean8_ade", "residual_sample_mean"),
    ):
        np.testing.assert_allclose(
            values[col],
            archive[original],
            atol=2e-4 if d == "highD" else 2e-5,
            rtol=1e-4,
        )
    values["recording"] = archive.recording_id
    values["pairwise_distance"] = archive.pairwise_distance_m
    values["pchip_pass"] = archive.pass_pchip.astype(float)
    values["first_pass"] = archive.pass_0.astype(float)
    values["mean8_pass"] = archive[[f"pass_{i}" for i in range(8)]].mean(axis=1)
    values.to_csv(ROOT / d / "matched_reference.csv.gz", index=False)


def report():
    summary = []
    recordings = []
    counts = []
    for d in DOMAINS:
        scores = pd.read_csv(ROOT / d / "matched_reference.csv.gz")
        path = ROOT.parent / "hierarchical_world_model" / d / "response/windows.csv.gz"
        world = pd.read_csv(
            path,
            usecols=[
                "window",
                "recording",
                "script",
                "mode",
                "ade",
                "fde",
                "valid",
                "available",
            ],
        )
        factual = world[world.script.eq(0)]
        keys = ["window", "recording"]
        worlds = factual.pivot(
            index=keys, columns="mode", values=["ade", "fde", "valid", "available"]
        )
        worlds.columns = [mode + "_" + metric for metric, mode in worlds.columns]
        table = scores.merge(
            worlds.reset_index(), on=keys, how="outer", indicator=True, validate="1:1"
        )
        x = table[table._merge == "both"].copy()
        assert len(x) > 0
        counts.append(
            {
                "domain": d,
                "reference": len(scores),
                "response": len(worlds),
                "matched": len(x),
                "no_response_window": (table._merge == "left_only").sum(),
                "not_in_frozen_reference_roster": (table._merge == "right_only").sum(),
                "recordings": x.recording.nunique(),
            }
        )
        cols = [c for c in x if c not in (*keys, "_merge")]
        for field in ("ade", "fde", "pass"):
            for candidate in ("first", "mean8", "best8"):
                c = candidate + "_" + field
                if c in x:
                    delta = c + "_minus_pchip"
                    x[delta] = x[c] - x["pchip_" + field]
                    cols.append(delta)
        sampler = Clusters(x.recording, d, "matched_reference")
        boot = sampler.means(x, "recording", cols)
        for c in cols:
            low, high = interval(boot[c])
            summary.append(
                {
                    "domain": d,
                    "metric": c,
                    "windows": x[c].count(),
                    "mean": x[c].mean(),
                    "low95": low,
                    "high95": high,
                    "replicates": len(boot),
                }
            )
        grouped = x.groupby("recording")
        recordings.append(
            grouped[cols].mean().assign(windows=grouped.size(), domain=d).reset_index()
        )
    dest = ROOT / "dataset_comparison"
    pd.concat(recordings, ignore_index=True).to_csv(
        dest / "matched_by_recording.csv", index=False
    )
    pd.DataFrame(summary).to_csv(dest / "matched_scores.csv", index=False)
    pd.DataFrame(counts).to_csv(dest / "matched_counts.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=(*DOMAINS, "report"))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.domain == "report":
        report()
    else:
        replay(args.domain)
