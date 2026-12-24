"""Freeze common lanelet scenes before any policy executions, retaining the original intake."""

import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common import cross_domain_seal as seal
from ads.common.new_ads_cases import freeze
from ads.comparison.protocol import ADS, TABLES, seed, sha256
from ads.vector_planner.inD import panels
from tools.dataset_paths import world_component, world_directory


def read(p):
    return json.loads(p.read_bytes())


def locations(domain):
    return ADS / domain / ("carl" if domain == "exiD" else "vector_planner")


def collect(domain, final):
    base = locations(domain)
    targets = (
        [
            base / "repair/historical_exclusions.json",
            base / "independent/sealed_panel.json",
        ]
        if domain == "exiD"
        else [base / "evaluation/panel.json", base / "search/exclusions.json"]
    )
    if final:
        targets.append(base / "mechanism/panel.json")
    for p in targets:
        if not p.is_file():
            raise FileNotFoundError(p)
    history = set()
    files = {}
    for p in sorted(base.parent.rglob("*")):
        if (
            p.suffix not in (".csv", ".json")
            or "imitation" in p.parts
            or ("mechanism" in p.parts and p not in targets)
        ):
            continue
        data = p.read_bytes()
        values = set(re.findall(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", data))
        if values:
            files[str(p)] = sha256(p)
            history.update(v.decode() for v in values)
    if len(history) < 30000:
        raise ValueError("history coverage")
    return history, files


def generate(domain, final=False):
    base = locations(domain)
    dest = base / ("imitation/independent" if final else "mechanism")
    dest.mkdir(parents=True, exist_ok=True)
    world = world_directory(domain)
    frozen = world / "world_assets/frozen.json"
    response = world / "world_assets/causal_response_frozen.json"
    assert sha256(response) == read(frozen)["causal_response_sha256"]
    scope = world / "qualification/gate_a_qualification/tail.json"
    sources = [
        Path(__file__),
        Path(seal.__file__),
        TABLES / "safety_protocol.json",
        response,
        frozen,
        scope,
        world / "slots/inputs.json",
        world_component(world, "diffusion") / "reference_diffusion.pt",
    ]
    if final:
        assert domain == "exiD"
        manifest = base / "imitation/development/frozen_weights.json"
        sources.append(manifest)
        n = read(manifest)["pairs_per_layer"]
    else:
        n = 1024
    kinds = ["tail", "natural"] if final else ["tail"]
    profiles = {}
    audits = {}
    for key in ("heavy_share_calibration", "maneuver_calibration"):
        if read(scope).get(key + "_sha256"):
            path = scope.with_name(key + ".json")
            if key == "heavy_share_calibration":
                relative = path.relative_to(Path.cwd())
                old = json.loads(
                    subprocess.check_output(["git", "show", f"ed744a0:{relative}"])
                )
                if {k: v for k, v in old.items() if k != "input_sha256"} != {
                    k: v for k, v in read(path).items() if k != "input_sha256"
                }:
                    raise ValueError("changed calibration parameters")
            elif sha256(path) != read(scope)[key + "_sha256"]:
                raise ValueError(key)
            audits[key] = dict(
                registered=read(scope)[key + "_sha256"],
                current=sha256(path),
                strata=seal.content_digest(read(path)["strata"]),
            )
            sources.append(path)
            profiles[key] = read(path)["strata"]
    for k in kinds:
        sources.append(
            world_component(world, "normalizing_flow") / f"{k}_staged_flow.pt"
        )
    history, files = collect(domain, final)
    roots, external = history.copy(), history.copy()
    stream = seed(domain, "imitation_independent" if final else "mechanism")
    protocol = dest / "enrollment.json"
    freeze(
        protocol,
        dict(
            dataset=domain,
            n=n,
            kinds=kinds,
            seed=stream,
            inputs={str(p): sha256(p) for p in sources},
            history_files=len(files),
            calibration=audits,
            history_hashes=len(history),
            history=seal.content_digest(files),
            identity_scope="all archived SHA256 values including non-identity hashes",
            max_attempts=50000,
        ),
    )
    if (dest / "panel.json").exists():
        assert panels.panel_rows(dest).keys() == set(kinds)
        return
    obs = seal.Observations(domain, world)
    refs = seal.ReferenceSampler(obs, "cuda")
    control = seal.Control(**read(response)["control"])
    cutoff = read(world / "slots/inputs.json")["threshold"]
    rows, arrays, draws = {}, {}, []
    with ProcessPoolExecutor(max_workers=10, mp_context=get_context("spawn")) as pool:
        for kind, outer in zip(
            kinds, np.random.SeedSequence(stream).spawn(len(kinds)), strict=True
        ):
            gen, slots = outer.spawn(2)
            rng = np.random.default_rng(gen)
            prior, rates = seal.proportions(obs, world, kind)
            site = rng.choice(len(prior), size=n, p=prior)
            requested = list(
                zip(site.tolist(), (rng.random(n) < rates[site]).tolist(), strict=True)
            )
            sampler = seal.ScenarioSampler(domain, world, kind, "cuda")
            rows[kind], arrays[kind], attempts = seal.assign_one_kind(
                obs,
                sampler,
                refs,
                pool,
                control,
                kind,
                prior,
                requested,
                slots,
                cutoff,
                roots,
                external,
                50000,
                shape_weights=profiles.get("heavy_share_calibration")
                if kind == "tail"
                else None,
                maneuver_weights=profiles.get("maneuver_calibration", {}).get(kind),
                checkpoint=(dest / f"{kind}.pkl", sha256(protocol)),
            )
            for r, a in zip(rows[kind], attempts, strict=True):
                keys = {
                    k: r[k] for k in ("root_sha256", "exogenous_sha256", "instance_id")
                }
                if set(keys.values()) & history:
                    raise ValueError("overlap")
                history.update(keys.values())
                draws.append(dict(kind=kind, attempts=a, **keys))
    pd.DataFrame(draws).to_csv(dest / "admission.csv", index=False)
    np.savez_compressed(dest / "references.npz", **arrays)
    freeze(
        dest / "panel.json",
        dict(
            inputs=sha256(protocol),
            references_sha256=sha256(dest / "references.npz"),
            panels=rows,
            policy_executions_before_panel=0,
        ),
    )
    panels.panel_rows(dest)


if __name__ == "__main__":
    generate(sys.argv[1], "final" in sys.argv)
