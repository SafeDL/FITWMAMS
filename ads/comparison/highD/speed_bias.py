"""Progress-matched constant longitudinal bias control on independent development streams."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ads.common.control import NuplanTrajectoryController
from ads.common.instances import GeneratedInstance
from ads.common.new_ads_cases import freeze
from ads.common.randomness import PolicyRandomContext
from ads.comparison.highD import braking, student_gate
from ads.comparison.highD.safety_stream import (
    CACHE,
    DEST,
    MODEL,
    PURPOSE,
    SEED,
    TABLES,
    physical,
    read,
    sha256,
)

OUT = DEST / "bias"
SPEC = read(TABLES / "safety_protocol.json")["bias"]


class Offset(NuplanTrajectoryController):
    bias = 0.0

    def control(self, state):
        result = super().control(state)
        speed = float(np.linalg.norm(state[2:4]))
        request = 1.5 * (self.target_speed_mps - speed)
        result[0] = np.clip(request - self.bias, -8.0, 4.0)
        return result


def episodes(items, arm, bias):
    active = []
    for item in items:
        stream = PolicyRandomContext(MODEL, SEED, PURPOSE, item.instance_hash)
        env = braking.PolicyEnvironment(
            MODEL, [item], braking.factory, purpose=PURPOSE, random_events=False
        )
        obs, info = env.reset()
        if env.initial_failure:
            raise ValueError("entry")
        if bias is not None:
            env.controller = Offset(item.event)
            env.controller.bias = bias
        active.append(braking.Episode(item, stream, env, obs, info))
    for step in range(30):
        if not active:
            break
        pending = []
        proposed = braking.plans(braking.models[arm], active, step)
        for ep, (plan, _) in zip(active, proposed, strict=True):
            env = ep.environment
            ep.observation, _, done, truncated, info = env.step(plan)
            if not (done or truncated):
                pending.append(ep)
                continue
            states = np.asarray(env.physics_states)
            if not np.isfinite(states).all() or not (
                info["collision"] or info["offroad"] or len(states) == 150
            ):
                raise ValueError("truncated")
            yield ep, states, info
        active = pending
    if active:
        raise ValueError("incomplete")


def batch(job):
    file, records, options = job
    if file.exists():
        return
    items = []
    for r in records:
        p = CACHE / (r["instance"] + ".npz")
        item = GeneratedInstance.load(p)
        if (
            item.instance_hash != r["instance"]
            or physical(item) != r["physical"]
            or sha256(p) != r["file_sha256"]
        ):
            raise ValueError("identity")
        items.append(item)
    rows = []
    baseline = {}
    for label, arm, bias in options:
        start = perf_counter()
        for ep, states, info in episodes(items, arm, bias):
            key = ep.instance.instance_hash
            env = ep.environment
            controls = np.asarray(env.physics_controls)
            event = ep.instance.event
            if label == "Base":
                baseline[key] = (states, controls)
            if bias == 0:
                for original, current in zip(
                    baseline[key], (states, controls), strict=True
                ):
                    np.testing.assert_array_equal(original, current)
            diag = env.physics_diagnostics
            pairs = np.asarray([d["collision_pairs"] for d in diag])
            if records[0]["panel"] != "calibration":
                trace = OUT / "traces" / f"{key}_{label}.npz"
                np.savez_compressed(
                    trace,
                    states=states,
                    controls=controls,
                    pairs=pairs,
                    valid=event.valid,
                    size=event.vehicle_dimensions,
                    bounds=event.geometry.lateral_bounds,
                )
            rows.append(
                dict(
                    instance=key,
                    stream=ep.context.identity,
                    arm=label,
                    bias=bias,
                    collision=info["collision"],
                    offroad=info["offroad"],
                    violation=info["collision"] or info["offroad"],
                    progress_m=states[-1, 0, 0] - states[0, 0, 0],
                    steps=len(controls),
                    npc_collision=pairs[:, 1:, 1:].any(),
                    seconds_batch_to_finish=perf_counter() - start,
                )
            )
    tmp = file.with_suffix(".part")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(file)


def run(pool, table, options, name):
    jobs = []
    for panel, t in table.groupby("panel"):
        for i in range(0, len(t), 16):
            jobs.append(
                (
                    OUT / "batches" / f"{panel}_{i:04d}.csv",
                    t.iloc[i : i + 16].to_dict("records"),
                    options,
                )
            )
    for index, _ in enumerate(pool.map(batch, jobs)):
        if index % 4 == 0:
            print(name, index + 1, len(jobs), flush=True)
    results = pd.concat([pd.read_csv(j[0]) for j in jobs])
    report = table.merge(results, on=["instance", "stream"], validate="one_to_many")
    if (
        len(report) != len(table) * len(options)
        or report.duplicated(["instance", "arm"]).any()
    ):
        raise ValueError("pairing")
    report.to_csv(OUT / f"{name}.csv", index=False)
    return report


def match(table, grid):
    wide = table.pivot(index="instance", columns="arm", values="progress_m")
    safe = ~table.pivot(index="instance", columns="arm", values="violation")
    rows = []
    for label, _, b in grid:
        valid = safe[["Base", "B", label]].all(axis=1) & wide.Base.gt(5)
        z = wide.loc[valid]
        rel = 100 * z.sub(z.Base, axis=0).div(z.Base, axis=0)
        rows.append(
            dict(
                bias=b,
                n=len(z),
                excluded=len(wide) - len(z),
                base_safe=int(safe.Base.sum()),
                B_safe=int(safe.B.sum()),
                control_safe=int(safe[label].sum()),
                B_median=rel.B.median(),
                control_median=rel[label].median(),
                median_residual=rel[label].median() - rel.B.median(),
                mean_residual=(rel[label] - rel.B).mean(),
            )
        )
    return pd.DataFrame(rows)


def main():
    (OUT / "traces").mkdir(exist_ok=True, parents=True)
    (OUT / "batches").mkdir(exist_ok=True)
    assert read(DEST / "seal.json")["streams"] == sha256(DEST / "streams.csv")
    roster = pd.read_csv(DEST / "streams.csv")
    arms = [("Base", "base", None), ("B", "B", None)]
    grid = [(f"b{i}", "base", v) for i, v in enumerate(SPEC["grid_mps2"])]
    paths = student_gate.checkpoints()
    weights = {k: sha256(paths[k]) for k in ["base", "B"]}
    assert all(
        read(student_gate.DEST / "independent/protocol.json")["arms"][k] == v
        for k, v in weights.items()
    )
    freeze(
        OUT / "protocol.json",
        dict(
            inputs=sha256(DEST / "seal.json"),
            weights=weights,
            calibration=SPEC,
            runner=sha256(Path(__file__)),
            controller=sha256(
                Path(NuplanTrajectoryController.control.__code__.co_filename)
            ),
            shield=False,
        ),
    )
    with ProcessPoolExecutor(
        10,
        mp_context=get_context("spawn"),
        initializer=student_gate.initialize,
        initargs=(["base", "B"],),
    ) as pool:
        dev = run(
            pool, roster.query("panel=='calibration'"), arms + grid, "calibration"
        )
        t = match(dev, grid)
        t.to_csv(OUT / "grid.csv", index=False)
        candidates = t[t.n >= SPEC["min_calibration"]]
        if candidates.empty:
            raise ValueError("insufficient matches")
        best = (
            candidates.assign(error=candidates.median_residual.abs())
            .sort_values(["error", "bias"])
            .iloc[0]
        )
        freeze(
            OUT / "choice.json",
            dict(
                protocol=sha256(OUT / "protocol.json"),
                grid=sha256(OUT / "grid.csv"),
                bias=float(best.bias),
                within_tolerance=bool(best.error <= SPEC["tolerance_pp"]),
            ),
        )
        chosen = [("bias", "base", float(best.bias))]
        data = run(
            pool,
            roster.query("panel in ['tail','natural']"),
            arms + chosen,
            "evaluation",
        )
        match(data[data.panel == "natural"], chosen).to_csv(
            OUT / "residual.csv", index=False
        )


if __name__ == "__main__":
    main()
