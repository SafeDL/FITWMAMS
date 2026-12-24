"""Pure B continuation on the fixed mechanism roster, with per-NPC diagnostics."""

from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ads.common.setup import load_policy
from ads.comparison.highD import braking, student_gate
from ads.comparison.highD import nominal_base_audit as audit
from ads.comparison.highD import traffic_modes as modes
from ads.comparison.highD.student_stream import DEST
from ads.comparison.protocol import sha256

OUT = audit.FOLDER / "continuation"
MODEL = audit.MODEL
FIELDS = (
    "takeover_started",
    "takeover_owned",
    "takeover_reason",
    "takeover_score",
    "takeover_conflict_time_s",
    "takeover_influencer",
    "takeover_following_score_s",
    "takeover_release_score_per_s",
    "takeover_interaction_score",
    "controller_realized_leader_index",
    "offroad",
    "crashed",
    "collision_pairs",
)


@lru_cache(None)
def student():
    return load_policy(MODEL, student_gate.checkpoints()["B"], device="cuda")


def preflight(records):
    braking.models = {"B": student()}
    braking.factory = modes.Factory("Emp", None)
    rows, _ = braking.execute(records, audit=False)
    return pd.DataFrame(rows)


def bind():
    protocol = modes.read(DEST / "independent/protocol.json")
    assert not protocol["shield"] and protocol["seed"] == modes.SEED
    for arm, path in student_gate.checkpoints().items():
        assert sha256(path) == protocol["arms"][arm]
    for key in ("streams", "students"):
        assert sha256(DEST / f"{key}.csv") == protocol["inputs"][key]
    spec = modes.read(audit.FOLDER / "execution.json")
    assert not spec["shield"] and spec["source"] == sha256(Path(modes.__file__))
    assert spec["seal"] == sha256(modes.DEST / "seal.json")
    assert modes.read(modes.DEST / "seal.json")["streams"] == sha256(
        modes.DEST / "streams.csv"
    )
    assert pd.read_csv(modes.DEST / "physical_audit.csv").overlap.item() == 0
    paths = modes.paths(MODEL)
    for arm in ("official", "conservative"):
        assert sha256(paths[arm]) == spec["deployments"][arm]
    assert spec["deployments"]["official"] == protocol["arms"]["base"]
    assert (
        modes.read(paths["conservative"])["candidate"]["sha256"]
        == protocol["arms"]["A"]
    )
    streams = pd.read_csv(modes.DEST / "streams.csv").query("panel=='mechanism'")
    assert (
        len(streams) == 1024
        and streams[["instance", "physical", "root", "exogenous", "stream"]]
        .nunique()
        .eq(1024)
        .all()
    )
    original = pd.read_csv(audit.FOLDER / "outcomes.csv.gz").query(
        "arm in ['Base','conservative'] and mode in ['Det','Emp']"
    )
    assert (
        len(original) == 4096
        and not original.duplicated(["instance", "mode", "arm"]).any()
    )
    assert len(
        original.merge(streams, on=["instance", "stream", "root"], validate="m:1")
    ) == len(original)
    assert original.violation.equals(original.collision | original.offroad)
    modes.freeze(
        OUT / "protocol.json",
        dict(
            source=sha256(Path(__file__)),
            shield=False,
            execution=sha256(audit.FOLDER / "execution.json"),
            prior=sha256(audit.FOLDER / "outcomes.csv.gz"),
            student=sha256(DEST / "independent/protocol.json"),
            weights=protocol["arms"]["B"],
            modes={"B": ["Det", "Emp"], "Base": ["Det", "Emp", "Nom"]},
            batch=16,
            seed=modes.SEED,
        ),
    )
    return streams, spec["det_m"]


def validate_student(pool):
    subset = pd.read_csv(DEST / "streams.csv").query("panel!='training'").iloc[:16]
    actual = pool.apply(preflight, (subset.to_dict("records"),))
    prior = pd.read_csv(DEST / "students.csv").query(
        "arm=='B' and instance in @subset.instance"
    )
    keys = ["instance", "root", "stream"]
    matched = actual.merge(prior, on=keys, validate="1:1")
    assert len(matched) == 16
    for field in ("collision", "offroad", "contact"):
        assert matched[field + "_x"].equals(matched[field + "_y"])
    np.testing.assert_allclose(matched.progress_m_x, matched.progress_m_y, atol=1e-4)
    actual.to_csv(OUT / "development_replay.csv", index=False)
    print("B development replay matched", len(matched), flush=True)


def batch(task):
    arm, mode, start, records, threshold = task
    file = OUT / "traces" / f"{arm}_{mode}_{start:04}.pkl.gz"
    if file.exists():
        return
    items = [audit.load_case(r) for r in records]
    engine = (audit.Nominal if mode == "Nom" else modes.Factory)(mode, threshold)
    agent = student() if arm == "B" else modes.policy(MODEL, "official")
    data = []
    t0 = perf_counter()
    for ep in modes.evaluate(items, MODEL, agent, engine):
        row, states, _ = audit.describe(ep, mode)
        d = ep.environment.physics_diagnostics
        trace = {k: np.stack([s[k] for s in d]) for k in FIELDS if k in d[0]}
        row.update(
            root=ep.instance.root_sample_id, arm=arm, elapsed_s=perf_counter() - t0
        )
        data.append((row, states, trace))
    assert len(data) == len(items)
    tmp = file.with_suffix(".pending.gz")
    pd.to_pickle(
        data, tmp, compression={"method": "gzip", "compresslevel": 1, "mtime": 0}
    )
    tmp.replace(file)


def run():
    torch.set_num_threads(1)
    streams, threshold = bind()
    (OUT / "traces").mkdir(exist_ok=True)
    tasks = [
        (a, m, i, streams.iloc[i : i + 16].to_dict("records"), threshold)
        for a, m in (
            ("B", "Det"),
            ("B", "Emp"),
            ("Base", "Det"),
            ("Base", "Emp"),
            ("Base", "Nom"),
        )
        for i in range(0, len(streams), 16)
    ]
    with get_context("fork").Pool(10) as pool:
        validate_student(pool)
        for j, _ in enumerate(pool.imap_unordered(batch, tasks), 1):
            if j % 8 == 0:
                print(j, len(tasks), flush=True)
    rows = [
        r
        for a, m, i, *_ in tasks
        for r, _, _ in pd.read_pickle(OUT / "traces" / f"{a}_{m}_{i:04}.pkl.gz")
    ]
    frame = pd.DataFrame(rows).rename(
        columns={"policy_stream": "stream", "steps": "physical_steps"}
    )
    assert (
        len(frame)
        == len(frame.merge(streams, on=["instance", "stream", "root"], validate="m:1"))
        == 5120
    )
    assert not frame.duplicated(["arm", "mode", "instance"]).any()
    old = pd.read_csv(audit.FOLDER / "outcomes.csv.gz").query(
        "arm=='Base' and mode in ['Det','Emp']"
    )
    nom = (
        pd.read_csv(audit.OUTPUT)
        .query("mode=='Nom'")
        .rename(columns={"steps": "physical_steps", "policy_stream": "stream"})
    )
    check = frame.query("arm=='Base'").merge(
        pd.concat([old, nom]), on=["instance", "mode", "stream"], validate="1:1"
    )
    assert len(check) == 3072
    for field in (
        "collision",
        "offroad",
        "physical_steps",
        "world_valid_prefix",
        "progress_m",
    ):
        np.testing.assert_allclose(
            check[field + "_x"], check[field + "_y"], atol=0.001, err_msg=field
        )
    frame.to_csv(OUT / "outcomes.csv.gz", index=False)
    print(frame.groupby(["arm", "mode"]).violation.agg(["size", "sum"]))


if __name__ == "__main__":
    run()
