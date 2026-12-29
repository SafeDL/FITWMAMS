"""Rebuild highD operator probabilities before each proposal, from frozen feedback."""

import json

import numpy as np
import pandas as pd

from ads.comparison.highD.search_lineage import BUDGET, HIGH, attempts, verified
from hierarchical_world_model.src.randomness import WORLD_RANDOM_BLOCKS

PLANNERS = ("carl", "diffusion_planner")
CHOICES = (*WORLD_RANDOM_BLOCKS, "joint")
CSV = HIGH / "evaluation/search_allocation.csv"
DRIVER = "driver_latent"
WINDOW = 32
PER = 10_000


def replay(planner):
    """Run only the allocator. Use the archived world and policy results for feedback."""
    from ads.common.instances import array_hash
    from ads.comparison import closed_loop_supply as supply

    data = attempts(planner)
    checkpoint = supply.discovery.read_progress(verified("progress.pkl", planner))
    spec = json.loads(verified("protocol.json", planner).read_text())
    assert checkpoint["spec"] == spec
    supply.report._ledger(
        data.reset_index().assign(Q_hb=False),
        pd.read_csv(verified("events.csv.gz", planner)),
        spec,
    )
    original = checkpoint["allocation"]
    assert original.stream == spec["prior_stream"]
    allocator = supply.matching_policy.Allocation(
        "highD", planner, original.stream, "full"
    )
    history = allocator.state.alloc
    records = []
    for observed in checkpoint["rows"]:
        i = observed["attempt"]
        proposed = {}
        candidate = allocator.propose(None, proposed)
        for key in ("operator", "phase", "parent"):
            assert proposed[key] == observed[key], (planner, i, key)
        if proposed["parent"] is not None:
            if "exogenous_sha256" in observed:
                digest = array_hash(candidate["omega"].as_dict(), {})
                assert digest == observed["exogenous_sha256"]
            else:
                # The last DP proposal exhausted the budget inside the initial screen.
                assert observed["censored_stage"] == "background" and i == len(data) - 1
            probabilities = history.probabilities(proposed["phase"])
            records.append(
                {
                    "planner": planner,
                    "attempt": i,
                    "phase": proposed["phase"],
                    "operator": proposed["operator"],
                    "intake_at": observed["intake_at"],
                    "batch": history.frozen_batch,
                    **probabilities,
                }
            )
        allocator.register(dict(observed), None, original.state.parents.get(i), {})
    assert history.state() == original.state.alloc.state()
    assert (
        allocator.state.rng.bit_generator.state
        == original.state.rng.bit_generator.state
    )
    out = pd.DataFrame(records)
    validate(out, data)
    return out


def validate(probabilities, data):
    """Check conditional probabilities separately from observed budget shares."""
    local = data[data.parent_attempt.notna()]
    np.testing.assert_array_equal(probabilities.attempt, local.index)
    for key in ("intake_at", "phase", "operator"):
        np.testing.assert_array_equal(probabilities[key], local[key])
    np.testing.assert_array_equal(probabilities.batch, np.arange(len(local)) // 8)
    values = probabilities[list(CHOICES)]
    assert values.gt(0).all().all() and values.joint.eq(0.2).all()
    np.testing.assert_allclose(values.sum(axis=1), 1, rtol=0, atol=1e-12)
    frozen = probabilities.groupby(["batch", "phase"])[list(CHOICES)]
    assert frozen.nunique().eq(1).all().all()
    assert data.F.equals(data.Q)
    assert data.loc[data.Q, "outcome_sha256"].notna().all()
    first = data.Q & ~data.outcome_sha256.where(data.Q).duplicated()
    np.testing.assert_array_equal(data.new_failure, first)
    assert data.physical_steps.sum() == BUDGET


def summarize(probabilities, data):
    """Distinguish probabilities at intake from realized charges and outcomes."""
    validate(probabilities, data)
    bins = probabilities.intake_at // PER
    heat = (
        probabilities.groupby(bins)[list(CHOICES)].mean().reindex(range(BUDGET // PER))
    )
    local = data.loc[probabilities.attempt]
    totals = local.groupby("operator")[["physical_steps", "F", "new_failure"]].sum()
    totals = totals.loc[list(CHOICES)].copy()
    totals["repeat"] = totals.F - totals.new_failure
    totals["yield"] = PER * totals.new_failure / totals.physical_steps
    return heat.T * 100, totals


def terminal_feedback(probabilities, data):
    """Reconstruct frozen terminal rates from strictly earlier local batches.

    The parent already scored one. Only first-time verified outcomes earn credit
    here. Recompute the vector to check the normalization against the native run.
    """
    terminal = probabilities[probabilities.phase.eq("terminal")]
    first = terminal.drop_duplicates("batch").set_index("batch")
    assert first.index.to_series().diff().dropna().eq(1).all()
    rows = data.loc[terminal.attempt]
    assert data.loc[rows.parent_attempt, "score"].eq(1).all()
    assert rows.score.dropna().le(1).all()
    rates = {}
    for op in WORLD_RANDOM_BLOCKS:
        draws = terminal[terminal.operator.eq(op)]
        costs = data.loc[draws.attempt, "physical_steps"].clip(lower=1)
        credits = data.loc[draws.attempt, "new_failure"].astype(int)
        # Stop just before the first observation of the current eight-draw batch.
        stop = draws.batch.to_numpy().searchsorted(first.index)
        start = np.maximum(0, stop - WINDOW)
        reward = np.r_[0, credits.cumsum()]
        charge = np.r_[0, costs.cumsum()]
        rates[op] = (1 + reward[stop] - reward[start]) / (
            149 + charge[stop] - charge[start]
        )
    rates = pd.DataFrame(rates, index=first.index)
    mixture = 0.8 * (
        0.15 / len(rates.columns) + 0.85 * rates.div(rates.sum(axis=1), axis=0)
    )
    np.testing.assert_allclose(mixture, first[list(rates.columns)], atol=1e-12, rtol=0)
    trace = pd.DataFrame(
        {
            "intake_at": first.intake_at,
            "smoothed": PER * rates[DRIVER],
            "probability": 100 * first[DRIVER],
        }
    )
    driver = rows[rows.operator.eq(DRIVER)]
    paid = pd.DataFrame(
        {
            "finished": driver.intake_at + driver.physical_steps,
            "cumulative": driver.physical_steps.cumsum(),
            "new": driver.new_failure,
        }
    )
    return trace, paid


def rebuild():
    data = pd.concat([replay(name) for name in PLANNERS], ignore_index=True)
    data.to_csv(CSV, index=False)
    print(CSV)


if __name__ == "__main__":
    rebuild()
