"""Frozen diffusion references for external real highD conditions; no Flow."""

import numpy as np

from diffusion.src.data import (
    extract_trajectory_constraint,
    prepare_external_condition,
)


def prepare_source_condition(source, schema, contract):
    states = source["agent_states"][24:]
    if states.shape != (150, 7, 6):
        raise ValueError(
            "Frozen diffusion conditions require the original 5.96 s horizon"
        )
    initial = states[0]
    slots = source["agent_valid"][24, 1:]
    relative = np.concatenate(
        (initial[1:, :2] - initial[0, :2], initial[1:, 2:4] - initial[0, 2:4]), -1
    )
    relative[~slots] = 0.0
    return prepare_external_condition(
        np.r_[initial[0, 2:4], relative.ravel()],
        slots,
        extract_trajectory_constraint(states[:, 1:]),
        flow_schema=schema,
        diffusion_contract=contract,
    )
