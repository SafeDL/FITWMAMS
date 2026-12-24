"""Identify legal curved-ramp windows for the exiD retention cohort."""

import numpy as np

from ads.common.cross_domain_gate_a import (
    initial_observed_legal,
    pack_recorded_reference,
)
from ads.common.new_ads_cases import observed_constraint
from hierarchical_world_model.exid_ind.curved_world import FRAMES
from normalizing_flow.exid_ind.curved_conditions import Observations, domain_run
from process_dataset.exid_ind.curved_slots import decode_route
from tools.dataset_paths import MAPPED_EXIT_WORLD

WORLD = domain_run("exiD", MAPPED_EXIT_WORLD)
TASKS = ("free_mainline", "merge", "exit", "curved_onramp")


def ramps(group):
    record, rows = group
    obs = Observations("exiD", WORLD)
    graph = obs.graph(record)
    state, frenet, size, routes, activity, _ = obs.recording(record)
    times = np.arange(FRAMES)
    result = []
    for row in rows.itertuples(index=False):
        j = row.slot_index
        if obs.split["recordings"][str(record)]["split"] != row.split or row.split not in {"train", "val"}:
            raise ValueError("Unexpected recording partition")
        route = graph.route(*decode_route(routes[j, 0]))
        ego = state[j, 0]
        start, end = (graph.lanes[int(key)].role for key in route.lane(frenet[j, 0, [0, -1], 0]))
        turn = float(np.ptp(np.unwrap(ego[:, 2])))
        progress = float(frenet[j, 0, -1, 0] - frenet[j, 0, 0, 0])
        if (
            start != "onramp"
            or (end == "through" and turn < 0.30)
            or progress < 0
            or tuple(activity[j, 0]) != (0, FRAMES - 1)
            or not graph.on_road(ego[:, :3], size[j, 0]).all()
        ):
            continue
        scene, values, coords = obs.scene(record, j)
        if not initial_observed_legal(scene, pack_recorded_reference(scene, values, coords)):
            continue
        speed = np.linalg.norm(state[j, ..., 3:5], axis=-1)
        present = (activity[j, :, :1] <= times) & (times <= activity[j, :, 1:])
        constrained = observed_constraint(state[j, ..., :3], speed, present, size[j], crossing=False)
        result.append(
            dict(
                instance_id=f"exiD:recorded:{record:02d}:{row.ego_id}:{row.frame}",
                recording_id=int(record),
                site_id=int(row.site_id),
                variant=row.variant,
                ego_id=int(row.ego_id),
                frame=int(row.frame),
                slot_index=int(j),
                split=row.split,
                task=TASKS[-1],
                neighbor_context=row.neighbor_context,
                omitted_count=int(row.omitted_count),
                vru_omitted_context=bool(row.vru_omitted_context),
                initial_speed_mps=float(speed[0, 0]),
                human_mean_speed_mps=float(speed[0].mean()),
                human_progress_m=progress,
                recorded_constrained=bool(constrained.any()),
                recorded_constraint_frames=int(constrained.sum()),
                heading_span_rad=turn,
                end_role=end,
            )
        )
    print(f"Eligible ramp windows in recording {record}: {len(result)}", flush=True)
    return result
