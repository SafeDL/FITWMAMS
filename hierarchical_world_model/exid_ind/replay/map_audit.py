"""Check the revised Lanelet2 geometry and exercise its exits with HighwayEnv."""

from dataclasses import replace

import numpy as np
import pandas as pd
import shapely

from hierarchical_world_model.exid_ind.curved_world import CurvedWorld, DT
from normalizing_flow.exid_ind.curved_conditions import Scene
from process_dataset.exid_ind.curved_slots import FRAMES
from process_dataset.exid_ind.lanelet_graph import load_graph


RESTORED_EXITS = {("inD", 3): 1120, ("inD", 4): 1026}


def exit_check(graph, lane_id, gate):
    size = np.array([[4.5, 1.8]])
    speed = 3.
    axis = gate.direction
    normal = np.array([-axis[1], axis[0]])
    center = gate.edge.mean(axis=0)
    heading = np.arctan2(axis[1], axis[0])
    route = graph.route((lane_id,))
    distances = np.arange(FRAMES) * DT * speed
    for start in (3., 3.2, 3.4, 3.6, 4., 4.5, 5., 6., 7., 8., 9., 10.):
        for offset in (0., .2, -.2, .3, -.3, .4, -.4, .6, -.6):
            xy = center + (distances - start)[:, None] * axis + offset * normal
            poses = np.column_stack((xy, np.full(FRAMES, heading)))
            legal = graph.on_road(poses, size[0])
            if not legal[0]:
                continue
            continuation, cleared = gate.state(poses, size[0])
            if not (np.logical_and.accumulate(legal | continuation) & cleared).any():
                continue
            progress = route.to_frenet(poses)[:, 0]
            plan = np.column_stack((poses, np.full(FRAMES, speed), progress, np.zeros(FRAMES)))[None]
            scene = Scene(graph, 0, (f"{lane_id}:",), np.array([0]), np.array([[0, FRAMES - 1]]),
                          np.array([0]), size, np.array([[0., 0., 0., speed]]), np.zeros((1, 6)))

            def simulate(steer):
                world = CurvedWorld(scene, plan, mode="reference", speed_limit=20.)
                while not world.complete and not world.offroad[0]:
                    world.step((0., steer), external=True)
                return world

            straight = simulate(0.)
            if straight.exit_frames[0] < 0 or straight.first_violation is not None:
                continue
            left, right = (simulate(steer) for steer in (.55, -.55))
            return {"approach_distance_m": start, "approach_offset_m": offset,
                    "clearance_frame": int(straight.exit_frames[0]),
                    "left_offroad_frame": int(left.first_offroad_frame[0]),
                    "right_offroad_frame": int(right.first_offroad_frame[0]),
                    "passed": all(w.offroad[0] and w.exit_frames[0] < 0 for w in (left, right))}
    return {"passed": False}


def check_maps(observations, output):
    geometry, exits = [], []
    for stratum in observations.strata:
        recording = stratum["train"][0]
        graph = observations.graph(recording)
        spec = graph.spec
        original = load_graph(replace(spec, revised_geometry=False))
        expected = shapely.union_all([original.drivable, *graph.filled_seams])
        added_elsewhere = graph.drivable.symmetric_difference(expected).area
        key = {"site_id": spec.site, "variant": spec.variant, "recording_id": recording}
        required = RESTORED_EXITS.get((observations.dataset, spec.site))
        geometry.append({**key, "seam_count": len(graph.filled_seams),
                         "seam_area_m2": sum(part.area for part in graph.filled_seams),
                         "unexpected_geometry_delta_m2": added_elsewhere,
                         "outer_bounds_unchanged": graph.drivable.envelope.equals(original.drivable.envelope),
                         "exclusions_unchanged": graph.excluded == original.excluded,
                         "exit_count": len(graph.exits),
                         "required_exit_registered": required is None or required in graph.exits})
        for lane, gate in graph.exits.items():
            exits.append({**key, "lane_id": lane, **exit_check(graph, lane, gate)})
    maps, steps = pd.DataFrame(geometry), pd.DataFrame(exits)
    maps.to_csv(output / "map_geometry.csv", index=False)
    steps.to_csv(output / "exit_step_check.csv", index=False)
    return {
        "map_seams_only": bool(maps.unexpected_geometry_delta_m2.le(1e-8).all()
                               and maps.outer_bounds_unchanged.all() and maps.exclusions_unchanged.all()),
        "filled_seams": int(maps.seam_count.sum()), "registered_exits": len(steps),
        "highway_env_exit_checks": int(steps.passed.sum()),
        "all_exits_verified": bool(maps.required_exit_registered.all() and maps.exit_count.gt(0).all() and steps.passed.all()),
    }
