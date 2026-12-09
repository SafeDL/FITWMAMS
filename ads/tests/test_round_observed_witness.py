from types import SimpleNamespace

import numpy as np

from ads.flow_planner.rounD.observed_witness import ResponseScene, nearest_lanes

from hierarchical_world_model.rounD.world_evaluation import graph


def test_observed_route_uses_lanelet_ids_and_ignores_hidden_actor_routes():
    road = graph()
    ego_route = road.route((next(iter(road.circulating)),))
    anchor = road.point_index.data[len(road.point_owner) // 2]
    index = len(road.point_owner) // 2
    pose = np.r_[anchor, road.point_heading[index], 8., 0., 0.]
    visible_lane = int(nearest_lanes(road, pose[None])[0])
    assert visible_lane in road.lanes
    scene = SimpleNamespace(graph=road, size=np.tile([4., 2.], (3, 1)), physical=np.zeros((3, 9)),
                            paths=(ego_route, object(), object()))
    traces = np.vstack((pose, pose, np.full(6, np.nan)))[None]
    world = SimpleNamespace(scene=scene, frame=0, trace=traces, present=np.array([[True, True, False]]))
    first = ResponseScene(world)
    scene.paths = (ego_route, None, None)
    world.trace[0, 2] = pose
    after = ResponseScene(world)
    assert first.paths[0] is ego_route
    assert first.paths[1].lane_ids[0] == visible_lane
    assert first.paths[1] is after.paths[1]
    assert first.paths[2] is after.paths[2] is None
