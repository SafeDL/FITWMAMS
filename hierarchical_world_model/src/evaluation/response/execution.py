"""Frozen-policy conditional scoring and HighwayEnv target-vehicle execution."""

from time import perf_counter

import numpy as np
import torch

from process_dataset.shared.recording_split import sha256

from ...config import WorldModelConfig
from ...core.dynamics import KinematicTrafficDynamics
from ...highway import UnicycleDynamicsVehicleMixin, _highway_classes
from ...influence_graph import build_dynamic_interaction_relations
from ...maneuver_initialization import ObservedManeuverAutonomous
from ...npc_experiments.road import _vehicle_state
from ...reaction_controller import ReactionControllerContext
from ...shared_evaluation import load_shared_components
from ...stochastic_drivers.driver_policy import physical_leader_observation
from ...stochastic_drivers.idm_population import sample_theta
from ...stochastic_drivers.online import calibrated_mobil_parameters
from .data import DT, OUT, SEED, identity_rank


class ConditionalTargetAutonomous(ObservedManeuverAutonomous):
    """Only slot 1 is endogenous; every other physical actor is an input."""

    def _admission(self, context):
        result = super()._admission(context)
        target = torch.zeros_like(result[0])
        target[:, 0] = result[0][:, 0]
        return (target, *result[1:])


def controls(states):
    t = torch.as_tensor(states)
    return KinematicTrafficDynamics.controls_from_highd_actions(t[..., 4:6], t).numpy()


def draw_arrays(event_id, n, steps):
    blocks = {"driver": [], "maneuver": [], "initial": [], "policy": []}
    for repeat in range(32):
        rng = np.random.default_rng([SEED, identity_rank(event_id) % (2**32), repeat])
        for name, shape in (
            ("driver", (n, 5)),
            ("maneuver", (n, 4)),
            ("initial", (n, 2)),
            ("policy", (steps, n, 2)),
        ):
            blocks[name].append(rng.standard_normal(shape).astype(np.float32))
    return {k: np.stack(v) for k, v in blocks.items()}


def make_policy(population, fit, draws, baseline):
    if baseline:
        theta = np.exp(population["log_mean"])[None, None].repeat(
            draws["driver"].shape[1], 1
        )
        parameters = calibrated_mobil_parameters(fit["mobil"])
        parameters.update(
            driver_correction=None,
            lane_style=None,
            lane_model=None,
            mobil_onset_calibration=None,
            mobil_parameter_variation=False,
        )
        latent = torch.zeros((1, draws["driver"].shape[1], 4))
    else:
        theta = sample_theta(population, draws["driver"])
        parameters = calibrated_mobil_parameters(fit["mobil"])
        latent = torch.from_numpy(draws["maneuver"])
    return ConditionalTargetAutonomous(
        torch.from_numpy(theta.astype(np.float32)), maneuver_latent=latent, **parameters
    )


class ConditionalRoads:
    """One real HighwayEnv Road per realization; logged neighbors are exogenous."""

    def __init__(self, source, repeats):
        StraightLane, Road, RoadNetwork, _, Vehicle = _highway_classes()
        target_type = type(
            "EvaluatedTargetVehicle", (UnicycleDynamicsVehicleMixin, Vehicle), {}
        )

        class LoggedNeighbor(Vehicle):
            def step(self, dt):
                state = self.next_logged_state
                self.position = state[:2].astype(float).copy()
                self.heading = float(np.arctan2(state[3], state[2]))
                self.speed = float(np.linalg.norm(state[2:4]))
                self.impact, self.crashed = None, False
                self.on_state_update()

        self.source, self.roads, self.targets = source, [], []
        self.neighbors, self.logged_type = [], LoggedNeighbor
        self.steps = 0
        for repeat in range(repeats):
            network = RoadNetwork()
            for lane in source["map_polylines"]:
                center, width = float(lane[0, 1]), float(lane[0, 4])
                network.add_lane(
                    "start",
                    "end",
                    StraightLane([-10000, center], [10000, center], width=width),
                )
            road = Road(
                network,
                np_random=np.random.default_rng([SEED, repeat]),
                record_history=False,
            )
            s = source["states"][24, 1]
            target = target_type(
                road,
                s[:2].astype(float).copy(),
                heading=float(np.arctan2(s[3], s[2])),
                speed=float(np.linalg.norm(s[2:4])),
            )
            target.LENGTH, target.WIDTH = map(float, source["dimensions"][1])
            target.diagonal, target.MAX_SPEED = (
                float(np.linalg.norm(source["dimensions"][1])),
                100.0,
            )
            target._external_control = controls(source["states"][23, 1])
            self.roads.append(road)
            self.targets.append(target)
            self.neighbors.append({})

    def step(self, tick, actions):
        source = self.source
        states, crashed, offroad = [], [], []
        for road, target, neighbors, action in zip(
            self.roads, self.targets, self.neighbors, actions
        ):
            target._external_control = action.copy()
            active = np.flatnonzero(source["valid"][tick + 25, 2:]) + 2
            road.vehicles = [target]
            for actor in active:
                s = source["states"][tick + 25, actor]
                if actor not in neighbors:
                    v = self.logged_type(
                        road,
                        s[:2].astype(float).copy(),
                        heading=float(np.arctan2(s[3], s[2])),
                        speed=float(np.linalg.norm(s[2:4])),
                    )
                    v.LENGTH, v.WIDTH = map(float, source["dimensions"][actor])
                    v.diagonal = float(np.linalg.norm(source["dimensions"][actor]))
                    # Neighbor-neighbor collisions do not arise from this
                    # target policy; target-neighbor checks remain enabled.
                    v.check_collisions = False
                    neighbors[actor] = v
                neighbors[actor].next_logged_state = s
                road.vehicles.append(neighbors[actor])
            road.step(DT)
            states.append(_vehicle_state(target))
            crashed.append(target.crashed)
            offroad.append(not target.on_road)
        self.steps += len(self.roads)
        return np.asarray(states), np.asarray(crashed), np.asarray(offroad)


@torch.no_grad()
def execute_protocol(source, draws, population, fit, *, baseline, observed):
    repeats = 1 if baseline else 32
    policy = make_policy(population, fit, draws, baseline)
    length, actors = source["valid"].shape
    steps = length - 25

    def batch(x):
        return torch.as_tensor(np.broadcast_to(x, (repeats, *x.shape)).copy())

    current = batch(source["states"][24])
    history, history_valid = batch(source["states"][:25]), batch(source["valid"][:25])
    dimensions = batch(source["dimensions"])
    maps, map_valid = (
        batch(source["map_polylines"]),
        batch(source["map_polyline_valid"]),
    )
    previous = batch(controls(source["states"][23, 1:]))
    result = {
        "actions": [],
        "states": [],
        "leader": [],
        "gap": [],
        "crashed": [],
        "offroad": [],
        "history_frames": [],
    }
    roads = None if observed else ConditionalRoads(source, repeats)
    for tick in range(steps):
        valid = batch(source["valid"][24 + tick])
        relations = build_dynamic_interaction_relations(
            current, valid, maps, map_valid, vehicle_lengths_m=dimensions[..., 0]
        )
        context = ReactionControllerContext(
            history=history,
            history_valid=history_valid,
            current=current,
            current_valid=valid,
            base_actions=torch.zeros(repeats, 1, actors - 1, 2),
            cfg=WorldModelConfig(),
            vehicle_dimensions=dimensions,
            map_polylines=maps,
            map_polyline_valid=map_valid,
            interaction_relations=relations,
            previous_background_actions=previous,
            policy_standard_normal=(
                torch.zeros(repeats, actors - 1, 2)
                if baseline
                else torch.from_numpy(draws["policy"][:, tick])
            ),
            policy_initial_standard_normal=(
                torch.zeros(repeats, actors - 1, 2)
                if baseline
                else torch.from_numpy(draws["initial"])
            ),
            response_index=tick,
        )
        # In teacher-forced scoring only the physical previous-action memory
        # is observed; persistent style/residual and lane runtime keep evolving.
        if observed and tick:
            policy.previous_actual = history[:, -2].clone()
            policy.previous_valid = history_valid[:, -2].clone()
        output = policy(context)
        action = output.actions[:, 0, 0].numpy()
        gap, _, _, leader = physical_leader_observation(current, valid, dimensions)
        result["actions"].append(action.copy())
        result["leader"].append(leader[:, 1].numpy().copy())
        result["gap"].append(gap[:, 1].numpy().copy())
        result["history_frames"].append(history_valid[:, :, 1].sum(1).numpy())
        if observed:
            next_target = np.broadcast_to(source["states"][25 + tick, 1], (repeats, 6))
            crashed, offroad = np.zeros(repeats, bool), np.zeros(repeats, bool)
        else:
            next_target, crashed, offroad = roads.step(tick, action)
        result["states"].append(np.array(next_target))
        result["crashed"].append(crashed)
        result["offroad"].append(offroad)
        following = batch(source["states"][25 + tick])
        following[:, 1] = torch.from_numpy(np.array(next_target))
        next_valid = batch(source["valid"][25 + tick])
        current = following
        history = torch.cat((history[:, 1:], current[:, None]), 1)
        history_valid = torch.cat((history_valid[:, 1:], next_valid[:, None]), 1)
        previous = batch(controls(source["states"][24 + tick, 1:]))
        if not observed:
            previous[:, 0] = torch.from_numpy(
                np.asarray([v._external_control for v in roads.targets])
            )
    return {
        **{k: np.swapaxes(np.asarray(v), 0, 1) for k, v in result.items()},
        "road_steps": np.array(0 if observed else roads.steps),
    }


def run_event(row):
    torch.set_num_threads(1)
    started = perf_counter()
    event_id = row["event_id"]
    destination = OUT / "runs" / (event_id + ".npz")
    with np.load(OUT / "sources" / (event_id + ".npz")) as z:
        source = {k: z[k] for k in z.files}
    population, fit = load_shared_components()
    draws = draw_arrays(
        event_id, source["valid"].shape[1] - 1, len(source["valid"]) - 25
    )
    result = {"random_" + k: v for k, v in draws.items()}
    for baseline, mode in ((False, "frozen"), (True, "idm_mobil")):
        for observed, protocol in ((True, "observed"), (False, "rollout")):
            values = execute_protocol(
                source, draws, population, fit, baseline=baseline, observed=observed
            )
            result.update({f"{mode}_{protocol}_{k}": v for k, v in values.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".pending.npz")
    np.savez_compressed(pending, **result)
    pending.replace(destination)
    return {
        "event_id": event_id,
        "status": "complete",
        "elapsed_s": perf_counter() - started,
        "output_sha256": sha256(destination),
        "source_sha256": sha256(OUT / "sources" / (event_id + ".npz")),
        "sequences": 66,
        "rollout_sequences": 33,
    }
