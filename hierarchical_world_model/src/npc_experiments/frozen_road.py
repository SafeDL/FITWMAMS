"""Open-road evaluation of the same frozen always-autonomous bridge policy."""

from collections import deque
from time import perf_counter

import numpy as np
import torch

from hierarchical_world_model.src.takeover import AlwaysAutonomous

from ..config import WorldModelConfig
from ..highway import UnicycleDynamicsVehicleMixin, _highway_classes
from ..influence_graph import build_dynamic_interaction_relations
from ..reaction_controller import ReactionControllerContext
from ..stochastic_drivers.driver_policy import causal_maneuver_features
from ..stochastic_drivers.idm_population import sample_theta
from ..stochastic_drivers.online import calibrated_mobil_parameters
from .road import DT, _entry_clear, _vehicle_state


def road_draws(cohort, repeat, seed=20261012):
    """Identity-indexed arrays; arrivals and control branches consume no draws."""
    ticks = len(cohort["valid"])
    blocks = {k: [] for k in ("driver", "maneuver", "policy", "initial")}
    for vehicle in cohort["vehicle_ids"]:
        identity = [
            seed,
            int(cohort["recording_id"]),
            int(cohort["direction"]),
            int(vehicle),
            int(repeat),
        ]
        for purpose, (name, shape) in enumerate(
            (
                ("driver", (5,)),
                ("maneuver", (4,)),
                ("policy", (ticks, 2)),
                ("initial", (2,)),
            ),
            1,
        ):
            blocks[name].append(
                np.random.default_rng([*identity, purpose])
                .standard_normal(shape)
                .astype(np.float32)
            )
    return {k: np.stack(v, axis=1 if k == "policy" else 0) for k, v in blocks.items()}


class RoadPolicy:
    """Keep driver state attached to physical IDs as vehicles enter and leave."""

    def __init__(
        self,
        population,
        mobil,
        draws,
        centers,
        widths,
        *,
        controller_type=AlwaysAutonomous,
    ):
        self.theta = sample_theta(population, draws["driver"])
        self.mobil, self.draws = mobil, draws
        self.centers, self.widths = centers, widths
        self.controller, self.active = None, np.array([], int)
        self.controller_type = controller_type
        maps = np.zeros((1, len(centers), 2, 6), np.float32)
        maps[..., 0] = [-1000, 1000]
        maps[..., 1] = centers[None, :, None]
        maps[..., 2] = 1
        maps[..., 4] = widths[None, :, None]
        self.maps = torch.from_numpy(maps)
        self.map_valid = torch.ones(maps.shape[:-1], dtype=torch.bool)

    def _resize(self, active, current, history, present, tick):
        theta = torch.from_numpy(self.theta[active][None].astype(np.float32))
        latent = torch.from_numpy(self.draws["maneuver"][active][None])
        if self.controller is None:
            self.controller = self.controller_type(
                theta, maneuver_latent=latent, **calibrated_mobil_parameters(self.mobil)
            )
        elif not np.array_equal(active, self.active):
            old = {int(actor): i for i, actor in enumerate(self.active)}
            common = [
                (i, old[int(actor)])
                for i, actor in enumerate(active)
                if int(actor) in old
            ]
            new = [i for i, actor in enumerate(active) if int(actor) not in old]
            snapshot = self.controller.snapshot_runtime()
            resized = {}
            for name, value in snapshot.items():
                offset = int(name in ("previous_actual", "previous_valid"))
                shape = (1, len(active) + offset, *value.shape[2:])
                fill = (
                    -1
                    if name
                    in ("admission_frame", "admission_influencer", "admission_time_s")
                    else int(name == "lane_path_distance")
                )
                result = torch.full(shape, fill, dtype=value.dtype)
                for dest, source in common:
                    result[:, dest + offset] = value[:, source + offset]
                resized[name] = result
            if new:
                indices = torch.tensor(new)
                if "driver_source_y" in resized:
                    center = torch.tensor(self.centers)[
                        abs(
                            current[:, 1:, 1, None] - torch.tensor(self.centers)
                        ).argmin(-1)
                    ]
                    source = center.clone()
                    for past, valid in zip(history.unbind(1), present.unbind(1)):
                        lane = abs(
                            past[:, 1:, 1, None] - torch.tensor(self.centers)
                        ).argmin(-1)
                        _, updated = causal_maneuver_features(
                            past[:, 1:],
                            source,
                            torch.tensor(self.centers)[lane],
                            torch.tensor(self.widths)[lane],
                        )
                        source = torch.where(valid[:, 1:], updated, source)
                    resized["driver_source_y"][:, indices] = source[:, indices]
                if "driver_residual_state" in resized:
                    temporal = self.mobil["correction"]["longitudinal"][
                        "autoregression"
                    ]
                    innovation = torch.from_numpy(
                        self.draws["policy"][tick, active[new], 1]
                    )
                    initial = torch.from_numpy(self.draws["initial"][active[new]])
                    rho = temporal["initial_correlation"]
                    previous = rho * innovation + (1 - rho**2) ** 0.5 * initial[:, 0]
                    a, b = temporal["coefficients"]
                    following = (
                        a * innovation
                        + b * previous
                        + temporal["innovation_std"] * initial[:, 1]
                    )
                    # The next driver call advances age by dt; its first realized age is zero.
                    resized["driver_residual_state"][:, indices] = torch.stack(
                        (
                            innovation,
                            previous,
                            following,
                            torch.full_like(innovation, -DT),
                        ),
                        -1,
                    )
            self.controller.restore_runtime(resized)
            self.controller.theta = theta
            self.controller.maneuver_latent = latent
        self.active = active.copy()

    @torch.no_grad()
    def act(self, active, states, history, history_valid, dimensions, previous, tick):
        n = len(active)
        current = torch.cat((torch.zeros(1, 1, 6), torch.from_numpy(states)[None]), 1)
        valid = torch.ones(1, n + 1, dtype=torch.bool)
        valid[:, 0] = False
        past = torch.cat((torch.zeros(1, 25, 1, 6), torch.from_numpy(history)[None]), 2)
        past_valid = torch.cat(
            (
                torch.zeros(1, 25, 1, dtype=torch.bool),
                torch.from_numpy(history_valid)[None],
            ),
            2,
        )
        sizes = torch.cat((torch.ones(1, 1, 2), torch.from_numpy(dimensions)[None]), 1)
        self._resize(active, current, past, past_valid, tick)
        context = ReactionControllerContext(
            history=past,
            history_valid=past_valid,
            current=current,
            current_valid=valid,
            base_actions=torch.zeros(1, 1, n, 2),
            cfg=WorldModelConfig(),
            vehicle_dimensions=sizes,
            map_polylines=self.maps,
            map_polyline_valid=self.map_valid,
            interaction_relations=build_dynamic_interaction_relations(
                current,
                valid,
                self.maps,
                self.map_valid,
                vehicle_lengths_m=sizes[..., 0],
            ),
            previous_background_actions=torch.from_numpy(previous)[None],
            policy_standard_normal=torch.from_numpy(self.draws["policy"][tick, active])[
                None
            ],
            policy_initial_standard_normal=torch.from_numpy(
                self.draws["initial"][active]
            )[None],
            response_index=tick,
        )
        return self.controller(context).actions[0, 0].numpy()


@torch.no_grad()
def simulate_frozen_road(
    cohort,
    population,
    mobil,
    repeat,
    *,
    duration_s=120,
    controller_type=AlwaysAutonomous,
):
    """Observed boundary demand, actual Road.step, published joint NPC decisions."""
    started = perf_counter()
    StraightLane, Road, RoadNetwork, _, Vehicle = _highway_classes()
    vehicle_type = type(
        "FrozenDriverVehicle", (UnicycleDynamicsVehicleMixin, Vehicle), {}
    )
    centers, widths = cohort["lane_centers"], cohort["lane_widths"]
    lower, upper = cohort["bounds"]
    dimensions = cohort["dimensions"]
    actors = len(dimensions)
    ticks = min(len(cohort["valid"]), round(duration_s / DT) + 1)
    draws = road_draws(cohort, repeat)
    policy = RoadPolicy(
        population, mobil, draws, centers, widths, controller_type=controller_type
    )
    network = RoadNetwork()
    for center, width in zip(centers, widths):
        network.add_lane(
            "start",
            "end",
            StraightLane(
                [lower - 100, center], [upper + 100, center], width=float(width)
            ),
        )
    road = Road(
        network,
        np_random=np.random.default_rng(
            [20261012, int(cohort["recording_id"]), int(cohort["direction"]), repeat]
        ),
        record_history=False,
    )
    vehicles, queues = {}, [deque() for _ in centers]
    arrival_lane = abs(cohort["entry_states"][:, 1, None] - centers).argmin(-1)
    states = np.zeros((ticks, actors, 6), np.float32)
    valid = np.zeros((ticks, actors), bool)
    actions = np.zeros((ticks - 1, actors, 2), np.float32)
    crashed = np.zeros((ticks, actors), bool)
    entered, exited = np.full(actors, -1, int), np.full(actors, -1, int)
    queue_counts = np.zeros(ticks, int)
    failure, steps = None, 0
    for tick in range(ticks):
        for actor in np.flatnonzero(cohort["entry_ticks"] == tick):
            queues[arrival_lane[actor]].append(int(actor))
        for queue in queues:
            while queue:
                actor = queue[0]
                entry = cohort["entry_states"][actor]
                active = list(vehicles)
                current = np.asarray(
                    [_vehicle_state(vehicles[i]) for i in active]
                ).reshape(-1, 6)
                if tick and not _entry_clear(
                    entry, dimensions[actor], current, dimensions[active]
                ):
                    break
                queue.popleft()
                speed = float(np.linalg.norm(entry[2:4]))
                vehicle = vehicle_type(
                    road,
                    entry[:2].astype(float).copy(),
                    heading=float(np.arctan2(entry[3], entry[2])),
                    speed=speed,
                )
                vehicle.LENGTH, vehicle.WIDTH = map(float, dimensions[actor])
                vehicle.diagonal = float(np.linalg.norm(dimensions[actor]))
                vehicle.MAX_SPEED = 100.0
                vehicle._external_control = np.array(
                    [
                        np.dot(entry[2:4], entry[4:6]) / max(speed, 0.5),
                        (entry[2] * entry[5] - entry[3] * entry[4])
                        / max(speed**2, 0.25),
                    ],
                    np.float32,
                )
                vehicles[actor] = vehicle
                road.vehicles.append(vehicle)
                entered[actor] = tick
        for actor, vehicle in list(vehicles.items()):
            if vehicle.position[0] - vehicle.LENGTH / 2 > upper:
                road.vehicles.remove(vehicle)
                del vehicles[actor]
                exited[actor] = tick
        queue_counts[tick] = sum(map(len, queues))
        active = np.asarray(sorted(vehicles), int)
        current = np.asarray(
            [_vehicle_state(vehicles[i]) for i in active], np.float32
        ).reshape(-1, 6)
        if not np.isfinite(current).all():
            failure = {"tick": tick, "reason": "nonfinite_state"}
            break
        states[tick, active] = current
        valid[tick, active] = True
        crashed[tick, active] = [vehicles[i].crashed for i in active]
        if tick == ticks - 1:
            break
        if len(active):
            history = np.zeros((25, len(active), 6), np.float32)
            history_valid = np.zeros((25, len(active)), bool)
            for k, lag in enumerate(range(24, -1, -1)):
                observed = tick - lag >= entered[active]
                if tick >= lag:
                    history[k, observed] = states[tick - lag, active[observed]]
                    history_valid[k, observed] = valid[tick - lag, active[observed]]
                before = ~observed
                indices = 25 + tick - entered[active[before]] - lag
                history[k, before] = cohort["entry_history"][active[before], indices]
                history_valid[k, before] = cohort["entry_history_valid"][
                    active[before], indices
                ]
            previous = np.asarray(
                [vehicles[i]._external_control for i in active], np.float32
            )
            control = policy.act(
                active,
                current,
                history,
                history_valid,
                dimensions[active],
                previous,
                tick,
            )
            for i, actor in enumerate(active):
                vehicles[actor]._external_control = control[i].copy()
        road.step(DT)
        for actor in active:
            actions[tick, actor] = vehicles[actor]._external_control
        steps += 1
    waits = (
        np.where(
            entered >= 0,
            entered - cohort["entry_ticks"],
            ticks - 1 - cohort["entry_ticks"],
        ).clip(0)
        * DT
    )
    metadata = dict(
        repeat=repeat,
        status="complete" if failure is None else "failed",
        failure=failure,
        road_steps=steps,
        elapsed_seconds=perf_counter() - started,
        requested=int((cohort["entry_ticks"] < ticks).sum()),
        entered=int((entered >= 0).sum()),
        exited=int((exited >= 0).sum()),
        pending=int(queue_counts[-1]),
        mean_entry_wait_s=(
            float(waits[entered >= 0].mean()) if (entered >= 0).any() else None
        ),
        max_entry_wait_s=float(waits.max()),
        queued_vehicle_s=float(queue_counts.sum() * DT),
        collision=bool(crashed.any()),
    )
    return (
        dict(
            states=states,
            valid=valid,
            actions=actions,
            crashed=crashed,
            entry_tick=entered,
            exit_tick=exited,
            entry_wait_s=waits,
            queue_counts=queue_counts,
        ),
        draws,
        metadata,
    )
