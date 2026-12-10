"""Physical execution contract for the traffic world."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class WorldModelConfig:
    history_frames: int = 25
    execute_frames: int = 1
    dt_s: float = 0.04
    min_acceleration_mps2: float = -8.0
    max_acceleration_mps2: float = 4.0
    max_yaw_rate_rps: float = 0.6

    def to_dict(self):
        return asdict(self)
