"""Launch parameters parsed once into an immutable config."""

from __future__ import annotations

from dataclasses import dataclass

from control_core_py.params import require_non_empty, require_rate
from so101.device import BUS_MAX_RATE_HZ


@dataclass(frozen=True)
class Config:
    device_path: str
    calibration_dir: str
    teleop_id: str
    command_rate_hz: int


def parse(params) -> Config:
    return Config(
        device_path=require_non_empty("device_path", params.device_path),
        calibration_dir=require_non_empty("calibration_dir", params.calibration_dir),
        teleop_id=require_non_empty("teleop_id", params.teleop_id),
        # The bus ceiling; the stack reads the leader at 60 Hz.
        command_rate_hz=require_rate("command_rate_hz", params.command_rate_hz, BUS_MAX_RATE_HZ),
    )
