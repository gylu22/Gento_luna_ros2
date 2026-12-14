"""Floating-base tipping and wheel-contact stability monitor independent of ROS."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


def quaternion_roll_pitch_rad(quat_wxyz: Sequence[float]) -> tuple[float, float]:
    """Extract intrinsic XYZ roll and pitch angles (rad) from a wxyz quaternion."""
    qw, qx, qy, qz = (float(v) for v in quat_wxyz)
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1.0e-12:
        return 0.0, 0.0
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    return roll, pitch


def support_rectangle_margin_m(
    com_xy: Sequence[float],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> float:
    """Return signed distance from ``com_xy`` to the support rectangle (positive inside)."""
    x, y = float(com_xy[0]), float(com_xy[1])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    return min(x - x_min, x_max - x, y - y_min, y_max - y)


@dataclass(frozen=True)
class StabilitySnapshot:
    """One instantaneous stability report for the floating base."""

    sim_time_sec: float
    roll_rad: float
    pitch_rad: float
    tilt_rad: float
    wheel_normal_forces_n: dict[str, float]
    lifted_wheels: tuple[str, ...]
    com_xy_m: tuple[float, float] | None
    com_margin_m: float | None
    warning: bool
    tipped: bool
    reason: str


class TippingMonitor:
    """Track base tilt, wheel ground-contact loss, and CoM support margin."""

    def __init__(
        self,
        *,
        tilt_warning_rad: float = 0.05,
        tilt_tipping_rad: float = 0.20,
        wheel_contact_min_force_n: float = 5.0,
        wheel_liftoff_duration_sec: float = 0.1,
        com_margin_warning_m: float = 0.03,
        com_margin_abort_m: float = 0.0,
        support_x_bounds_m: tuple[float, float] = (-0.23, 0.23),
        support_y_bounds_m: tuple[float, float] = (-0.205, 0.205),
    ) -> None:
        self.tilt_warning_rad = float(tilt_warning_rad)
        self.tilt_tipping_rad = float(tilt_tipping_rad)
        self.wheel_contact_min_force_n = float(wheel_contact_min_force_n)
        self.wheel_liftoff_duration_sec = float(wheel_liftoff_duration_sec)
        self.com_margin_warning_m = float(com_margin_warning_m)
        self.com_margin_abort_m = float(com_margin_abort_m)
        self.support_x_bounds_m = support_x_bounds_m
        self.support_y_bounds_m = support_y_bounds_m
        self._liftoff_since: dict[str, float] = {}
        self.latest: StabilitySnapshot | None = None

    def reset(self) -> None:
        self._liftoff_since.clear()
        self.latest = None

    def update(
        self,
        sim_time_sec: float,
        base_quat_wxyz: Sequence[float],
        wheel_normal_forces_n: Mapping[str, float],
        com_xy_m: Sequence[float] | None = None,
    ) -> StabilitySnapshot:
        roll, pitch = quaternion_roll_pitch_rad(base_quat_wxyz)
        tilt = math.hypot(roll, pitch)

        lifted: list[str] = []
        forces = {name: float(val) for name, val in wheel_normal_forces_n.items()}
        for name, force_n in forces.items():
            if force_n < self.wheel_contact_min_force_n:
                started = self._liftoff_since.setdefault(name, sim_time_sec)
                if sim_time_sec - started >= self.wheel_liftoff_duration_sec:
                    lifted.append(name)
            else:
                self._liftoff_since.pop(name, None)

        com_xy_tuple: tuple[float, float] | None = None
        com_margin: float | None = None
        if com_xy_m is not None:
            com_xy_tuple = (float(com_xy_m[0]), float(com_xy_m[1]))
            com_margin = support_rectangle_margin_m(
                com_xy_tuple, self.support_x_bounds_m, self.support_y_bounds_m
            )

        reasons: list[str] = []
        tipped = False
        warning = False

        if tilt >= self.tilt_tipping_rad:
            tipped = True
            warning = True
            reasons.append(
                f"base tilt={math.degrees(tilt):.1f}deg >= "
                f"{math.degrees(self.tilt_tipping_rad):.1f}deg"
            )
        elif tilt >= self.tilt_warning_rad:
            warning = True
            reasons.append(
                f"base tilt={math.degrees(tilt):.1f}deg >= "
                f"{math.degrees(self.tilt_warning_rad):.1f}deg"
            )

        if lifted:
            warning = True
            if len(lifted) >= 2:
                tipped = True
            reasons.append(f"wheel liftoff={lifted}")

        if com_margin is not None and com_margin < self.com_margin_abort_m:
            tipped = True
            warning = True
            reasons.append(
                f"CoM margin={com_margin:.3f}m < {self.com_margin_abort_m:.3f}m"
            )
        elif com_margin is not None and com_margin < self.com_margin_warning_m:
            warning = True
            reasons.append(f"CoM margin={com_margin:.3f}m")

        snapshot = StabilitySnapshot(
            sim_time_sec=float(sim_time_sec),
            roll_rad=roll,
            pitch_rad=pitch,
            tilt_rad=tilt,
            wheel_normal_forces_n=forces,
            lifted_wheels=tuple(sorted(lifted)),
            com_xy_m=com_xy_tuple,
            com_margin_m=com_margin,
            warning=warning,
            tipped=tipped,
            reason="; ".join(reasons) if reasons else "stable",
        )
        self.latest = snapshot
        return snapshot
