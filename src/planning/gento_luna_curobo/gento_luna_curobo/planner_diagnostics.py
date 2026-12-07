"""Pure helpers for reporting and validating planning behavior."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class PoseError:
    """Cartesian error between two ``xyz + wxyz`` poses."""

    position_m: float
    orientation_rad: float


@dataclass(frozen=True)
class JointMotion:
    """Observed motion of one joint over a trajectory."""

    name: str
    maximum_travel_rad: float
    endpoint_delta_rad: float


@dataclass(frozen=True)
class TrajectoryMetrics:
    """Small CPU-only trajectory summary suitable for logging and tests."""

    point_count: int
    duration_sec: float
    maximum_joint_travel_rad: float
    joint_motion: tuple[JointMotion, ...]


@dataclass(frozen=True)
class PlannerTelemetry:
    """Version-tolerant scalar telemetry copied from CuRobo results."""

    attempts: int
    successful_seeds: int
    retained_seeds: int
    trajectory_source: str
    solve_time_sec: float
    total_time_sec: float
    timeopt_time_sec: float
    graph_calls: int
    graph_time_sec: float
    graph_success: bool


def quaternion_error_rad(expected: Sequence[float], actual: Sequence[float]) -> float:
    """Return the shortest angular distance between normalized quaternions."""
    dot = abs(sum(float(a) * float(b) for a, b in zip(expected, actual)))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def pose_error(expected: Sequence[float], actual: Sequence[float]) -> PoseError:
    """Return position and orientation errors for ``xyz + wxyz`` poses."""
    if len(expected) != 7 or len(actual) != 7:
        raise ValueError("poses must contain xyz + wxyz values")
    return PoseError(
        position_m=math.sqrt(
            sum((float(expected[index]) - float(actual[index])) ** 2 for index in range(3))
        ),
        orientation_rad=quaternion_error_rad(expected[3:], actual[3:]),
    )


def trajectory_metrics(
    joint_names: Sequence[str],
    positions: Sequence[Sequence[float]],
    duration_sec: float,
) -> TrajectoryMetrics:
    """Compute per-joint excursion and endpoint displacement."""
    if len(positions) < 2:
        raise ValueError("trajectory must contain at least two points")
    if not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError("trajectory duration must be finite and positive")
    width = len(joint_names)
    if width == 0 or any(len(point) != width for point in positions):
        raise ValueError("trajectory positions must match joint_names")
    if any(not math.isfinite(float(value)) for point in positions for value in point):
        raise ValueError("trajectory positions must be finite")

    first = positions[0]
    last = positions[-1]
    motion = tuple(
        JointMotion(
            name=str(name),
            maximum_travel_rad=max(
                abs(float(point[index]) - float(first[index])) for point in positions
            ),
            endpoint_delta_rad=float(last[index]) - float(first[index]),
        )
        for index, name in enumerate(joint_names)
    )
    return TrajectoryMetrics(
        point_count=len(positions),
        duration_sec=float(duration_sec),
        maximum_joint_travel_rad=max(item.maximum_travel_rad for item in motion),
        joint_motion=motion,
    )


def _finite_nonnegative(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) and result >= 0.0 else 0.0


def _count_true(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value.count_nonzero().item())
    except (AttributeError, TypeError, ValueError):
        try:
            return sum(bool(item) for item in value)
        except TypeError:
            return int(bool(value))


def planner_telemetry(result: Any, planner: Any) -> PlannerTelemetry:
    """Copy supported CuRobo telemetry without retaining GPU tensors."""
    source = getattr(result, "trajectory_source", None) if result is not None else None
    return PlannerTelemetry(
        attempts=int(getattr(planner, "last_planning_attempts", 0)),
        successful_seeds=_count_true(getattr(result, "success", None)),
        retained_seeds=int(getattr(result, "num_seeds", 0) or 0),
        trajectory_source=str(source or "none"),
        solve_time_sec=_finite_nonnegative(getattr(result, "solve_time", 0.0)),
        total_time_sec=_finite_nonnegative(getattr(result, "total_time", 0.0)),
        timeopt_time_sec=_finite_nonnegative(getattr(result, "timeopt_time", 0.0)),
        graph_calls=int(getattr(planner, "last_graph_calls", 0)),
        graph_time_sec=_finite_nonnegative(getattr(planner, "last_graph_time", 0.0)),
        graph_success=bool(getattr(planner, "last_graph_success", False)),
    )
