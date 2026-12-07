from types import SimpleNamespace

import pytest

from gento_luna_curobo.planner_diagnostics import (
    planner_telemetry,
    pose_error,
    trajectory_metrics,
)


class FakeScalar:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class FakeSuccess:
    def __init__(self, successful):
        self._successful = successful

    def count_nonzero(self):
        return FakeScalar(self._successful)


def test_pose_error_handles_translation_and_quaternion_sign() -> None:
    error = pose_error(
        (0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        (0.4, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0),
    )

    assert error.position_m == pytest.approx(0.1)
    assert error.orientation_rad == pytest.approx(0.0)


def test_trajectory_metrics_reports_each_joint_motion() -> None:
    metrics = trajectory_metrics(
        ("joint_a", "joint_b"),
        ((0.0, 1.0), (0.4, 0.8), (0.2, 1.3)),
        2.5,
    )

    assert metrics.point_count == 3
    assert metrics.duration_sec == pytest.approx(2.5)
    assert metrics.maximum_joint_travel_rad == pytest.approx(0.4)
    assert metrics.joint_motion[0].maximum_travel_rad == pytest.approx(0.4)
    assert metrics.joint_motion[0].endpoint_delta_rad == pytest.approx(0.2)
    assert metrics.joint_motion[1].maximum_travel_rad == pytest.approx(0.3)
    assert metrics.joint_motion[1].endpoint_delta_rad == pytest.approx(0.3)


def test_planner_telemetry_copies_fast_api_scalars() -> None:
    result = SimpleNamespace(
        success=FakeSuccess(2),
        num_seeds=4,
        trajectory_source="trajopt",
        solve_time=0.12,
        total_time=0.18,
        timeopt_time=0.03,
    )
    planner = SimpleNamespace(
        last_planning_attempts=2,
        last_graph_calls=1,
        last_graph_time=0.04,
        last_graph_success=True,
    )

    telemetry = planner_telemetry(result, planner)

    assert telemetry.attempts == 2
    assert telemetry.successful_seeds == 2
    assert telemetry.retained_seeds == 4
    assert telemetry.trajectory_source == "trajopt"
    assert telemetry.solve_time_sec == pytest.approx(0.12)
    assert telemetry.total_time_sec == pytest.approx(0.18)
    assert telemetry.timeopt_time_sec == pytest.approx(0.03)
    assert telemetry.graph_calls == 1
    assert telemetry.graph_time_sec == pytest.approx(0.04)
    assert telemetry.graph_success


def test_planner_telemetry_handles_failed_none_result() -> None:
    planner = SimpleNamespace(
        last_planning_attempts=3,
        last_graph_calls=0,
        last_graph_time=0.0,
        last_graph_success=False,
    )

    telemetry = planner_telemetry(None, planner)

    assert telemetry.attempts == 3
    assert telemetry.successful_seeds == 0
    assert telemetry.trajectory_source == "none"
