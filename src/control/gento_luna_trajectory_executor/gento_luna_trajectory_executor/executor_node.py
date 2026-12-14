#!/usr/bin/env python3
"""Execute FollowJointTrajectory goals through the MuJoCo JointState bridge."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectoryPoint

from .joint_model import JointModel, load_joint_model, ordered_values
from .trajectory import Sample, interpolate


def duration_seconds(message: Any) -> float:
    """Convert a ROS duration or timestamp to seconds."""
    return float(message.sec) + float(message.nanosec) * 1.0e-9


class GoalValidationError(ValueError):
    """A trajectory error with a FollowJointTrajectory result code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class TrajectoryExecutorNode(Node):
    """Simulation-only trajectory server with state feedback and safety checks."""

    def __init__(self) -> None:
        super().__init__("trajectory_executor_node")
        share = Path(get_package_share_directory("gento_luna_trajectory_executor"))
        description_share = Path(get_package_share_directory("gento_luna_description"))
        self.declare_parameter(
            "controlled_joints_config",
            str(share / "config" / "controlled_joints.yaml"),
        )
        self.declare_parameter(
            "urdf_path", str(description_share / "urdf" / "gento_luna.urdf")
        )
        self.declare_parameter("control_rate_hz", 100.0)
        self.declare_parameter("joint_state_timeout_sec", 0.5)
        self.declare_parameter("start_position_tolerance_rad", 0.05)
        self.declare_parameter("default_path_tolerance_rad", 0.15)
        self.declare_parameter("default_goal_tolerance_rad", 0.03)
        self.declare_parameter("default_goal_time_tolerance_sec", 1.0)
        self.declare_parameter("simulation_clock_stall_timeout_sec", 5.0)
        self.declare_parameter("command_latch_duration_sec", 0.10)
        self.declare_parameter("publish_velocity_commands", False)
        self.declare_parameter("abort_on_tipping", True)
        self._validate_parameters()

        self._model: JointModel = load_joint_model(
            self.get_parameter("controlled_joints_config").value,
            self.get_parameter("urdf_path").value,
        )
        self._latest_state: JointState | None = None
        self._latest_state_wall_time = 0.0
        self._tipping_detected = False
        self._state_lock = threading.Lock()
        self._goal_lock = threading.Lock()
        self._goal_reserved = False
        self._callbacks = ReentrantCallbackGroup()

        state_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        command_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._command_publisher = self.create_publisher(
            JointState, "joint_commands", command_qos
        )
        self._state_subscription = self.create_subscription(
            JointState,
            "joint_states",
            self._state_callback,
            state_qos,
            callback_group=self._callbacks,
        )
        tipping_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._tipping_subscription = self.create_subscription(
            Bool,
            "base/tipping_detected",
            self._tipping_callback,
            tipping_qos,
            callback_group=self._callbacks,
        )
        self._action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "follow_joint_trajectory",
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._callbacks,
        )
        self.get_logger().info(
            f"trajectory executor ready: joints={len(self._model.names)}, "
            f"rate={self.get_parameter('control_rate_hz').value} Hz"
        )

    def _validate_parameters(self) -> None:
        positive = (
            "control_rate_hz",
            "joint_state_timeout_sec",
            "start_position_tolerance_rad",
            "default_path_tolerance_rad",
            "default_goal_tolerance_rad",
            "default_goal_time_tolerance_sec",
            "simulation_clock_stall_timeout_sec",
            "command_latch_duration_sec",
        )
        for name in positive:
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")

    def destroy_node(self) -> bool:
        self._action_server.destroy()
        return super().destroy_node()

    def _state_callback(self, message: JointState) -> None:
        try:
            positions = ordered_values(
                message.name,
                message.position,
                self._model.names,
                "joint_states",
            )
            # Allow small MuJoCo soft-limit compliance in measured joint states;
            # commanded trajectory points still enforce strict URDF limits.
            self._validate_positions(positions, "joint_states", limit_margin=0.05)
        except ValueError as exc:
            self.get_logger().warning(
                f"ignoring invalid MuJoCo joint state: {exc}",
                throttle_duration_sec=2.0,
            )
            return
        with self._state_lock:
            self._latest_state = message
            self._latest_state_wall_time = time.monotonic()

    def _tipping_callback(self, message: Bool) -> None:
        with self._state_lock:
            self._tipping_detected = bool(message.data)

    def _is_tipping_active(self) -> bool:
        if not bool(self.get_parameter("abort_on_tipping").value):
            return False
        with self._state_lock:
            return self._tipping_detected

    def _goal_callback(self, request: FollowJointTrajectory.Goal) -> GoalResponse:
        with self._goal_lock:
            if self._goal_reserved:
                self.get_logger().warning("rejecting trajectory: another goal is active")
                return GoalResponse.REJECT
            try:
                self._validate_goal(request)
            except GoalValidationError as exc:
                self.get_logger().warning(f"rejecting trajectory: {exc}")
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    @staticmethod
    def _cancel_callback(_: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _validate_goal(self, request: FollowJointTrajectory.Goal) -> None:
        trajectory = request.trajectory
        if request.multi_dof_trajectory.joint_names or request.multi_dof_trajectory.points:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "multi-DOF trajectories are not supported",
            )
        if request.component_path_tolerance or request.component_goal_tolerance:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "component tolerances are not supported",
            )
        received = list(trajectory.joint_names)
        expected = set(self._model.names)
        if len(received) != len(self._model.names) or set(received) != expected:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_JOINTS,
                "trajectory must contain exactly the 22 controlled joints",
            )
        if len(set(received)) != len(received):
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_JOINTS,
                "trajectory contains duplicate joint names",
            )
        if not trajectory.points:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "trajectory contains no points",
            )

        previous_time = -1.0
        for index, point in enumerate(trajectory.points):
            point_time = duration_seconds(point.time_from_start)
            if (
                not math.isfinite(point_time)
                or point_time < 0.0
                or point_time <= previous_time
            ):
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f"point {index} has invalid or non-increasing time_from_start",
                )
            previous_time = point_time
            self._validate_vector(point.positions, len(received), index, "positions", True)
            self._validate_vector(
                point.velocities, len(received), index, "velocities", False
            )
            self._validate_vector(
                point.accelerations, len(received), index, "accelerations", False
            )
            positions = ordered_values(
                received,
                point.positions,
                self._model.names,
                f"point {index} positions",
            )
            try:
                self._validate_positions(positions, f"point {index}")
            except ValueError as exc:
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL, str(exc)
                ) from exc

        for label, entries in (
            ("path", request.path_tolerance),
            ("goal", request.goal_tolerance),
        ):
            names = [entry.name for entry in entries]
            if len(names) != len(set(names)):
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f"a joint may have only one {label} tolerance",
                )
            invalid = sorted(set(names) - expected)
            if invalid:
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_JOINTS,
                    f"{label} tolerances reference unknown joints: {invalid}",
                )
            if any(not math.isfinite(float(entry.position)) for entry in entries):
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f"{label} tolerance contains NaN or Inf",
                )
        if duration_seconds(request.goal_time_tolerance) < 0.0:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "goal_time_tolerance must not be negative",
            )

    @staticmethod
    def _validate_vector(
        values: Sequence[float],
        size: int,
        point_index: int,
        label: str,
        required: bool,
    ) -> None:
        valid_sizes = (size,) if required else (0, size)
        if len(values) not in valid_sizes:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"point {point_index} {label} length is {len(values)}; "
                f"expected {valid_sizes}",
            )
        if not all(math.isfinite(float(value)) for value in values):
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"point {point_index} {label} contains NaN or Inf",
            )

    def _validate_positions(
        self,
        positions: Sequence[float],
        label: str,
        *,
        limit_margin: float = 1.0e-6,
    ) -> None:
        for name, value in zip(self._model.names, positions):
            limit = self._model.limits[name]
            if value < limit.lower - limit_margin or value > limit.upper + limit_margin:
                raise ValueError(
                    f"{label}: {name}={value:.6f} outside "
                    f"[{limit.lower:.6f}, {limit.upper:.6f}]"
                )

    def _execute_callback(self, goal_handle: Any) -> FollowJointTrajectory.Result:
        request = goal_handle.request
        try:
            actual_start = self._current_positions()
            if self._is_tipping_active():
                self._publish_command(actual_start, [0.0] * len(actual_start))
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    "trajectory rejected: base tipping or CoM support violation active",
                )
            samples = self._canonical_samples(request)
            start_error = max(
                abs(actual - desired)
                for actual, desired in zip(actual_start, samples[0].positions)
            )
            start_limit = float(
                self.get_parameter("start_position_tolerance_rad").value
            )
            if start_error > start_limit:
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f"trajectory start error {start_error:.6f} rad exceeds "
                    f"{start_limit:.6f} rad",
                )

            path_tolerances = self._resolve_tolerances(
                request.path_tolerance,
                float(self.get_parameter("default_path_tolerance_rad").value),
            )
            goal_tolerances = self._resolve_tolerances(
                request.goal_tolerance,
                float(self.get_parameter("default_goal_tolerance_rad").value),
            )
            goal_time_tolerance = duration_seconds(request.goal_time_tolerance)
            if goal_time_tolerance == 0.0:
                goal_time_tolerance = float(
                    self.get_parameter("default_goal_time_tolerance_sec").value
                )

            requested_start = duration_seconds(request.trajectory.header.stamp)
            now_sec = self._ros_time_sec()
            if requested_start != 0.0 and requested_start < now_sec - 1.0e-3:
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.OLD_HEADER_TIMESTAMP,
                    "trajectory header timestamp is in the past",
                )
            if not self._wait_for_start(goal_handle, requested_start):
                return self._cancel(goal_handle, "cancelled before trajectory start")

            start_ros = self._ros_time_sec()
            last_ros = start_ros
            last_ros_change_wall = time.monotonic()
            end_time = samples[-1].time_sec
            period = 1.0 / float(self.get_parameter("control_rate_hz").value)
            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    return self._cancel(goal_handle, "trajectory cancelled")
                if self._is_tipping_active():
                    actual_hold = self._current_positions()
                    self._publish_command(actual_hold, [0.0] * len(actual_hold))
                    return self._abort(
                        goal_handle,
                        FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                        "trajectory aborted: base tipping or CoM support violation detected",
                    )
                now_ros = self._ros_time_sec()
                if now_ros != last_ros:
                    last_ros = now_ros
                    last_ros_change_wall = time.monotonic()
                elif time.monotonic() - last_ros_change_wall > float(
                    self.get_parameter("simulation_clock_stall_timeout_sec").value
                ):
                    return self._abort(
                        goal_handle,
                        FollowJointTrajectory.Result.INVALID_GOAL,
                        "simulation clock stopped advancing",
                    )
                elapsed = max(0.0, now_ros - start_ros)
                desired, desired_velocity = interpolate(samples, min(elapsed, end_time))
                self._publish_command(desired, desired_velocity)
                actual = self._current_positions()
                errors = [
                    desired_value - actual_value
                    for desired_value, actual_value in zip(desired, actual)
                ]
                self._publish_feedback(
                    goal_handle, desired, actual, errors, elapsed
                )

                if elapsed < end_time:
                    violation = self._first_violation(errors, path_tolerances)
                    if violation is not None:
                        name, error, tolerance = violation
                        return self._abort(
                            goal_handle,
                            FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                            f"path tolerance violated: {name} error={error:.6f}, "
                            f"limit={tolerance:.6f}",
                        )
                else:
                    violation = self._first_violation(errors, goal_tolerances)
                    if violation is None:
                        self._latch_command(desired, period)
                        goal_handle.succeed()
                        return self._result(
                            FollowJointTrajectory.Result.SUCCESSFUL,
                            "trajectory complete",
                        )
                    if elapsed > end_time + goal_time_tolerance:
                        name, error, tolerance = violation
                        return self._abort(
                            goal_handle,
                            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                            f"goal tolerance violated: {name} error={error:.6f}, "
                            f"limit={tolerance:.6f}",
                        )
                time.sleep(period)
            return self._abort(
                goal_handle,
                FollowJointTrajectory.Result.INVALID_GOAL,
                "ROS shutdown",
            )
        except GoalValidationError as exc:
            return self._abort(goal_handle, exc.code, str(exc))
        except Exception as exc:
            self.get_logger().error(
                f"trajectory execution failed: {type(exc).__name__}: {exc}"
            )
            return self._abort(
                goal_handle,
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"executor error: {type(exc).__name__}: {exc}",
            )
        finally:
            with self._goal_lock:
                self._goal_reserved = False

    def _current_positions(self) -> list[float]:
        with self._state_lock:
            message = self._latest_state
            age = time.monotonic() - self._latest_state_wall_time
        if message is None:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "no complete MuJoCo joint state has been received",
            )
        timeout = float(self.get_parameter("joint_state_timeout_sec").value)
        if age > timeout:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"MuJoCo joint state is stale: age={age:.3f}s, limit={timeout:.3f}s",
            )
        try:
            return ordered_values(
                message.name,
                message.position,
                self._model.names,
                "joint_states",
            )
        except ValueError as exc:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL, str(exc)
            ) from exc

    def _canonical_samples(self, request: FollowJointTrajectory.Goal) -> list[Sample]:
        names = request.trajectory.joint_names
        return [
            Sample(
                time_sec=duration_seconds(point.time_from_start),
                positions=ordered_values(
                    names, point.positions, self._model.names, "trajectory positions"
                ),
                velocities=(
                    ordered_values(
                        names,
                        point.velocities,
                        self._model.names,
                        "trajectory velocities",
                    )
                    if point.velocities
                    else None
                ),
            )
            for point in request.trajectory.points
        ]

    def _wait_for_start(self, goal_handle: Any, requested_start: float) -> bool:
        if requested_start == 0.0:
            return True
        while rclpy.ok():
            remaining = requested_start - self._ros_time_sec()
            if remaining <= 0.0:
                return True
            if goal_handle.is_cancel_requested:
                return False
            time.sleep(min(0.01, remaining))
        return False

    def _resolve_tolerances(self, entries: Any, default: float) -> dict[str, float]:
        values = {name: default for name in self._model.names}
        for entry in entries:
            position = float(entry.position)
            if position < 0.0:
                values[entry.name] = math.inf
            elif position > 0.0:
                values[entry.name] = position
        return values

    def _first_violation(
        self, errors: Sequence[float], tolerances: dict[str, float]
    ) -> tuple[str, float, float] | None:
        for name, error in zip(self._model.names, errors):
            if abs(error) > tolerances[name]:
                return name, abs(error), tolerances[name]
        return None

    def _publish_command(
        self, positions: Sequence[float], velocities: Sequence[float]
    ) -> None:
        command = JointState()
        command.header.stamp = self.get_clock().now().to_msg()
        command.name = list(self._model.names)
        command.position = list(positions)
        if bool(self.get_parameter("publish_velocity_commands").value):
            command.velocity = list(velocities)
        self._command_publisher.publish(command)

    def _latch_command(self, positions: Sequence[float], period: float) -> None:
        deadline = time.monotonic() + float(
            self.get_parameter("command_latch_duration_sec").value
        )
        zeros = [0.0] * len(self._model.names)
        while rclpy.ok() and time.monotonic() < deadline:
            self._publish_command(positions, zeros)
            time.sleep(period)

    def _hold_current(self) -> None:
        try:
            positions = self._current_positions()
        except GoalValidationError:
            return
        self._publish_command(positions, [0.0] * len(positions))

    def _publish_feedback(
        self,
        goal_handle: Any,
        desired: Sequence[float],
        actual: Sequence[float],
        errors: Sequence[float],
        elapsed: float,
    ) -> None:
        feedback = FollowJointTrajectory.Feedback()
        feedback.header.stamp = self.get_clock().now().to_msg()
        feedback.joint_names = list(self._model.names)
        feedback.desired = JointTrajectoryPoint(positions=list(desired))
        feedback.actual = JointTrajectoryPoint(positions=list(actual))
        feedback.error = JointTrajectoryPoint(positions=list(errors))
        seconds = int(elapsed)
        feedback.desired.time_from_start.sec = seconds
        feedback.desired.time_from_start.nanosec = int(
            (elapsed - seconds) * 1.0e9
        )
        goal_handle.publish_feedback(feedback)

    def _ros_time_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    @staticmethod
    def _result(code: int, message: str) -> FollowJointTrajectory.Result:
        result = FollowJointTrajectory.Result()
        result.error_code = code
        result.error_string = message
        return result

    def _abort(self, goal_handle: Any, code: int, message: str):
        self.get_logger().warning(message)
        self._hold_current()
        goal_handle.abort()
        return self._result(code, message)

    def _cancel(self, goal_handle: Any, message: str):
        self.get_logger().info(message)
        self._hold_current()
        goal_handle.canceled()
        return self._result(FollowJointTrajectory.Result.SUCCESSFUL, message)


def main(args: Sequence[str] | None = None) -> None:
    """Run the simulation trajectory executor."""
    rclpy.init(args=args)
    node = TrajectoryExecutorNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
