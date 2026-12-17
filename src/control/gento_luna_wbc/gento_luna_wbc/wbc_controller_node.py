#!/usr/bin/env python3
"""ROS 2 FollowJointTrajectory server backed by a 22-DOF acceleration-level QP-WBC."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from gento_luna_trajectory_executor.joint_model import (
    JointModel,
    load_joint_model,
    ordered_values,
)
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectoryPoint

from .integrator import AntiWindupIntegrator
from .pinocchio_model import FixedBasePinocchioModel
from .qp_wbc import AccelerationQpWbc, WbcConfig
from .trajectory_sampler import TrajectorySample, interpolate_reference


def duration_seconds(message: Any) -> float:
    """Convert a ROS duration or timestamp to seconds."""
    return float(message.sec) + float(message.nanosec) * 1.0e-9


class GoalValidationError(ValueError):
    """A trajectory error carrying a FollowJointTrajectory result code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class WbcControllerNode(Node):
    """Execute FollowJointTrajectory goals through an acceleration-level QP-WBC."""

    def __init__(self) -> None:
        super().__init__("wbc_controller_node")
        exec_share = Path(get_package_share_directory("gento_luna_trajectory_executor"))
        desc_share = Path(get_package_share_directory("gento_luna_description"))
        self.declare_parameter(
            "controlled_joints_config",
            str(exec_share / "config" / "controlled_joints.yaml"),
        )
        self.declare_parameter(
            "urdf_path", str(desc_share / "urdf" / "gento_luna.urdf")
        )
        self.declare_parameter("control_rate_hz", 500.0)
        self.declare_parameter("feedback_rate_hz", 100.0)
        self.declare_parameter("acc_filter_alpha", 0.25)
        self.declare_parameter("joint_state_timeout_sec", 0.5)
        self.declare_parameter("start_position_tolerance_rad", 0.05)
        self.declare_parameter("default_path_tolerance_rad", 0.18)
        self.declare_parameter("default_goal_tolerance_rad", 0.03)
        self.declare_parameter("default_goal_time_tolerance_sec", 1.5)
        self.declare_parameter("simulation_clock_stall_timeout_sec", 5.0)
        self.declare_parameter("command_latch_duration_sec", 0.10)
        self.declare_parameter("abort_on_tipping", True)
        self.declare_parameter("publish_feedforward_effort", True)
        self.declare_parameter("use_direct_reference_command", True)
        self.declare_parameter("track_kp", 0.0)
        self.declare_parameter("track_kd", 0.0)
        self.declare_parameter("weight_track", 100.0)
        self.declare_parameter("weight_jerk", 2.0)
        self.declare_parameter("weight_body", 15.0)
        self.declare_parameter("weight_head", 20.0)
        self.declare_parameter("max_joint_acc_radps2", 12.0)
        self.declare_parameter("position_horizon_sec", 0.15)
        self.declare_parameter("torque_margin_ratio", 0.15)
        self.declare_parameter("torque_slack_weight", 50000.0)
        self.declare_parameter("enable_com_constraint", True)
        self.declare_parameter(
            "com_support_bounds_m", [-0.23, 0.23, -0.205, 0.205]
        )
        self.declare_parameter("com_margin_m", 0.015)
        self.declare_parameter("com_horizon_sec", 0.20)
        self.declare_parameter("com_slack_weight", 20000.0)
        self.declare_parameter("integrator_max_pos_error_rad", 0.05)
        self.declare_parameter("integrator_max_vel_error_radps", 0.50)
        self._validate_parameters()

        urdf_path = self.get_parameter("urdf_path").value
        self._model: JointModel = load_joint_model(
            self.get_parameter("controlled_joints_config").value,
            urdf_path,
        )
        self._pin_model = FixedBasePinocchioModel(urdf_path, self._model.names)
        bounds = [float(v) for v in self.get_parameter("com_support_bounds_m").value]
        dt_sec = 1.0 / float(self.get_parameter("control_rate_hz").value)
        wbc_cfg = WbcConfig(
            dt_sec=dt_sec,
            track_kp=float(self.get_parameter("track_kp").value),
            track_kd=float(self.get_parameter("track_kd").value),
            weight_track=float(self.get_parameter("weight_track").value),
            weight_jerk=float(self.get_parameter("weight_jerk").value),
            weight_body=float(self.get_parameter("weight_body").value),
            weight_head=float(self.get_parameter("weight_head").value),
            max_joint_acc_radps2=float(
                self.get_parameter("max_joint_acc_radps2").value
            ),
            position_horizon_sec=float(
                self.get_parameter("position_horizon_sec").value
            ),
            torque_margin_ratio=float(
                self.get_parameter("torque_margin_ratio").value
            ),
            enable_com_constraint=bool(
                self.get_parameter("enable_com_constraint").value
            ),
            com_support_bounds_m=(bounds[0], bounds[1], bounds[2], bounds[3]),
            com_margin_m=float(self.get_parameter("com_margin_m").value),
            com_horizon_sec=float(self.get_parameter("com_horizon_sec").value),
            com_slack_weight=float(self.get_parameter("com_slack_weight").value),
        )
        self._wbc = AccelerationQpWbc(
            self._pin_model.joint_names,
            self._pin_model.q_min,
            self._pin_model.q_max,
            self._pin_model.v_max,
            self._pin_model.tau_max,
            wbc_cfg,
        )
        self._integrator = AntiWindupIntegrator(
            self._pin_model.q_min,
            self._pin_model.q_max,
            self._pin_model.v_max,
            max_pos_error_rad=float(
                self.get_parameter("integrator_max_pos_error_rad").value
            ),
            max_vel_error_radps=float(
                self.get_parameter("integrator_max_vel_error_radps").value
            ),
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
        tipping_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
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
            f"acceleration-level QP-WBC controller ready: joints={len(self._model.names)}, "
            f"rate={self.get_parameter('control_rate_hz').value} Hz, "
            f"direct_ref={bool(self.get_parameter('use_direct_reference_command').value)}, "
            f"com_constraint={wbc_cfg.enable_com_constraint}, "
            f"ff_effort={bool(self.get_parameter('publish_feedforward_effort').value)}"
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
            "max_joint_acc_radps2",
            "position_horizon_sec",
            "com_horizon_sec",
            "integrator_max_pos_error_rad",
            "integrator_max_vel_error_radps",
        )
        for name in positive:
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")
        bounds = [float(v) for v in self.get_parameter("com_support_bounds_m").value]
        if len(bounds) != 4 or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise ValueError(
                "parameter 'com_support_bounds_m' must be [xmin, xmax, ymin, ymax]"
            )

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
            self._validate_positions(positions, "joint_states", limit_margin=0.05)
        except ValueError as exc:
            self.get_logger().warning(
                f"ignoring invalid joint state: {exc}", throttle_duration_sec=2.0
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
        received = list(trajectory.joint_names)
        expected = set(self._model.names)
        if len(received) != len(self._model.names) or set(received) != expected:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_JOINTS,
                "trajectory must contain exactly the 22 controlled joints",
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
            if len(point.positions) != len(received):
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f"point {index} positions length mismatch",
                )
            positions = ordered_values(
                received, point.positions, self._model.names, f"point {index} positions"
            )
            try:
                self._validate_positions(positions, f"point {index}")
            except ValueError as exc:
                raise GoalValidationError(
                    FollowJointTrajectory.Result.INVALID_GOAL, str(exc)
                ) from exc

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

    def _current_state(self) -> tuple[np.ndarray, np.ndarray]:
        timeout = float(self.get_parameter("joint_state_timeout_sec").value)
        with self._state_lock:
            state = self._latest_state
            stamp = self._latest_state_wall_time
        if state is None:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                "no joint_states received yet",
            )
        if time.monotonic() - stamp > timeout:
            raise GoalValidationError(
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"joint_states are stale (> {timeout:.2f} s)",
            )
        positions = np.asarray(
            ordered_values(state.name, state.position, self._model.names, "joint_states"),
            dtype=float,
        )
        if len(state.velocity) == len(state.name):
            velocities = np.asarray(
                ordered_values(
                    state.name, state.velocity, self._model.names, "joint_states.velocity"
                ),
                dtype=float,
            )
        else:
            velocities = np.zeros_like(positions)
        return positions, velocities

    def _canonical_samples(
        self, request: FollowJointTrajectory.Goal
    ) -> list[TrajectorySample]:
        received = list(request.trajectory.joint_names)
        samples: list[TrajectorySample] = []
        for index, point in enumerate(request.trajectory.points):
            pos = np.asarray(
                ordered_values(
                    received, point.positions, self._model.names, f"point {index}"
                ),
                dtype=float,
            )
            vel = (
                np.asarray(
                    ordered_values(
                        received,
                        point.velocities,
                        self._model.names,
                        f"point {index} velocities",
                    ),
                    dtype=float,
                )
                if len(point.velocities) == len(received)
                else None
            )
            acc = (
                np.asarray(
                    ordered_values(
                        received,
                        point.accelerations,
                        self._model.names,
                        f"point {index} accelerations",
                    ),
                    dtype=float,
                )
                if len(point.accelerations) == len(received)
                else None
            )
            samples.append(
                TrajectorySample(
                    time_sec=duration_seconds(point.time_from_start),
                    positions=pos,
                    velocities=vel,
                    accelerations=acc,
                )
            )
        return samples

    def _resolve_tolerances(
        self, entries: Sequence[Any], default_value: float
    ) -> list[float]:
        values = [default_value] * len(self._model.names)
        for entry in entries:
            idx = self._model.names.index(entry.name)
            pos_tol = float(entry.position)
            if pos_tol > 0.0:
                values[idx] = pos_tol
        return values

    def _first_violation(
        self, errors: Sequence[float], tolerances: Sequence[float]
    ) -> tuple[str, float, float] | None:
        for name, err, tol in zip(self._model.names, errors, tolerances):
            if abs(err) > tol:
                return name, abs(err), tol
        return None

    def _ros_time_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1.0e-9

    def _publish_command(
        self,
        positions: Sequence[float],
        velocities: Sequence[float],
        efforts: Sequence[float] | None = None,
    ) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._model.names)
        msg.position = [float(v) for v in positions]
        msg.velocity = [float(v) for v in velocities]
        if efforts is not None and bool(
            self.get_parameter("publish_feedforward_effort").value
        ):
            msg.effort = [float(v) for v in efforts]
        self._command_publisher.publish(msg)

    def _publish_feedback(
        self,
        goal_handle: Any,
        desired: np.ndarray,
        actual: np.ndarray,
        errors: np.ndarray,
        elapsed: float,
    ) -> None:
        fb = FollowJointTrajectory.Feedback()
        fb.header.stamp = self.get_clock().now().to_msg()
        fb.joint_names = list(self._model.names)
        fb.desired = JointTrajectoryPoint(positions=desired.tolist())
        fb.actual = JointTrajectoryPoint(positions=actual.tolist())
        fb.error = JointTrajectoryPoint(positions=errors.tolist())
        sec = int(math.floor(max(0.0, elapsed)))
        nsec = int(round((max(0.0, elapsed) - sec) * 1.0e9))
        if nsec == 1_000_000_000:
            sec += 1
            nsec = 0
        fb.desired.time_from_start.sec = sec
        fb.desired.time_from_start.nanosec = nsec
        goal_handle.publish_feedback(fb)

    def _hold_safe(self, q_hold: np.ndarray) -> None:
        zeros = np.zeros_like(q_hold)
        dyn = self._pin_model.update(q_hold, zeros)
        self._publish_command(q_hold, zeros, dyn.nonlinear_effects)

    def _latch_hold(self, desired: np.ndarray, period: float) -> None:
        latch_sec = float(self.get_parameter("command_latch_duration_sec").value)
        deadline = time.monotonic() + latch_sec
        zeros = np.zeros_like(desired)
        while rclpy.ok() and time.monotonic() < deadline:
            dyn = self._pin_model.update(desired, zeros)
            self._publish_command(desired, zeros, dyn.nonlinear_effects)
            time.sleep(period)

    @staticmethod
    def _result(code: int, message: str) -> FollowJointTrajectory.Result:
        res = FollowJointTrajectory.Result()
        res.error_code = code
        res.error_string = message
        return res

    def _abort(
        self, goal_handle: Any, code: int, message: str
    ) -> FollowJointTrajectory.Result:
        self.get_logger().error(message)
        goal_handle.abort()
        return self._result(code, message)

    def _cancel(
        self, goal_handle: Any, message: str
    ) -> FollowJointTrajectory.Result:
        self.get_logger().info(message)
        goal_handle.canceled()
        return self._result(FollowJointTrajectory.Result.SUCCESSFUL, message)

    def _execute_callback(self, goal_handle: Any) -> FollowJointTrajectory.Result:
        request = goal_handle.request
        try:
            q_start, v_start = self._current_state()
            if self._is_tipping_active():
                self._hold_safe(q_start)
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    "trajectory rejected: base tipping or CoM support violation active",
                )
            samples = self._canonical_samples(request)
            start_error = float(np.max(np.abs(q_start - samples[0].positions)))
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

            self._wbc.reset()
            self._integrator.reset(q_start, v_start)

            start_ros = self._ros_time_sec()
            last_ros = start_ros
            last_ros_change_wall = time.monotonic()
            end_time = samples[-1].time_sec
            control_rate = float(self.get_parameter("control_rate_hz").value)
            feedback_rate = max(
                1.0, float(self.get_parameter("feedback_rate_hz").value)
            )
            feedback_stride = max(1, int(round(control_rate / feedback_rate)))
            acc_alpha = max(
                0.01, min(1.0, float(self.get_parameter("acc_filter_alpha").value))
            )
            ddq_filtered = np.zeros_like(q_start)
            period = 1.0 / control_rate
            next_tick_wall = time.monotonic()
            max_solve_ms = 0.0
            max_tau_ratio = 0.0
            qp_fallbacks = 0
            ticks = 0

            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    q_now, _ = self._current_state()
                    self._hold_safe(q_now)
                    return self._cancel(goal_handle, "trajectory cancelled")
                if self._is_tipping_active():
                    q_now, _ = self._current_state()
                    self._hold_safe(q_now)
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
                q_ref, dq_ref, ddq_ref_raw = interpolate_reference(
                    samples, min(elapsed, end_time)
                )
                ddq_filtered = acc_alpha * ddq_ref_raw + (1.0 - acc_alpha) * ddq_filtered
                q_meas, v_meas = self._current_state()
                dyn = self._pin_model.update(q_meas, v_meas)
                wbc_res = self._wbc.solve(
                    q_meas, v_meas, q_ref, dq_ref, ddq_filtered, dyn
                )
                if bool(self.get_parameter("use_direct_reference_command").value):
                    q_cmd, v_cmd = q_ref, dq_ref
                else:
                    q_cmd, v_cmd = self._integrator.step(
                        wbc_res.qdd, period, q_meas, v_meas
                    )
                self._publish_command(q_cmd, v_cmd, wbc_res.tau_ff)

                ticks += 1
                max_solve_ms = max(max_solve_ms, wbc_res.solve_time_ms)
                max_tau_ratio = max(max_tau_ratio, wbc_res.max_torque_ratio)
                if not wbc_res.solved:
                    qp_fallbacks += 1

                errors = q_ref - q_meas
                if ticks % feedback_stride == 0:
                    self._publish_feedback(goal_handle, q_ref, q_meas, errors, elapsed)

                if elapsed < end_time:
                    violation = self._first_violation(errors.tolist(), path_tolerances)
                    if violation is not None:
                        name, err, tol = violation
                        self._hold_safe(q_meas)
                        return self._abort(
                            goal_handle,
                            FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                            f"path tolerance violated: {name} error={err:.6f}, limit={tol:.6f}",
                        )
                else:
                    violation = self._first_violation(errors.tolist(), goal_tolerances)
                    if violation is None:
                        self._latch_hold(q_ref, period)
                        self.get_logger().info(
                            f"QP-WBC trajectory complete: ticks={ticks}, "
                            f"max_solve_ms={max_solve_ms:.2f}, "
                            f"max_torque_ratio={max_tau_ratio:.2f}, "
                            f"qp_fallbacks={qp_fallbacks}"
                        )
                        goal_handle.succeed()
                        return self._result(
                            FollowJointTrajectory.Result.SUCCESSFUL,
                            "QP-WBC trajectory complete",
                        )
                    if elapsed > end_time + goal_time_tolerance:
                        name, err, tol = violation
                        self._hold_safe(q_meas)
                        return self._abort(
                            goal_handle,
                            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                            f"goal tolerance violated: {name} error={err:.6f}, limit={tol:.6f}",
                        )
                next_tick_wall += period
                sleep_sec = next_tick_wall - time.monotonic()
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
                elif sleep_sec < -period:
                    next_tick_wall = time.monotonic()

            return self._abort(
                goal_handle,
                FollowJointTrajectory.Result.INVALID_GOAL,
                "ROS shutdown",
            )
        except GoalValidationError as exc:
            return self._abort(goal_handle, exc.code, str(exc))
        except Exception as exc:
            self.get_logger().error(
                f"QP-WBC execution failed: {type(exc).__name__}: {exc}"
            )
            return self._abort(
                goal_handle,
                FollowJointTrajectory.Result.INVALID_GOAL,
                f"WBC error: {type(exc).__name__}: {exc}",
            )
        finally:
            with self._goal_lock:
                self._goal_reserved = False


def main(args: Sequence[str] | None = None) -> None:
    """Run the acceleration-level QP-WBC controller node."""
    rclpy.init(args=args)
    node = WbcControllerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
