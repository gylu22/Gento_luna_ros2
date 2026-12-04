"""ROS 2 Action server backed by the CuRobo v2 adapter."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from gento_luna_interfaces.action import PlanWholeBody
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState as JointStateMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .backend import CuroboBackend, PlannerOptions
from .config import load_joint_name_map


class RequestError(ValueError):
    """A client error with a stable action result code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def duration_from_seconds(seconds: float) -> Duration:
    """Convert finite non-negative seconds to a normalized ROS duration."""
    value = max(0.0, float(seconds))
    sec = int(math.floor(value))
    nanosec = int(round((value - sec) * 1.0e9))
    if nanosec == 1_000_000_000:
        sec += 1
        nanosec = 0
    return Duration(sec=sec, nanosec=nanosec)


class CuroboPlannerNode(Node):
    """Serve collision-checked plans without executing them."""

    def __init__(self) -> None:
        super().__init__("curobo_planner_node")
        share = Path(get_package_share_directory("gento_luna_curobo"))
        self.declare_parameter("robot_config", str(share / "config" / "gento_luna.yml"))
        self.declare_parameter("world_config", str(share / "config" / "world_scene.yml"))
        self.declare_parameter(
            "joint_name_map", str(share / "config" / "joint_name_map.yml")
        )
        self.declare_parameter("state_timeout_sec", 0.5)
        self.declare_parameter("default_max_attempts", 5)
        self.declare_parameter("maximum_max_attempts", 20)
        self.declare_parameter("position_tolerance_m", 0.005)
        self.declare_parameter("orientation_tolerance_rad", 0.05)
        self.declare_parameter("interpolation_dt_sec", 0.025)
        self.declare_parameter("num_ik_seeds", 0)
        self.declare_parameter("num_trajopt_seeds", 0)
        self.declare_parameter("random_seed", 123)
        self.declare_parameter("use_cuda_graph", True)
        self.declare_parameter("warmup", True)
        self.declare_parameter("warmup_iterations", 5)

        self._validate_parameters()

        robot_config = Path(self.get_parameter("robot_config").value)
        world_config = Path(self.get_parameter("world_config").value)
        name_map_path = Path(self.get_parameter("joint_name_map").value)
        self._position_tolerance = float(
            self.get_parameter("position_tolerance_m").value
        )
        self._orientation_tolerance = float(
            self.get_parameter("orientation_tolerance_rad").value
        )

        def optional_positive(name: str) -> int | None:
            value = int(self.get_parameter(name).value)
            return value if value > 0 else None

        options = PlannerOptions(
            num_ik_seeds=optional_positive("num_ik_seeds"),
            num_trajopt_seeds=optional_positive("num_trajopt_seeds"),
            random_seed=int(self.get_parameter("random_seed").value),
            position_tolerance=self._position_tolerance,
            orientation_tolerance=self._orientation_tolerance,
            interpolation_dt=float(self.get_parameter("interpolation_dt_sec").value),
            use_cuda_graph=bool(self.get_parameter("use_cuda_graph").value),
        )
        self.get_logger().info("creating persistent CuRobo v2 MotionPlanner")
        self._backend = CuroboBackend(robot_config, world_config, options)
        self._name_map = load_joint_name_map(name_map_path, self._backend.contract)
        self._ros_joint_names = self._name_map.to_ros(self._backend.joint_names)
        self._base_link = self._backend.contract.base_link
        if bool(self.get_parameter("warmup").value):
            iterations = int(self.get_parameter("warmup_iterations").value)
            self.get_logger().info(f"warming up CuRobo ({iterations} iterations)")
            self._backend.warmup(enable_graph=True, iterations=iterations)

        self._state_lock = threading.Lock()
        self._planning_lock = threading.Lock()
        self._latest_positions: list[float] | None = None
        self._latest_state_time = 0.0
        callback_group = ReentrantCallbackGroup()
        self._joint_state_subscription = self.create_subscription(
            JointStateMsg,
            "joint_states",
            self._joint_state_callback,
            qos_profile_sensor_data,
            callback_group=callback_group,
        )
        self._action_server = ActionServer(
            self,
            PlanWholeBody,
            "plan_whole_body",
            execute_callback=self._execute,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=callback_group,
        )
        self.get_logger().info(
            f"planner ready: base={self._base_link}, "
            f"dof={len(self._ros_joint_names)}, tools={self._backend.tool_frames}, "
            f"ik_seeds={self._backend.num_ik_seeds}, "
            f"trajopt_seeds={self._backend.num_trajopt_seeds}"
        )

    def _validate_parameters(self) -> None:
        positive_parameters = (
            "state_timeout_sec",
            "position_tolerance_m",
            "orientation_tolerance_rad",
            "interpolation_dt_sec",
        )
        for name in positive_parameters:
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")

        default_attempts = int(self.get_parameter("default_max_attempts").value)
        maximum_attempts = int(self.get_parameter("maximum_max_attempts").value)
        if default_attempts <= 0 or maximum_attempts < default_attempts:
            raise ValueError(
                "default_max_attempts must be positive and no greater than "
                "maximum_max_attempts"
            )
        for name in ("num_ik_seeds", "num_trajopt_seeds"):
            if int(self.get_parameter(name).value) < 0:
                raise ValueError(f"parameter {name!r} must be non-negative")
        if int(self.get_parameter("random_seed").value) < 0:
            raise ValueError("parameter 'random_seed' must be non-negative")
        if int(self.get_parameter("warmup_iterations").value) <= 0:
            raise ValueError("parameter 'warmup_iterations' must be positive")

    def _goal_callback(self, request: PlanWholeBody.Goal) -> GoalResponse:
        if request.goal_type not in (
            PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE,
            PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE,
        ):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    @staticmethod
    def _cancel_callback(_: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _joint_state_callback(self, message: JointStateMsg) -> None:
        try:
            positions = self._ordered_positions(message, "joint_states")
        except RequestError:
            return
        with self._state_lock:
            self._latest_positions = positions
            self._latest_state_time = time.monotonic()

    def _ordered_positions(self, message: JointStateMsg, label: str) -> list[float]:
        if len(message.name) != len(message.position):
            raise RequestError(
                PlanWholeBody.Result.START_STATE_INCOMPLETE,
                f"{label} name and position lengths differ",
            )
        if len(set(message.name)) != len(message.name):
            raise RequestError(
                PlanWholeBody.Result.START_STATE_INCOMPLETE,
                f"{label} contains duplicate joint names",
            )
        values = dict(zip(message.name, message.position))
        missing = [name for name in self._ros_joint_names if name not in values]
        if missing:
            raise RequestError(
                PlanWholeBody.Result.START_STATE_INCOMPLETE,
                f"{label} is missing active joints: {missing}",
            )
        result = [float(values[name]) for name in self._ros_joint_names]
        if not all(math.isfinite(value) for value in result):
            raise RequestError(
                PlanWholeBody.Result.START_STATE_INCOMPLETE,
                f"{label} contains non-finite positions",
            )
        return result

    def _start_positions(self, request: PlanWholeBody.Goal) -> list[float]:
        if not request.use_current_state:
            return self._ordered_positions(request.start_state, "start_state")
        with self._state_lock:
            positions = None if self._latest_positions is None else list(
                self._latest_positions
            )
            age = time.monotonic() - self._latest_state_time
        if positions is None:
            raise RequestError(
                PlanWholeBody.Result.START_STATE_UNAVAILABLE,
                "no complete joint state has been received",
            )
        timeout = float(self.get_parameter("state_timeout_sec").value)
        if age > timeout:
            raise RequestError(
                PlanWholeBody.Result.START_STATE_STALE,
                f"latest complete joint state is {age:.3f}s old",
            )
        return positions

    @staticmethod
    def _feedback(stage: int, message: str, progress: float):
        feedback = PlanWholeBody.Feedback()
        feedback.stage = stage
        feedback.stage_message = message
        feedback.progress = progress
        return feedback

    def _attempts(self, requested: int) -> int:
        default = int(self.get_parameter("default_max_attempts").value)
        maximum = int(self.get_parameter("maximum_max_attempts").value)
        return min(maximum, default if requested == 0 else int(requested))

    def _validate_tolerance(self, goal: Any) -> None:
        position = float(goal.position_tolerance)
        orientation = float(goal.orientation_tolerance)
        if not math.isfinite(position) or position < self._position_tolerance:
            raise RequestError(
                PlanWholeBody.Result.INVALID_REQUEST,
                f"{goal.link_name} position tolerance must be at least "
                f"{self._position_tolerance}",
            )
        if not math.isfinite(orientation) or orientation < self._orientation_tolerance:
            raise RequestError(
                PlanWholeBody.Result.INVALID_REQUEST,
                f"{goal.link_name} orientation tolerance must be at least "
                f"{self._orientation_tolerance}",
            )

    def _pose_targets(
        self, request: PlanWholeBody.Goal, start: Sequence[float]
    ) -> dict[str, list[float]]:
        target_names = [goal.link_name for goal in request.tool_goals]
        hold_names = list(request.hold_links)
        if len(set(target_names)) != len(target_names) or len(set(hold_names)) != len(
            hold_names
        ):
            raise RequestError(
                PlanWholeBody.Result.INVALID_REQUEST,
                "tool_goals and hold_links must not contain duplicates",
            )
        overlap = set(target_names) & set(hold_names)
        if overlap:
            raise RequestError(
                PlanWholeBody.Result.INVALID_REQUEST,
                f"links cannot be both targeted and held: {sorted(overlap)}",
            )
        expected = set(self._backend.tool_frames)
        supplied = set(target_names) | set(hold_names)
        if supplied != expected:
            raise RequestError(
                PlanWholeBody.Result.INVALID_REQUEST,
                "tool request must target or hold both Finger TCPs; "
                f"expected={sorted(expected)}, supplied={sorted(supplied)}",
            )

        targets = self._backend.compute_tool_poses(start)
        for goal in request.tool_goals:
            self._validate_tolerance(goal)
            if goal.pose.header.frame_id != self._base_link:
                raise RequestError(
                    PlanWholeBody.Result.INVALID_REQUEST,
                    f"{goal.link_name} pose frame must be {self._base_link!r}",
                )
            pose = goal.pose.pose
            values = [
                pose.position.x,
                pose.position.y,
                pose.position.z,
                pose.orientation.w,
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
            ]
            if not all(math.isfinite(float(value)) for value in values):
                raise RequestError(
                    PlanWholeBody.Result.INVALID_REQUEST,
                    f"{goal.link_name} pose contains non-finite values",
                )
            norm = math.sqrt(sum(float(value) ** 2 for value in values[3:]))
            if norm < 1.0e-9:
                raise RequestError(
                    PlanWholeBody.Result.INVALID_REQUEST,
                    f"{goal.link_name} quaternion has zero norm",
                )
            targets[goal.link_name] = list(values[:3]) + [
                float(value) / norm for value in values[3:]
            ]
        return targets

    def _trajectory_message(self, result: Any) -> JointTrajectory:
        trajectory = self._backend.interpolated_plan(result)
        names = list(trajectory.joint_names or self._backend.joint_names)
        missing = [name for name in self._backend.joint_names if name not in names]
        if missing:
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"CuRobo trajectory is missing joints: {missing}",
            )
        indices = [names.index(name) for name in self._backend.joint_names]
        positions = trajectory.position.reshape(-1, trajectory.position.shape[-1])
        if positions.shape[0] < 2:
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                "CuRobo trajectory contains fewer than two points",
            )
        positions = positions[:, indices]
        if not bool(positions.isfinite().all().item()):
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                "CuRobo trajectory contains non-finite positions",
            )
        dt_value = trajectory.dt
        dt = float(dt_value.reshape(-1)[0].item()) if hasattr(
            dt_value, "reshape"
        ) else float(dt_value)
        if not math.isfinite(dt) or dt <= 0.0:
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"CuRobo trajectory has invalid dt={dt}",
            )

        def derivative(value: Any):
            if value is None:
                return None
            flat = value.reshape(-1, value.shape[-1])
            return flat[:, indices] if flat.shape[1] == len(names) else None

        velocity = derivative(trajectory.velocity)
        acceleration = derivative(trajectory.acceleration)
        message = JointTrajectory()
        message.joint_names = list(self._ros_joint_names)
        for index in range(positions.shape[0]):
            point = JointTrajectoryPoint()
            point.positions = positions[index].detach().cpu().tolist()
            if velocity is not None:
                point.velocities = velocity[index].detach().cpu().tolist()
            if acceleration is not None:
                point.accelerations = acceleration[index].detach().cpu().tolist()
            point.time_from_start = duration_from_seconds(index * dt)
            message.points.append(point)
        return message

    @staticmethod
    def _quaternion_error_rad(
        expected: Sequence[float], actual: Sequence[float]
    ) -> float:
        dot = abs(sum(float(a) * float(b) for a, b in zip(expected, actual)))
        return 2.0 * math.acos(min(1.0, max(-1.0, dot)))

    def _validate_pose_endpoint(
        self,
        request: PlanWholeBody.Goal,
        targets: dict[str, list[float]],
        trajectory: JointTrajectory,
    ) -> None:
        """Reject a successful result whose final FK misses its TCP goals."""
        final_positions = list(trajectory.points[-1].positions)
        actual = self._backend.compute_tool_poses(final_positions)
        requested_tolerances = {
            goal.link_name: (
                float(goal.position_tolerance),
                float(goal.orientation_tolerance),
            )
            for goal in request.tool_goals
        }
        for link_name in self._backend.tool_frames:
            target = targets[link_name]
            reached = actual[link_name]
            position_error = math.sqrt(
                sum(
                    (float(reached[index]) - float(target[index])) ** 2
                    for index in range(3)
                )
            )
            orientation_error = self._quaternion_error_rad(
                target[3:], reached[3:]
            )
            position_tolerance, orientation_tolerance = requested_tolerances.get(
                link_name,
                (self._position_tolerance, self._orientation_tolerance),
            )
            self.get_logger().info(
                f"terminal FK {link_name}: position_error_m="
                f"{position_error:.6f}, orientation_error_rad="
                f"{orientation_error:.6f}"
            )
            if (
                position_error > position_tolerance
                or orientation_error > orientation_tolerance
            ):
                raise RequestError(
                    PlanWholeBody.Result.TRAJECTORY_INVALID,
                    f"terminal FK misses {link_name}: position_error_m="
                    f"{position_error:.6f} (limit {position_tolerance:.6f}), "
                    f"orientation_error_rad={orientation_error:.6f} "
                    f"(limit {orientation_tolerance:.6f})",
                )

    def _log_trajectory_summary(self, trajectory: JointTrajectory) -> None:
        first = trajectory.points[0].positions
        maximum_joint_delta = max(
            abs(float(point.positions[index]) - float(first[index]))
            for point in trajectory.points
            for index in range(len(first))
        )
        duration = trajectory.points[-1].time_from_start
        duration_sec = float(duration.sec) + float(duration.nanosec) * 1.0e-9
        self.get_logger().info(
            f"trajectory summary: points={len(trajectory.points)}, "
            f"duration_sec={duration_sec:.3f}, "
            f"maximum_joint_delta_rad={maximum_joint_delta:.6f}"
        )

    def _failure(self, goal_handle: Any, code: int, message: str):
        result = PlanWholeBody.Result()
        result.error_code = code
        result.message = message
        result.attempts = self._backend.last_planning_attempts
        if code == PlanWholeBody.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _execute(self, goal_handle: Any):
        if not self._planning_lock.acquire(blocking=False):
            return self._failure(
                goal_handle,
                PlanWholeBody.Result.BUSY,
                "another planning request is active",
            )
        started = time.monotonic()
        try:
            request = goal_handle.request
            goal_handle.publish_feedback(
                self._feedback(
                    PlanWholeBody.Feedback.STAGE_VALIDATING_REQUEST,
                    "validating request",
                    0.1,
                )
            )
            start = self._start_positions(request)
            attempts = self._attempts(request.max_attempts)
            if goal_handle.is_cancel_requested:
                return self._failure(
                    goal_handle, PlanWholeBody.Result.CANCELLED, "request cancelled"
                )
            goal_handle.publish_feedback(
                self._feedback(
                    PlanWholeBody.Feedback.STAGE_PLANNING,
                    "running CuRobo",
                    0.35,
                )
            )
            pose_targets = None
            if request.goal_type == PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE:
                goal = self._ordered_positions(
                    request.goal_joint_state, "goal_joint_state"
                )
                planner_result = self._backend.plan_cspace(
                    start, goal, max_attempts=attempts
                )
            else:
                pose_targets = self._pose_targets(request, start)
                planner_result = self._backend.plan_pose(
                    start, pose_targets, max_attempts=attempts
                )
            if goal_handle.is_cancel_requested:
                return self._failure(
                    goal_handle, PlanWholeBody.Result.CANCELLED, "request cancelled"
                )
            if not self._backend.succeeded(planner_result):
                return self._failure(
                    goal_handle,
                    PlanWholeBody.Result.PLANNING_FAILED,
                    "CuRobo did not find a valid trajectory",
                )
            goal_handle.publish_feedback(
                self._feedback(
                    PlanWholeBody.Feedback.STAGE_VALIDATING_TRAJECTORY,
                    "converting and validating trajectory",
                    0.85,
                )
            )
            trajectory = self._trajectory_message(planner_result)
            self._log_trajectory_summary(trajectory)
            if pose_targets is not None:
                self._validate_pose_endpoint(request, pose_targets, trajectory)
            result = PlanWholeBody.Result()
            result.success = True
            result.error_code = PlanWholeBody.Result.SUCCESS
            result.message = "planning succeeded"
            result.trajectory = trajectory
            result.planning_time = duration_from_seconds(time.monotonic() - started)
            result.attempts = self._backend.last_planning_attempts
            goal_handle.publish_feedback(
                self._feedback(
                    PlanWholeBody.Feedback.STAGE_COMPLETE,
                    "complete",
                    1.0,
                )
            )
            goal_handle.succeed()
            return result
        except RequestError as exc:
            return self._failure(goal_handle, exc.code, str(exc))
        except Exception as exc:
            self.get_logger().error(f"planning request failed: {exc}")
            return self._failure(
                goal_handle, PlanWholeBody.Result.INTERNAL_ERROR, str(exc)
            )
        finally:
            self._planning_lock.release()

    def destroy_node(self) -> bool:
        self._action_server.destroy()
        self._backend.close()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    """Run the planner with concurrent subscription and action callbacks."""
    rclpy.init(args=args)
    node = CuroboPlannerNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
