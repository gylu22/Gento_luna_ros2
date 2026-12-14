"""ROS 2 Action server backed by the CuRobo v2 adapter."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from gento_luna_interfaces.action import (
    PlanCartesianPath,
    PlanGraspMotion,
    PlanWholeBody,
)
from gento_luna_interfaces.msg import SceneObjectStateArray
from gento_luna_interfaces.srv import UpdateObjectAttachment
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState as JointStateMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .backend import ComSupportOptions, CuroboBackend, PlannerOptions
from .config import load_joint_name_map
from .planner_diagnostics import (
    PlannerTelemetry,
    TrajectoryMetrics,
    pose_error,
    quaternion_error_rad,
    trajectory_metrics,
)
from .posture_aware_ik import PostureAwareOptions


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
        description_share = Path(
            get_package_share_directory("gento_luna_description")
        )
        self.declare_parameter("robot_config", str(share / "config" / "gento_luna.yml"))
        self.declare_parameter(
            "world_config", str(description_share / "config" / "world_scene.yml")
        )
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
        self.declare_parameter("minimum_trajectory_motion_rad", 0.001)
        self.declare_parameter("trajectory_start_tolerance_rad", 0.02)
        self.declare_parameter("joint_goal_tolerance_rad", 0.01)
        self.declare_parameter("single_arm_posture_aware", True)
        self.declare_parameter("single_arm_ik_candidates", 32)
        self.declare_parameter("inactive_arm_max_delta_rad", 0.35)
        self.declare_parameter("inactive_arm_distance_weight", 10.0)
        self.declare_parameter("free_arm_plan_trials", 2)
        self.declare_parameter("free_arm_motion_weight", 10.0)
        self.declare_parameter("body_distance_weight", 5.0)
        self.declare_parameter("head_distance_weight", 10.0)
        self.declare_parameter("posture_aware_pose_fallback", True)
        self.declare_parameter("scene_update_position_epsilon_m", 0.0001)
        self.declare_parameter("scene_update_orientation_epsilon_rad", 0.001)
        self.declare_parameter("attachment_lock_timeout_sec", 0.5)
        self.declare_parameter("use_cuda_graph", True)
        self.declare_parameter("warmup", True)
        self.declare_parameter("warmup_iterations", 5)
        self.declare_parameter("maximum_cartesian_waypoints", 72)
        self.declare_parameter("cartesian_outer_iterations", 4)
        self.declare_parameter("maximum_grasp_candidates", 16)
        self.declare_parameter(
            "left_grasp_contact_links", ["Arm_L10_Link", "Arm_L11_Link"]
        )
        self.declare_parameter(
            "right_grasp_contact_links", ["Arm_R10_Link", "Arm_R11_Link"]
        )
        self.declare_parameter("enable_com_support", False)
        self.declare_parameter(
            "com_support_bounds_m", [-0.23, 0.23, -0.205, 0.205]
        )
        self.declare_parameter("com_support_margin_m", 0.05)
        self.declare_parameter("com_support_constraint_margin_m", 0.03)
        self.declare_parameter("com_support_weight", 100.0)
        self.declare_parameter("com_support_center_weight", 1.0)
        self.declare_parameter("com_support_constraint_weight", 100.0)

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
        self._minimum_trajectory_motion = float(
            self.get_parameter("minimum_trajectory_motion_rad").value
        )
        self._trajectory_start_tolerance = float(
            self.get_parameter("trajectory_start_tolerance_rad").value
        )
        self._joint_goal_tolerance = float(
            self.get_parameter("joint_goal_tolerance_rad").value
        )
        self._scene_position_epsilon = float(
            self.get_parameter("scene_update_position_epsilon_m").value
        )
        self._scene_orientation_epsilon = float(
            self.get_parameter("scene_update_orientation_epsilon_rad").value
        )
        self._attachment_lock_timeout = float(
            self.get_parameter("attachment_lock_timeout_sec").value
        )
        self._single_arm_posture_aware = bool(
            self.get_parameter("single_arm_posture_aware").value
        )
        self._posture_options = PostureAwareOptions(
            candidate_count=int(self.get_parameter("single_arm_ik_candidates").value),
            inactive_arm_max_delta_rad=float(
                self.get_parameter("inactive_arm_max_delta_rad").value
            ),
            inactive_arm_distance_weight=float(
                self.get_parameter("inactive_arm_distance_weight").value
            ),
            body_distance_weight=float(
                self.get_parameter("body_distance_weight").value
            ),
            head_distance_weight=float(
                self.get_parameter("head_distance_weight").value
            ),
            enable_pose_fallback=bool(
                self.get_parameter("posture_aware_pose_fallback").value
            ),
            random_seed=int(self.get_parameter("random_seed").value),
        )
        self._posture_options.validate()

        def optional_positive(name: str) -> int | None:
            value = int(self.get_parameter(name).value)
            return value if value > 0 else None

        com_bounds = tuple(
            float(v) for v in self.get_parameter("com_support_bounds_m").value
        )
        com_support = ComSupportOptions(
            enabled=bool(self.get_parameter("enable_com_support").value),
            support_bounds_m=com_bounds,
            margin_m=float(self.get_parameter("com_support_margin_m").value),
            constraint_margin_m=float(
                self.get_parameter("com_support_constraint_margin_m").value
            ),
            weight=float(self.get_parameter("com_support_weight").value),
            center_weight=float(
                self.get_parameter("com_support_center_weight").value
            ),
            constraint_weight=float(
                self.get_parameter("com_support_constraint_weight").value
            ),
        )
        com_support.validate()
        options = PlannerOptions(
            free_arm_plan_trials=int(self.get_parameter("free_arm_plan_trials").value),
            free_arm_motion_weight=float(self.get_parameter("free_arm_motion_weight").value),
            num_ik_seeds=optional_positive("num_ik_seeds"),
            num_trajopt_seeds=optional_positive("num_trajopt_seeds"),
            random_seed=int(self.get_parameter("random_seed").value),
            position_tolerance=self._position_tolerance,
            orientation_tolerance=self._orientation_tolerance,
            interpolation_dt=float(self.get_parameter("interpolation_dt_sec").value),
            use_cuda_graph=bool(self.get_parameter("use_cuda_graph").value),
            max_goalset=int(
                self.get_parameter("maximum_grasp_candidates").value
            ),
            com_support=com_support,
        )
        self.get_logger().info(
            "initializing persistent CuRobo v2 MotionPlanner; planning Action "
            "servers remain unavailable until CUDA warmup completes"
        )
        self._backend = CuroboBackend(robot_config, world_config, options)
        if self._posture_options.candidate_count > self._backend.num_ik_seeds:
            effective_seeds = self._backend.num_ik_seeds
            self._backend.close()
            raise ValueError(
                "single_arm_ik_candidates must not exceed num_ik_seeds: "
                f"{self._posture_options.candidate_count} > "
                f"{effective_seeds}"
            )
        self._name_map = load_joint_name_map(name_map_path, self._backend.contract)
        self._ros_joint_names = self._name_map.to_ros(self._backend.joint_names)
        self._base_link = self._backend.contract.base_link
        self._grasp_contact_links = {
            "Arm_L_Finger_TCP": tuple(
                self.get_parameter("left_grasp_contact_links").value
            ),
            "Arm_R_Finger_TCP": tuple(
                self.get_parameter("right_grasp_contact_links").value
            ),
        }
        collision_links = set(
            self._backend.contract.robot_data["kinematics"][
                "collision_link_names"
            ]
        )
        for tool_frame, links in self._grasp_contact_links.items():
            unknown = set(links) - collision_links
            if not links or unknown:
                self._backend.close()
                raise ValueError(
                    f"invalid grasp contact links for {tool_frame}: "
                    f"links={list(links)}, unknown={sorted(unknown)}"
                )
        if bool(self.get_parameter("warmup").value):
            iterations = int(self.get_parameter("warmup_iterations").value)
            self.get_logger().info(f"warming up CuRobo ({iterations} iterations)")
            self._backend.warmup(enable_graph=True, iterations=iterations)
            self.get_logger().info("CuRobo CUDA warmup complete")

        self._state_lock = threading.Lock()
        self._planning_lock = threading.Lock()
        self._latest_positions: list[float] | None = None
        self._latest_state_time = 0.0
        self._object_poses: dict[str, list[float]] = {}
        self._applied_object_poses = {
            name: self._backend.world_object_pose(name)
            for name in self._backend.world_object_names
        }
        self._prepared_objects: set[str] = set()
        self._attachments: dict[str, tuple[str, str]] = {}
        callback_group = ReentrantCallbackGroup()
        self._joint_state_subscription = self.create_subscription(
            JointStateMsg,
            "joint_states",
            self._joint_state_callback,
            qos_profile_sensor_data,
            callback_group=callback_group,
        )
        self._object_state_subscription = self.create_subscription(
            SceneObjectStateArray,
            "scene/object_states",
            self._object_state_callback,
            1,
            callback_group=callback_group,
        )
        self._attachment_service = self.create_service(
            UpdateObjectAttachment,
            "update_object_attachment",
            self._attachment_callback,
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
        self._cartesian_action_server = ActionServer(
            self,
            PlanCartesianPath,
            "plan_cartesian_path",
            execute_callback=self._execute_cartesian,
            goal_callback=self._cartesian_goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=callback_group,
        )
        self._grasp_action_server = ActionServer(
            self,
            PlanGraspMotion,
            "plan_grasp_motion",
            execute_callback=self._execute_grasp,
            goal_callback=self._grasp_goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=callback_group,
        )
        self.get_logger().info(
            f"planner ready: base={self._base_link}, "
            f"dof={len(self._ros_joint_names)}, tools={self._backend.tool_frames}, "
            f"ik_seeds={self._backend.num_ik_seeds}, "
            f"trajopt_seeds={self._backend.num_trajopt_seeds}, "
            f"com_support={com_support.enabled}"
        )

    def _validate_parameters(self) -> None:
        positive_parameters = (
            "state_timeout_sec",
            "position_tolerance_m",
            "orientation_tolerance_rad",
            "interpolation_dt_sec",
            "trajectory_start_tolerance_rad",
            "joint_goal_tolerance_rad",
            "inactive_arm_max_delta_rad",
            "inactive_arm_distance_weight",
            "body_distance_weight",
            "head_distance_weight",
            "scene_update_position_epsilon_m",
            "scene_update_orientation_epsilon_rad",
            "attachment_lock_timeout_sec",
        )
        for name in positive_parameters:
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")

        minimum_motion = float(
            self.get_parameter("minimum_trajectory_motion_rad").value
        )
        if not math.isfinite(minimum_motion) or minimum_motion < 0.0:
            raise ValueError(
                "parameter 'minimum_trajectory_motion_rad' must be finite and "
                "non-negative"
            )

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
        if int(self.get_parameter("single_arm_ik_candidates").value) <= 0:
            raise ValueError("parameter 'single_arm_ik_candidates' must be positive")
        if int(self.get_parameter("random_seed").value) < 0:
            raise ValueError("parameter 'random_seed' must be non-negative")
        if int(self.get_parameter("warmup_iterations").value) <= 0:
            raise ValueError("parameter 'warmup_iterations' must be positive")
        if int(self.get_parameter("maximum_cartesian_waypoints").value) <= 0:
            raise ValueError(
                "parameter 'maximum_cartesian_waypoints' must be positive"
            )
        if int(self.get_parameter("maximum_cartesian_waypoints").value) > 72:
            raise ValueError(
                "the configured 16-knot planner supports at most 72 waypoints"
            )
        if int(self.get_parameter("cartesian_outer_iterations").value) <= 0:
            raise ValueError(
                "parameter 'cartesian_outer_iterations' must be positive"
            )
        maximum_grasps = int(
            self.get_parameter("maximum_grasp_candidates").value
        )
        if maximum_grasps <= 0 or maximum_grasps > 16:
            raise ValueError(
                "parameter 'maximum_grasp_candidates' must be in [1, 16]"
            )

    def _goal_callback(self, request: PlanWholeBody.Goal) -> GoalResponse:
        if request.goal_type not in (
            PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE,
            PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE,
        ):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cartesian_goal_callback(
        self, request: PlanCartesianPath.Goal
    ) -> GoalResponse:
        if request.tool_frame not in self._backend.tool_frames:
            return GoalResponse.REJECT
        maximum = int(self.get_parameter("maximum_cartesian_waypoints").value)
        if not request.waypoints or len(request.waypoints) > maximum:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _grasp_goal_callback(
        self, request: PlanGraspMotion.Goal
    ) -> GoalResponse:
        if request.tool_frame not in self._backend.tool_frames:
            return GoalResponse.REJECT
        maximum = int(self.get_parameter("maximum_grasp_candidates").value)
        if not request.grasp_candidates or len(request.grasp_candidates) > maximum:
            return GoalResponse.REJECT
        if request.approach_axis not in (
            PlanGraspMotion.Goal.AXIS_X,
            PlanGraspMotion.Goal.AXIS_Y,
            PlanGraspMotion.Goal.AXIS_Z,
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

    @staticmethod
    def _pose_values(pose: Any) -> list[float]:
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
            raise ValueError("object pose contains NaN or Inf")
        norm = math.sqrt(sum(float(value) ** 2 for value in values[3:]))
        if norm < 1.0e-9:
            raise ValueError("object pose quaternion has zero norm")
        return [float(value) for value in values[:3]] + [
            float(value) / norm for value in values[3:]
        ]

    def _object_state_callback(self, message: SceneObjectStateArray) -> None:
        if message.header.frame_id != self._base_link:
            return
        updates: dict[str, list[float]] = {}
        try:
            for item in message.objects:
                if item.name in self._backend.world_object_names:
                    updates[item.name] = self._pose_values(item.pose)
        except ValueError as exc:
            self.get_logger().warning(f"ignored invalid scene object state: {exc}")
            return
        self._object_poses.update(updates)
        changed = {
            name: pose
            for name, pose in updates.items()
            if name not in self._attachments
            and self._pose_changed(self._applied_object_poses.get(name), pose)
        }
        if not changed:
            return
        if not self._planning_lock.acquire(blocking=False):
            return
        try:
            for name, pose in changed.items():
                self._backend.update_world_object_pose(name, pose)
                self._applied_object_poses[name] = pose
        except Exception as exc:
            self.get_logger().warning(f"scene object synchronization failed: {exc}")
        finally:
            self._planning_lock.release()

    def _pose_changed(
        self, previous: list[float] | None, current: list[float]
    ) -> bool:
        if previous is None:
            return True
        position_delta = math.sqrt(
            sum((current[index] - previous[index]) ** 2 for index in range(3))
        )
        quaternion_dot = abs(
            sum(previous[index] * current[index] for index in range(3, 7))
        )
        quaternion_dot = min(1.0, max(-1.0, quaternion_dot))
        orientation_delta = 2.0 * math.acos(quaternion_dot)
        return (
            position_delta > self._scene_position_epsilon
            or orientation_delta > self._scene_orientation_epsilon
        )

    def _attachment_pose(self, request: Any, object_name: str) -> list[float]:
        if request.use_object_pose:
            if request.object_pose.header.frame_id != self._base_link:
                raise ValueError(
                    f"object_pose frame must be {self._base_link!r}"
                )
            return self._pose_values(request.object_pose.pose)
        return list(
            self._object_poses.get(
                object_name, self._backend.world_object_pose(object_name)
            )
        )

    def _current_positions_for_attachment(self) -> list[float]:
        with self._state_lock:
            if self._latest_positions is None:
                raise RuntimeError("no complete joint state is available")
            return list(self._latest_positions)

    def _attachment_callback(self, request: Any, response: Any) -> Any:
        object_name = request.object_name.strip()
        link_name = request.link_name.strip()
        if object_name not in self._backend.world_object_names:
            response.success = False
            response.message = f"unknown world object {object_name!r}"
            return response
        if not self._planning_lock.acquire(timeout=self._attachment_lock_timeout):
            response.success = False
            response.message = "planner is busy"
            return response
        try:
            operation = int(request.operation)
            if operation == UpdateObjectAttachment.Request.PREPARE_GRASP:
                if object_name in self._attachments:
                    raise RuntimeError(f"{object_name!r} is already attached")
                self._backend.enable_world_object(object_name, enable=False)
                self._prepared_objects.add(object_name)
                message = f"prepared {object_name!r} for grasp"
            elif operation == UpdateObjectAttachment.Request.ATTACH:
                if link_name not in self._backend.tool_frames:
                    raise ValueError(
                        f"link_name must be one of {self._backend.tool_frames}"
                    )
                if object_name in self._attachments:
                    raise RuntimeError(f"{object_name!r} is already attached")
                positions = self._current_positions_for_attachment()
                pose = self._attachment_pose(request, object_name)
                payload_link = self._backend.attach_world_object(
                    object_name, link_name, positions, pose
                )
                self._attachments[object_name] = (link_name, payload_link)
                self._prepared_objects.discard(object_name)
                message = f"attached {object_name!r} to {link_name!r}"
            elif operation == UpdateObjectAttachment.Request.DETACH:
                attachment = self._attachments.get(object_name)
                if attachment is None:
                    raise RuntimeError(f"{object_name!r} is not attached")
                if link_name and link_name != attachment[0]:
                    raise ValueError(
                        f"{object_name!r} is attached to {attachment[0]!r}"
                    )
                pose = self._attachment_pose(request, object_name)
                self._backend.detach_world_object(
                    object_name, attachment[1], pose
                )
                self._applied_object_poses[object_name] = pose
                del self._attachments[object_name]
                message = f"detached {object_name!r} from {attachment[0]!r}"
            elif operation == UpdateObjectAttachment.Request.RESTORE:
                if object_name in self._attachments:
                    raise RuntimeError("cannot restore an attached object")
                self._backend.enable_world_object(object_name, enable=True)
                self._prepared_objects.discard(object_name)
                message = f"restored {object_name!r}"
            else:
                raise ValueError(f"unsupported operation {operation}")
            response.success = True
            response.message = message
            self.get_logger().info(message)
        except Exception as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().warning(f"attachment update failed: {exc}")
        finally:
            self._planning_lock.release()
        return response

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
        # Clamp tiny simulator soft-limit overshoots so CuRobo's start-state
        # limit validation does not reject a valid measured robot state.
        return self._backend.clamp_positions(positions)

    @staticmethod
    def _feedback(
        stage: int, message: str, progress: float, current_attempt: int = 0
    ):
        feedback = PlanWholeBody.Feedback()
        feedback.stage = stage
        feedback.stage_message = message
        feedback.progress = progress
        feedback.current_attempt = current_attempt
        return feedback

    @staticmethod
    def _cartesian_feedback(
        stage: int, message: str, progress: float, current_attempt: int = 0
    ):
        feedback = PlanCartesianPath.Feedback()
        feedback.stage = stage
        feedback.stage_message = message
        feedback.progress = progress
        feedback.current_attempt = current_attempt
        return feedback

    @staticmethod
    def _grasp_feedback(
        stage: int, message: str, progress: float, current_attempt: int = 0
    ):
        feedback = PlanGraspMotion.Feedback()
        feedback.stage = stage
        feedback.stage_message = message
        feedback.progress = progress
        feedback.current_attempt = current_attempt
        return feedback

    def _attempts(self, requested: int) -> int:
        default = int(self.get_parameter("default_max_attempts").value)
        maximum = int(self.get_parameter("maximum_max_attempts").value)
        return min(maximum, default if requested == 0 else int(requested))

    def _cartesian_tolerance(
        self, value: float, minimum: float, label: str
    ) -> float:
        tolerance = float(value)
        if not math.isfinite(tolerance) or tolerance < minimum:
            raise RequestError(
                PlanCartesianPath.Result.INVALID_REQUEST,
                f"{label} must be finite and at least {minimum}",
            )
        return tolerance

    def _cartesian_request(
        self, request: PlanCartesianPath.Goal, start: Sequence[float]
    ) -> tuple[list[list[float]], tuple[float, float], tuple[float, float], bool]:
        if request.tool_frame not in self._backend.tool_frames:
            raise RequestError(
                PlanCartesianPath.Result.INVALID_REQUEST,
                f"tool_frame must be one of {self._backend.tool_frames}",
            )
        maximum = int(self.get_parameter("maximum_cartesian_waypoints").value)
        if not request.waypoints or len(request.waypoints) > maximum:
            raise RequestError(
                PlanCartesianPath.Result.INVALID_REQUEST,
                f"waypoints must contain between 1 and {maximum} poses",
            )
        path_tolerance = (
            self._cartesian_tolerance(
                request.path_position_tolerance,
                self._position_tolerance,
                "path_position_tolerance",
            ),
            self._cartesian_tolerance(
                request.path_orientation_tolerance,
                self._orientation_tolerance,
                "path_orientation_tolerance",
            ),
        )
        final_tolerance = (
            self._cartesian_tolerance(
                request.final_position_tolerance,
                self._position_tolerance,
                "final_position_tolerance",
            ),
            self._cartesian_tolerance(
                request.final_orientation_tolerance,
                self._orientation_tolerance,
                "final_orientation_tolerance",
            ),
        )
        waypoints: list[list[float]] = []
        for index, stamped in enumerate(request.waypoints):
            if stamped.header.frame_id != self._base_link:
                raise RequestError(
                    PlanCartesianPath.Result.INVALID_REQUEST,
                    f"waypoint {index} frame must be {self._base_link!r}",
                )
            try:
                waypoints.append(self._pose_values(stamped.pose))
            except ValueError as exc:
                raise RequestError(
                    PlanCartesianPath.Result.INVALID_REQUEST,
                    f"waypoint {index}: {exc}",
                ) from exc

        previous = self._backend.compute_tool_poses(start)[request.tool_frame]
        motion_required = False
        for waypoint in waypoints:
            error = pose_error(waypoint, previous)
            motion_required = motion_required or (
                error.position_m > path_tolerance[0]
                or (
                    bool(request.track_orientation)
                    and error.orientation_rad > path_tolerance[1]
                )
            )
            previous = waypoint
        return waypoints, path_tolerance, final_tolerance, motion_required

    def _grasp_request(
        self, request: PlanGraspMotion.Goal
    ) -> tuple[list[list[float]], str, tuple[float, float]]:
        if request.tool_frame not in self._backend.tool_frames:
            raise RequestError(
                PlanGraspMotion.Result.INVALID_REQUEST,
                f"tool_frame must be one of {self._backend.tool_frames}",
            )
        maximum = int(self.get_parameter("maximum_grasp_candidates").value)
        if (
            not request.grasp_candidates
            or len(request.grasp_candidates) > maximum
        ):
            raise RequestError(
                PlanGraspMotion.Result.INVALID_REQUEST,
                f"grasp_candidates must contain between 1 and {maximum} poses",
            )
        axes = {
            PlanGraspMotion.Goal.AXIS_X: "x",
            PlanGraspMotion.Goal.AXIS_Y: "y",
            PlanGraspMotion.Goal.AXIS_Z: "z",
        }
        if request.approach_axis not in axes:
            raise RequestError(
                PlanGraspMotion.Result.INVALID_REQUEST,
                f"unsupported approach_axis {request.approach_axis}",
            )
        offset = float(request.approach_offset_m)
        if not math.isfinite(offset) or abs(offset) < 1.0e-6:
            raise RequestError(
                PlanGraspMotion.Result.INVALID_REQUEST,
                "approach_offset_m must be finite and non-zero",
            )
        path_tolerance = (
            self._cartesian_tolerance(
                request.path_position_tolerance,
                self._position_tolerance,
                "path_position_tolerance",
            ),
            self._cartesian_tolerance(
                request.path_orientation_tolerance,
                self._orientation_tolerance,
                "path_orientation_tolerance",
            ),
        )
        candidates: list[list[float]] = []
        for index, stamped in enumerate(request.grasp_candidates):
            if stamped.header.frame_id != self._base_link:
                raise RequestError(
                    PlanGraspMotion.Result.INVALID_REQUEST,
                    f"grasp candidate {index} frame must be {self._base_link!r}",
                )
            try:
                candidates.append(self._pose_values(stamped.pose))
            except ValueError as exc:
                raise RequestError(
                    PlanGraspMotion.Result.INVALID_REQUEST,
                    f"grasp candidate {index}: {exc}",
                ) from exc
        return candidates, axes[int(request.approach_axis)], path_tolerance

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
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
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

        start_poses = self._backend.compute_tool_poses(start)
        targets = {name: list(values) for name, values in start_poses.items()}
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
        posture_mode = self._is_posture_aware_request(request)
        for link_name in self._backend.tool_frames:
            error = pose_error(targets[link_name], start_poses[link_name])
            if link_name in target_names:
                policy = "target"
            elif posture_mode:
                policy = "posture_preference"
            else:
                policy = "hold"
            self.get_logger().info(
                f"tool request {link_name}: policy={policy}, "
                f"start={self._format_pose(start_poses[link_name])}, "
                f"target={self._format_pose(targets[link_name])}, "
                f"requested_position_delta_m={error.position_m:.6f}, "
                f"requested_orientation_delta_rad={error.orientation_rad:.6f}"
            )
        return targets, start_poses

    def _is_posture_aware_request(self, request: PlanWholeBody.Goal) -> bool:
        return (
            self._single_arm_posture_aware
            and len(request.tool_goals) == 1
            and len(request.hold_links) == 1
            and {
                request.tool_goals[0].link_name,
                request.hold_links[0],
            }
            == set(self._backend.tool_frames)
        )

    @staticmethod
    def _format_pose(values: Sequence[float]) -> str:
        return "[" + ", ".join(f"{float(value):.6f}" for value in values) + "]"

    def _log_joint_goal(
        self, start: Sequence[float], goal: Sequence[float]
    ) -> float:
        deltas = [float(target) - float(current) for current, target in zip(start, goal)]
        self.get_logger().info(
            "joint request deltas rad: "
            + ", ".join(
                f"{name}={delta:+.6f}"
                for name, delta in zip(self._ros_joint_names, deltas)
            )
        )
        return max(abs(delta) for delta in deltas)

    @staticmethod
    def _pose_request_requires_motion(
        request: PlanWholeBody.Goal,
        start_poses: dict[str, list[float]],
        targets: dict[str, list[float]],
    ) -> bool:
        for goal in request.tool_goals:
            error = pose_error(targets[goal.link_name], start_poses[goal.link_name])
            if (
                error.position_m > float(goal.position_tolerance)
                or error.orientation_rad > float(goal.orientation_tolerance)
            ):
                return True
        return False

    def _trajectory_from_curobo(self, trajectory: Any) -> JointTrajectory:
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

    def _trajectory_message(self, result: Any) -> JointTrajectory:
        return self._trajectory_from_curobo(
            self._backend.interpolated_plan(result)
        )

    @staticmethod
    def _quaternion_error_rad(
        expected: Sequence[float], actual: Sequence[float]
    ) -> float:
        return quaternion_error_rad(expected, actual)

    def _validate_pose_endpoint(
        self,
        request: PlanWholeBody.Goal,
        targets: dict[str, list[float]],
        trajectory: JointTrajectory,
        untracked_tools: set[str] | None = None,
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
            if untracked_tools and link_name in untracked_tools:
                continue
            target = targets[link_name]
            reached = actual[link_name]
            error = pose_error(target, reached)
            position_error = error.position_m
            orientation_error = error.orientation_rad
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

    def _trajectory_metrics(self, trajectory: JointTrajectory) -> TrajectoryMetrics:
        duration = trajectory.points[-1].time_from_start
        duration_sec = float(duration.sec) + float(duration.nanosec) * 1.0e-9
        return trajectory_metrics(
            trajectory.joint_names,
            [point.positions for point in trajectory.points],
            duration_sec,
        )

    def _log_trajectory_summary(self, metrics: TrajectoryMetrics) -> None:
        self.get_logger().info(
            f"trajectory summary: points={metrics.point_count}, "
            f"duration_sec={metrics.duration_sec:.3f}, "
            f"maximum_joint_travel_rad={metrics.maximum_joint_travel_rad:.6f}"
        )
        self.get_logger().info(
            "trajectory joint motion rad (max_travel/end_delta): "
            + ", ".join(
                f"{item.name}={item.maximum_travel_rad:.6f}/{item.endpoint_delta_rad:+.6f}"
                for item in metrics.joint_motion
            )
        )

    def _validate_trajectory_start(
        self, start: Sequence[float], trajectory: JointTrajectory
    ) -> None:
        errors = [
            abs(float(actual) - float(expected))
            for actual, expected in zip(trajectory.points[0].positions, start)
        ]
        maximum_error = max(errors)
        self.get_logger().info(
            f"trajectory start maximum_error_rad={maximum_error:.6f}"
        )
        if maximum_error > self._trajectory_start_tolerance:
            index = errors.index(maximum_error)
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"trajectory start differs at {self._ros_joint_names[index]}: "
                f"error_rad={maximum_error:.6f} "
                f"(limit {self._trajectory_start_tolerance:.6f})",
            )

    def _validate_joint_endpoint(
        self, goal: Sequence[float], trajectory: JointTrajectory
    ) -> None:
        errors = [
            abs(float(actual) - float(expected))
            for actual, expected in zip(trajectory.points[-1].positions, goal)
        ]
        maximum_error = max(errors)
        self.get_logger().info(
            f"joint terminal maximum_error_rad={maximum_error:.6f}"
        )
        if maximum_error > self._joint_goal_tolerance:
            index = errors.index(maximum_error)
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"trajectory endpoint misses {self._ros_joint_names[index]}: "
                f"error_rad={maximum_error:.6f} "
                f"(limit {self._joint_goal_tolerance:.6f})",
            )

    def _validate_motion(
        self, metrics: TrajectoryMetrics, motion_required: bool
    ) -> None:
        if (
            motion_required
            and self._minimum_trajectory_motion > 0.0
            and metrics.maximum_joint_travel_rad < self._minimum_trajectory_motion
        ):
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                "CuRobo returned a near-stationary trajectory for a request that "
                f"requires motion: maximum_joint_travel_rad="
                f"{metrics.maximum_joint_travel_rad:.6f} "
                f"(minimum {self._minimum_trajectory_motion:.6f})",
            )

    def _validate_inactive_arm_motion(
        self,
        metrics: TrajectoryMetrics,
        inactive_joint_names: Sequence[str],
    ) -> None:
        by_name = {item.name: item for item in metrics.joint_motion}
        missing = [name for name in inactive_joint_names if name not in by_name]
        if missing:
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"trajectory is missing inactive-arm joints: {missing}",
            )
        maximum = max(by_name[name].maximum_travel_rad for name in inactive_joint_names)
        self.get_logger().info(
            f"inactive arm trajectory maximum_delta_rad={maximum:.6f}, "
            f"limit={self._posture_options.inactive_arm_max_delta_rad:.6f}"
        )
        if maximum > self._posture_options.inactive_arm_max_delta_rad:
            raise RequestError(
                PlanWholeBody.Result.TRAJECTORY_INVALID,
                f"inactive arm moves {maximum:.6f} rad; limit is "
                f"{self._posture_options.inactive_arm_max_delta_rad:.6f} rad",
            )

    def _log_planner_telemetry(self, telemetry: PlannerTelemetry) -> None:
        self.get_logger().info(
            "CuRobo telemetry: "
            f"attempts={telemetry.attempts}, "
            f"successful_seeds={telemetry.successful_seeds}, "
            f"retained_seeds={telemetry.retained_seeds}, "
            f"trajectory_source={telemetry.trajectory_source}, "
            f"solve_time_sec={telemetry.solve_time_sec:.6f}, "
            f"total_time_sec={telemetry.total_time_sec:.6f}, "
            f"timeopt_time_sec={telemetry.timeopt_time_sec:.6f}, "
            f"graph_calls={telemetry.graph_calls}, "
            f"graph_time_sec={telemetry.graph_time_sec:.6f}, "
            f"graph_success={telemetry.graph_success}"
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

    def _cartesian_failure(self, goal_handle: Any, code: int, message: str):
        result = PlanCartesianPath.Result()
        result.error_code = code
        result.message = message
        result.attempts = self._backend.last_planning_attempts
        if code == PlanCartesianPath.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _grasp_failure(self, goal_handle: Any, code: int, message: str):
        result = PlanGraspMotion.Result()
        result.error_code = code
        result.message = message
        result.attempts = self._backend.last_planning_attempts
        if code == PlanGraspMotion.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    @staticmethod
    def _optional_result_success(value: Any) -> str:
        """Return true/false/unavailable for a CuRobo result or tensor."""
        if value is None:
            return "unavailable"
        success = getattr(value, "success", value)
        try:
            return str(bool(success.any().item())).lower()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return "unavailable"

    def _grasp_phase_diagnostics(self, planner_result: Any) -> str:
        goalset = getattr(planner_result, "goalset_result", None)
        approach = getattr(planner_result, "approach_success", None)
        insertion = getattr(planner_result, "grasp_success", None)
        return (
            f"goalset_ik_success={self._optional_result_success(goalset)}, "
            f"approach_trajopt_success="
            f"{self._optional_result_success(approach)}, "
            f"insertion_trajopt_success="
            f"{self._optional_result_success(insertion)}, "
            f"attempts={self._backend.last_planning_attempts}, "
            f"ik_seeds={self._backend.num_ik_seeds}, "
            f"trajopt_seeds={self._backend.num_trajopt_seeds}"
        )

    def _execute_grasp(self, goal_handle: Any):
        if not self._planning_lock.acquire(blocking=False):
            return self._grasp_failure(
                goal_handle,
                PlanGraspMotion.Result.BUSY,
                "another planning request is active",
            )
        started = time.monotonic()
        try:
            request = goal_handle.request
            self.get_logger().info(
                f"grasp planning request: request_id={request.request_id!r}, "
                f"tool_frame={request.tool_frame!r}, "
                f"candidates={len(request.grasp_candidates)}, "
                f"hold_inactive_arm={request.hold_inactive_arm}, "
                f"use_current_state={request.use_current_state}, "
                f"ik_seeds={self._backend.num_ik_seeds}, "
                f"trajopt_seeds={self._backend.num_trajopt_seeds}"
            )
            goal_handle.publish_feedback(
                self._grasp_feedback(
                    PlanGraspMotion.Feedback.STAGE_VALIDATING_REQUEST,
                    "validating grasp request",
                    0.1,
                )
            )
            start = self._start_positions(request)
            candidates, approach_axis, path_tolerance = self._grasp_request(
                request
            )
            if goal_handle.is_cancel_requested:
                return self._grasp_failure(
                    goal_handle,
                    PlanGraspMotion.Result.CANCELLED,
                    "request cancelled",
                )
            goal_handle.publish_feedback(
                self._grasp_feedback(
                    PlanGraspMotion.Feedback.STAGE_SELECTING_GRASP,
                    "running goalset IK, then approach and insertion TrajOpt; "
                    f"ik_seeds={self._backend.num_ik_seeds}, "
                    f"trajopt_seeds={self._backend.num_trajopt_seeds}",
                    0.3,
                )
            )
            planner_result = self._backend.plan_grasp(
                start,
                request.tool_frame,
                candidates,
                hold_inactive_arm=bool(request.hold_inactive_arm),
                approach_axis=approach_axis,
                approach_offset_m=float(request.approach_offset_m),
                approach_in_tool_frame=bool(request.approach_in_tool_frame),
                path_tolerance=path_tolerance,
                disable_collision_links=self._grasp_contact_links[
                    request.tool_frame
                ],
            )
            diagnostics = self._grasp_phase_diagnostics(planner_result)
            self.get_logger().info(f"grasp solver diagnostics: {diagnostics}")
            if goal_handle.is_cancel_requested:
                return self._grasp_failure(
                    goal_handle,
                    PlanGraspMotion.Result.CANCELLED,
                    "request cancelled",
                )
            if not self._backend.succeeded(planner_result):
                status = getattr(planner_result, "status", None)
                message = "CuRobo did not find a valid grasp motion"
                if status:
                    message = f"{message}: {status}"
                message = f"{message}; {diagnostics}"
                self.get_logger().error(message)
                return self._grasp_failure(
                    goal_handle,
                    PlanGraspMotion.Result.PLANNING_FAILED,
                    message,
                )
            selected = int(
                planner_result.goalset_index.reshape(-1)[0].item()
            )
            if selected < 0 or selected >= len(candidates):
                raise RequestError(
                    PlanGraspMotion.Result.TRAJECTORY_INVALID,
                    f"CuRobo returned invalid grasp candidate index {selected}",
                )
            goal_handle.publish_feedback(
                self._grasp_feedback(
                    PlanGraspMotion.Feedback.STAGE_VALIDATING_TRAJECTORIES,
                    "validating approach and insertion trajectories",
                    0.85,
                    self._backend.last_planning_attempts,
                )
            )
            approach_plan, insertion_plan = self._backend.grasp_phase_plans(
                planner_result
            )
            if approach_plan is None or insertion_plan is None:
                raise RequestError(
                    PlanGraspMotion.Result.TRAJECTORY_INVALID,
                    "CuRobo grasp result is missing a required phase",
                )
            approach = self._trajectory_from_curobo(approach_plan)
            insertion = self._trajectory_from_curobo(insertion_plan)
            approach_metrics = self._trajectory_metrics(approach)
            insertion_metrics = self._trajectory_metrics(insertion)
            self._log_trajectory_summary(approach_metrics)
            self._log_trajectory_summary(insertion_metrics)
            self._validate_trajectory_start(start, approach)
            self._validate_trajectory_start(
                approach.points[-1].positions,
                insertion,
            )
            self._validate_motion(insertion_metrics, True)
            self._validate_cartesian_endpoint(
                request.tool_frame,
                candidates[selected],
                (self._position_tolerance, self._orientation_tolerance),
                True,
                insertion,
            )
            result = PlanGraspMotion.Result()
            result.success = True
            result.error_code = PlanGraspMotion.Result.SUCCESS
            result.message = (
                "grasp approach and insertion planning succeeded; "
                "attach before planning lift"
            )
            result.selected_candidate_index = selected
            result.selected_grasp_pose = request.grasp_candidates[selected]
            result.approach_trajectory = approach
            result.insertion_trajectory = insertion
            result.planning_time = duration_from_seconds(
                time.monotonic() - started
            )
            result.attempts = self._backend.last_planning_attempts
            goal_handle.publish_feedback(
                self._grasp_feedback(
                    PlanGraspMotion.Feedback.STAGE_COMPLETE,
                    "complete; lift intentionally omitted",
                    1.0,
                    self._backend.last_planning_attempts,
                )
            )
            goal_handle.succeed()
            return result
        except RequestError as exc:
            return self._grasp_failure(goal_handle, exc.code, str(exc))
        except Exception as exc:
            self.get_logger().error(f"grasp planning request failed: {exc}")
            return self._grasp_failure(
                goal_handle,
                PlanGraspMotion.Result.INTERNAL_ERROR,
                str(exc),
            )
        finally:
            self._planning_lock.release()

    def _validate_cartesian_endpoint(
        self,
        tool_frame: str,
        target: Sequence[float],
        final_tolerance: tuple[float, float],
        track_orientation: bool,
        trajectory: JointTrajectory,
    ) -> None:
        final_positions = list(trajectory.points[-1].positions)
        reached = self._backend.compute_tool_poses(final_positions)[tool_frame]
        error = pose_error(target, reached)
        self.get_logger().info(
            f"Cartesian terminal FK {tool_frame}: position_error_m="
            f"{error.position_m:.6f}, orientation_error_rad="
            f"{error.orientation_rad:.6f}"
        )
        orientation_failed = (
            track_orientation and error.orientation_rad > final_tolerance[1]
        )
        if error.position_m > final_tolerance[0] or orientation_failed:
            raise RequestError(
                PlanCartesianPath.Result.TRAJECTORY_INVALID,
                f"Cartesian endpoint misses {tool_frame}: position_error_m="
                f"{error.position_m:.6f} (limit {final_tolerance[0]:.6f}), "
                f"orientation_error_rad={error.orientation_rad:.6f} "
                f"(limit {final_tolerance[1]:.6f}, "
                f"tracked={track_orientation})",
            )

    def _execute_cartesian(self, goal_handle: Any):
        if not self._planning_lock.acquire(blocking=False):
            return self._cartesian_failure(
                goal_handle,
                PlanCartesianPath.Result.BUSY,
                "another planning request is active",
            )
        started = time.monotonic()
        try:
            request = goal_handle.request
            self.get_logger().info(
                f"Cartesian planning request: request_id={request.request_id!r}, "
                f"phase_name={request.phase_name!r}, "
                f"tool_frame={request.tool_frame!r}, "
                f"waypoints={len(request.waypoints)}, "
                f"hold_inactive_arm={request.hold_inactive_arm}, "
                f"use_current_state={request.use_current_state}"
            )
            goal_handle.publish_feedback(
                self._cartesian_feedback(
                    PlanCartesianPath.Feedback.STAGE_VALIDATING_REQUEST,
                    "validating Cartesian request",
                    0.1,
                )
            )
            start = self._start_positions(request)
            waypoints, path_tolerance, final_tolerance, motion_required = (
                self._cartesian_request(request, start)
            )
            attempts = self._attempts(request.max_attempts)
            if goal_handle.is_cancel_requested:
                return self._cartesian_failure(
                    goal_handle,
                    PlanCartesianPath.Result.CANCELLED,
                    "request cancelled",
                )
            goal_handle.publish_feedback(
                self._cartesian_feedback(
                    PlanCartesianPath.Feedback.STAGE_PLANNING,
                    f"running Cartesian TrajOpt with "
                    f"trajopt_seeds={self._backend.num_trajopt_seeds}, "
                    f"max_attempts={attempts}",
                    0.35,
                )
            )
            planner_result = self._backend.plan_pose_waypoints(
                start,
                request.tool_frame,
                waypoints,
                hold_inactive_arm=bool(request.hold_inactive_arm),
                path_tolerance=path_tolerance,
                final_tolerance=final_tolerance,
                max_attempts=attempts,
                track_orientation=bool(request.track_orientation),
                outer_iterations=int(
                    self.get_parameter("cartesian_outer_iterations").value
                ),
            )
            telemetry = self._backend.telemetry(planner_result)
            self._log_planner_telemetry(telemetry)
            if goal_handle.is_cancel_requested:
                return self._cartesian_failure(
                    goal_handle,
                    PlanCartesianPath.Result.CANCELLED,
                    "request cancelled",
                )
            if not self._backend.succeeded(planner_result):
                return self._cartesian_failure(
                    goal_handle,
                    PlanCartesianPath.Result.PLANNING_FAILED,
                    "CuRobo did not find a valid Cartesian trajectory",
                )
            goal_handle.publish_feedback(
                self._cartesian_feedback(
                    PlanCartesianPath.Feedback.STAGE_VALIDATING_TRAJECTORY,
                    "converting and validating Cartesian trajectory",
                    0.85,
                    self._backend.last_planning_attempts,
                )
            )
            trajectory = self._trajectory_message(planner_result)
            metrics = self._trajectory_metrics(trajectory)
            self._log_trajectory_summary(metrics)
            self._validate_trajectory_start(start, trajectory)
            self._validate_motion(metrics, motion_required)
            self._validate_cartesian_endpoint(
                request.tool_frame,
                waypoints[-1],
                final_tolerance,
                bool(request.track_orientation),
                trajectory,
            )
            result = PlanCartesianPath.Result()
            result.success = True
            result.error_code = PlanCartesianPath.Result.SUCCESS
            result.message = "Cartesian planning succeeded"
            result.trajectory = trajectory
            result.planning_time = duration_from_seconds(time.monotonic() - started)
            result.attempts = self._backend.last_planning_attempts
            goal_handle.publish_feedback(
                self._cartesian_feedback(
                    PlanCartesianPath.Feedback.STAGE_COMPLETE,
                    "complete",
                    1.0,
                    self._backend.last_planning_attempts,
                )
            )
            goal_handle.succeed()
            return result
        except RequestError as exc:
            return self._cartesian_failure(goal_handle, exc.code, str(exc))
        except Exception as exc:
            self.get_logger().error(f"Cartesian planning request failed: {exc}")
            return self._cartesian_failure(
                goal_handle,
                PlanCartesianPath.Result.INTERNAL_ERROR,
                str(exc),
            )
        finally:
            self._planning_lock.release()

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
            goal_type = (
                "joint_state"
                if request.goal_type == PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE
                else "tool_pose"
            )
            self.get_logger().info(
                f"planning request: request_id={request.request_id!r}, "
                f"phase_name={request.phase_name!r}, goal_type={goal_type}, "
                f"use_current_state={request.use_current_state}, "
                f"requested_max_attempts={request.max_attempts}"
            )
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
                    f"running CuRobo with ik_seeds={self._backend.num_ik_seeds}, "
                    f"trajopt_seeds={self._backend.num_trajopt_seeds}, "
                    f"max_attempts={attempts}",
                    0.35,
                )
            )
            pose_targets = None
            joint_goal = None
            posture_outcome = None
            motion_required = False
            if request.goal_type == PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE:
                joint_goal = self._ordered_positions(
                    request.goal_joint_state, "goal_joint_state"
                )
                requested_delta = self._log_joint_goal(start, joint_goal)
                motion_required = requested_delta >= self._minimum_trajectory_motion
                planner_result = self._backend.plan_cspace(
                    start, joint_goal, max_attempts=attempts
                )
            else:
                pose_targets, start_poses = self._pose_targets(request, start)
                motion_required = self._pose_request_requires_motion(
                    request, start_poses, pose_targets
                )
                if self._is_posture_aware_request(request):
                    active_tool = request.tool_goals[0].link_name
                    self.get_logger().info(
                        f"planning mode=posture_aware_single_arm, "
                        f"active_tool={active_tool}, "
                        f"inactive_tool={request.hold_links[0]}"
                    )
                    posture_outcome = self._backend.plan_posture_aware_pose(
                        start,
                        pose_targets,
                        active_tool,
                        self._posture_options,
                        max_attempts=attempts,
                    )
                    planner_result = posture_outcome.planner_result
                    log = (
                        self.get_logger().info
                        if posture_outcome.diagnostics.succeeded
                        else self.get_logger().warning
                    )
                    log(
                        "posture-aware IK: "
                        + posture_outcome.diagnostics.summary()
                    )
                    if posture_outcome.used_pose_fallback:
                        self.get_logger().warning(
                            "posture-aware c-space connection failed; used "
                            "active-tool pose-planning fallback"
                        )
                else:
                    self.get_logger().info("planning mode=multi_tool_pose")
                    req_pos_tols = [
                        float(g.position_tolerance)
                        for g in request.tool_goals
                        if float(g.position_tolerance) > 0.0
                    ]
                    req_ori_tols = [
                        float(g.orientation_tolerance)
                        for g in request.tool_goals
                        if float(g.orientation_tolerance) > 0.0
                    ]
                    planner_result = self._backend.plan_pose(
                        start,
                        pose_targets,
                        max_attempts=attempts,
                        position_tolerance=(
                            min(req_pos_tols) if req_pos_tols else None
                        ),
                        orientation_tolerance=(
                            min(req_ori_tols) if req_ori_tols else None
                        ),
                    )
            telemetry = self._backend.telemetry(planner_result)
            self._log_planner_telemetry(telemetry)
            if goal_handle.is_cancel_requested:
                return self._failure(
                    goal_handle, PlanWholeBody.Result.CANCELLED, "request cancelled"
                )
            if not self._backend.succeeded(planner_result):
                message = "CuRobo did not find a valid trajectory"
                if posture_outcome is not None:
                    message = (
                        "CuRobo did not find a posture-safe single-arm trajectory; "
                        + posture_outcome.diagnostics.summary()
                    )
                return self._failure(
                    goal_handle,
                    PlanWholeBody.Result.PLANNING_FAILED,
                    message,
                )
            goal_handle.publish_feedback(
                self._feedback(
                    PlanWholeBody.Feedback.STAGE_VALIDATING_TRAJECTORY,
                    "converting and validating trajectory",
                    0.85,
                    self._backend.last_planning_attempts,
                )
            )
            trajectory = self._trajectory_message(planner_result)
            metrics = self._trajectory_metrics(trajectory)
            self._log_trajectory_summary(metrics)
            self._validate_trajectory_start(start, trajectory)
            self._validate_motion(metrics, motion_required)
            if posture_outcome is not None:
                self._validate_inactive_arm_motion(
                    metrics, posture_outcome.inactive_joint_names
                )
            if pose_targets is not None:
                untracked = (
                    {request.hold_links[0]}
                    if posture_outcome is not None
                    else None
                )
                self._validate_pose_endpoint(
                    request, pose_targets, trajectory, untracked
                )
            elif joint_goal is not None:
                self._validate_joint_endpoint(joint_goal, trajectory)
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
                    self._backend.last_planning_attempts,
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
        self._cartesian_action_server.destroy()
        self._grasp_action_server.destroy()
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
