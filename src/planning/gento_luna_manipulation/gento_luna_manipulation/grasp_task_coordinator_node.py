"""Coordinate simulation grasp planning, execution, attachment, and lift."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from ament_index_python.packages import get_package_share_directory

from control_msgs.action import FollowJointTrajectory, GripperCommand
from control_msgs.msg import JointTolerance
from action_msgs.msg import GoalStatus
from gento_luna_interfaces.action import (
    GraspObject,
    PlaceObject,
    PlanCartesianPath,
    PlanGraspMotion,
    PlanWholeBody,
)
from gento_luna_interfaces.msg import SceneObjectStateArray, ToolPoseGoal
from gento_luna_interfaces.srv import UpdateObjectAttachment
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import (
    ActionClient,
    ActionServer,
    CancelResponse,
    GoalResponse,
)
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from .geometry import offset_pose
from .grasp_candidate_generator import GraspCandidateGenerator
from .task_state import GraspAttachmentState


class TaskFailure(RuntimeError):
    """A grasp failure carrying a stable action error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class TaskCancelled(TaskFailure):
    """Cancellation observed between or during task phases."""

    def __init__(self, message: str = "grasp task cancelled") -> None:
        super().__init__(GraspObject.Result.CANCELLED, message)


class GraspTaskCoordinatorNode(Node):
    """Own the simulation-only grasp transaction across existing boundaries."""

    def __init__(self) -> None:
        super().__init__("grasp_task_coordinator_node")
        self.declare_parameter("planning_action", "plan_whole_body")
        self.declare_parameter("grasp_planning_action", "plan_grasp_motion")
        self.declare_parameter(
            "cartesian_planning_action", "plan_cartesian_path"
        )
        self.declare_parameter("trajectory_action", "follow_joint_trajectory")
        self.declare_parameter("object_states_topic", "scene/object_states")
        self.declare_parameter(
            "planner_attachment_service", "update_object_attachment"
        )
        self.declare_parameter(
            "simulated_attachment_service", "set_simulated_attachment"
        )
        self.declare_parameter("dependency_timeout_sec", 60.0)
        self.declare_parameter("planning_timeout_sec", 90.0)
        self.declare_parameter("execution_timeout_sec", 180.0)
        self.declare_parameter("service_timeout_sec", 5.0)
        self.declare_parameter("gripper_open_width_m", 0.08)
        self.declare_parameter("gripper_closed_width_m", 0.0)
        self.declare_parameter("gripper_max_effort_n", 15.0)
        self.declare_parameter("gripper_timeout_sec", 8.0)
        self.declare_parameter("gripper_settle_sec", 0.3)
        self.declare_parameter("grasp_check_period_sec", 0.1)
        self.declare_parameter("approach_goal_tolerance_rad", 0.02)
        self.declare_parameter("transport_goal_tolerance_rad", 0.02)
        self.declare_parameter("insertion_final_position_tolerance_m", 0.005)
        self.declare_parameter("insertion_final_orientation_tolerance_rad", 0.05)
        self.declare_parameter("place_final_position_tolerance_m", 0.008)
        self.declare_parameter("place_final_orientation_tolerance_rad", 0.05)
        self.declare_parameter("object_state_timeout_sec", 1.0)
        self.declare_parameter("enable_auto_grasp_candidates", True)
        self.declare_parameter("grasp_templates_file", "")
        self.declare_parameter("max_grasp_candidates", 16)
        self.declare_parameter("left_gripper_action", "left_gripper/gripper_command")
        self.declare_parameter("right_gripper_action", "right_gripper/gripper_command")
        self._validate_parameters()

        self._planning_action = str(
            self.get_parameter("planning_action").value
        )
        self._grasp_planning_action = str(
            self.get_parameter("grasp_planning_action").value
        )
        self._cartesian_planning_action = str(
            self.get_parameter("cartesian_planning_action").value
        )
        self._trajectory_action = str(
            self.get_parameter("trajectory_action").value
        )
        self._object_states_topic = str(
            self.get_parameter("object_states_topic").value
        )
        self._planner_attachment_service = str(
            self.get_parameter("planner_attachment_service").value
        )
        self._simulated_attachment_service = str(
            self.get_parameter("simulated_attachment_service").value
        )
        callback_group = ReentrantCallbackGroup()
        self._gripper_clients = {
            f"Arm_{side}_Finger_TCP": ActionClient(
                self, GripperCommand, str(self.get_parameter(parameter).value),
                callback_group=callback_group,
            ) for side, parameter in (("L", "left_gripper_action"),
                                      ("R", "right_gripper_action"))
        }
        self._whole_body_planner = ActionClient(
            self,
            PlanWholeBody,
            self._planning_action,
            callback_group=callback_group,
        )
        self._grasp_planner = ActionClient(
            self,
            PlanGraspMotion,
            self._grasp_planning_action,
            callback_group=callback_group,
        )
        self._cartesian_planner = ActionClient(
            self,
            PlanCartesianPath,
            self._cartesian_planning_action,
            callback_group=callback_group,
        )
        self._trajectory_executor = ActionClient(
            self,
            FollowJointTrajectory,
            self._trajectory_action,
            callback_group=callback_group,
        )
        self._planner_attachment = self.create_client(
            UpdateObjectAttachment,
            self._planner_attachment_service,
            callback_group=callback_group,
        )
        self._simulated_attachment = self.create_client(
            UpdateObjectAttachment,
            self._simulated_attachment_service,
            callback_group=callback_group,
        )
        self._enable_auto_grasp_candidates = bool(
            self.get_parameter("enable_auto_grasp_candidates").value
        )
        self._candidate_generator: GraspCandidateGenerator | None = None
        if self._enable_auto_grasp_candidates:
            templates_param = str(
                self.get_parameter("grasp_templates_file").value
            ).strip()
            templates_path = (
                Path(templates_param)
                if templates_param
                else Path(get_package_share_directory("gento_luna_manipulation"))
                / "config"
                / "grasp_templates.yaml"
            )
            self._candidate_generator = GraspCandidateGenerator.from_yaml(
                templates_path
            )
        self._object_states_lock = threading.Lock()
        self._object_states: dict[str, tuple[PoseStamped, float]] = {}
        self._object_states_sub = self.create_subscription(
            SceneObjectStateArray,
            self._object_states_topic,
            self._object_states_callback,
            10,
            callback_group=callback_group,
        )
        self._goal_lock = threading.Lock()
        self._guard_request = None
        self._guard_failure_code = GraspObject.Result.TRAJECTORY_EXECUTION_FAILED
        self._grasp_lost = False
        self._goal_reserved = False
        self._action_server = ActionServer(
            self,
            GraspObject,
            "grasp_object",
            execute_callback=self._execute,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=callback_group,
        )
        self._place_action_server = ActionServer(
            self,
            PlaceObject,
            "place_object",
            execute_callback=self._execute_place,
            goal_callback=self._place_goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=callback_group,
        )
        self.get_logger().info(
            "simulation grasp/place task coordinator ready: "
            f"planning_action={self._planning_action!r}, "
            f"grasp_action={self._grasp_planning_action!r}, "
            f"cartesian_action={self._cartesian_planning_action!r}, "
            f"trajectory_action={self._trajectory_action!r}, "
            f"dependency_timeout_sec="
            f"{float(self.get_parameter('dependency_timeout_sec').value):.1f}"
        )

    def _validate_parameters(self) -> None:
        for name in (
            "dependency_timeout_sec",
            "planning_timeout_sec",
            "execution_timeout_sec",
            "service_timeout_sec",
            "gripper_max_effort_n", "gripper_timeout_sec", "gripper_settle_sec",
            "grasp_check_period_sec",
            "approach_goal_tolerance_rad",
            "transport_goal_tolerance_rad",
            "insertion_final_position_tolerance_m",
            "insertion_final_orientation_tolerance_rad",
            "place_final_position_tolerance_m",
            "place_final_orientation_tolerance_rad",
            "object_state_timeout_sec",
        ):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"parameter {name!r} must be finite and positive"
                )
        opened = float(self.get_parameter("gripper_open_width_m").value)
        closed = float(self.get_parameter("gripper_closed_width_m").value)
        if not (math.isfinite(opened) and math.isfinite(closed) and 0 <= closed < opened):
            raise ValueError("gripper widths must satisfy 0 <= closed < open")
        max_candidates = int(self.get_parameter("max_grasp_candidates").value)
        if max_candidates <= 0:
            raise ValueError("parameter 'max_grasp_candidates' must be positive")

    def _goal_callback(self, request: GraspObject.Goal) -> GoalResponse:
        if not request.object_name.strip() or request.tool_frame not in (
            "Arm_L_Finger_TCP",
            "Arm_R_Finger_TCP",
        ):
            return GoalResponse.REJECT
        if not request.grasp_candidates and not self._enable_auto_grasp_candidates:
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_reserved:
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    def _object_states_callback(self, message: SceneObjectStateArray) -> None:
        now = time.monotonic()
        frame_id = message.header.frame_id or "base_Link"
        with self._object_states_lock:
            for item in message.objects:
                stamped = PoseStamped()
                stamped.header = message.header
                stamped.header.frame_id = frame_id
                stamped.pose = item.pose
                self._object_states[item.name] = (stamped, now)

    def _latest_object_pose(self, object_name: str) -> PoseStamped:
        timeout = float(self.get_parameter("object_state_timeout_sec").value)
        with self._object_states_lock:
            entry = self._object_states.get(object_name)
        if entry is None:
            raise RuntimeError(
                f"no scene/object_states sample available for {object_name!r}"
            )
        pose, stamp = entry
        age = time.monotonic() - stamp
        if age > timeout:
            raise RuntimeError(
                f"scene/object_states for {object_name!r} is stale "
                f"(age={age:.2f}s > {timeout:.2f}s)"
            )
        return pose

    def _place_goal_callback(self, request: PlaceObject.Goal) -> GoalResponse:
        if not request.object_name.strip() or request.tool_frame not in (
            "Arm_L_Finger_TCP",
            "Arm_R_Finger_TCP",
        ):
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_reserved:
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    @staticmethod
    def _place_feedback(
        goal_handle: Any,
        phase: int,
        name: str,
        message: str,
        progress: float,
        attached: bool,
    ) -> None:
        feedback = PlaceObject.Feedback()
        feedback.phase = phase
        feedback.phase_name = name
        feedback.message = message
        feedback.progress = progress
        feedback.object_attached = attached
        goal_handle.publish_feedback(feedback)

    @staticmethod
    def _inactive_tool_frame(tool_frame: str) -> str:
        return (
            "Arm_R_Finger_TCP"
            if tool_frame == "Arm_L_Finger_TCP"
            else "Arm_L_Finger_TCP"
        )

    @staticmethod
    def _cancel_callback(_: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    @staticmethod
    def _feedback(
        goal_handle: Any,
        phase: int,
        name: str,
        message: str,
        progress: float,
        attached: bool,
    ) -> None:
        feedback = GraspObject.Feedback()
        feedback.phase = phase
        feedback.phase_name = name
        feedback.message = message
        feedback.progress = progress
        feedback.object_attached = attached
        goal_handle.publish_feedback(feedback)

    @staticmethod
    def _pose_values(message: PoseStamped) -> list[float]:
        pose = message.pose
        return [
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.w,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
        ]

    @staticmethod
    def _pose_message(values: Sequence[float], frame_id: str) -> PoseStamped:
        message = PoseStamped()
        message.header.frame_id = frame_id
        message.pose.position.x = values[0]
        message.pose.position.y = values[1]
        message.pose.position.z = values[2]
        message.pose.orientation.w = values[3]
        message.pose.orientation.x = values[4]
        message.pose.orientation.y = values[5]
        message.pose.orientation.z = values[6]
        return message

    def _wait_future(
        self,
        future: Any,
        timeout_sec: float,
        goal_handle: Any | None = None,
        cancel: Callable[[], Any] | None = None,
        guard: Callable[[], None] | None = None,
    ) -> Any:
        complete = threading.Event()
        future.add_done_callback(lambda _: complete.set())
        deadline = time.monotonic() + timeout_sec
        next_check = 0.0
        while rclpy.ok() and not complete.wait(0.05):
            if guard is not None and time.monotonic() >= next_check:
                try:
                    guard()
                except Exception:
                    if cancel is not None:
                        # Wait for stop acknowledgement before scene recovery.
                        self._wait_future(cancel(), 2.0)
                    raise
                next_check = time.monotonic() + float(self.get_parameter("grasp_check_period_sec").value)
            if goal_handle is not None and goal_handle.is_cancel_requested:
                if cancel is not None:
                    cancel()
                raise TaskCancelled()
            if time.monotonic() >= deadline:
                if cancel is not None:
                    cancel()
                raise TimeoutError(
                    f"operation timed out after {timeout_sec:.1f}s"
                )
        if not complete.is_set():
            raise RuntimeError("ROS shutdown while waiting for operation")
        exception = future.exception()
        if exception is not None:
            raise exception
        return future.result()

    def _send_action(
        self,
        client: ActionClient,
        request: Any,
        timeout_sec: float,
        goal_handle: Any,
        label: str,
        failure_code: int,
        feedback_callback: Callable[[Any], None] | None = None,
    ) -> Any:
        try:
            child = self._wait_future(
                client.send_goal_async(
                    request, feedback_callback=feedback_callback
                ),
                float(self.get_parameter("dependency_timeout_sec").value),
                goal_handle,
            )
            if child is None or not child.accepted:
                raise RuntimeError(f"{label} goal was rejected")
            wrapped = self._wait_future(
                child.get_result_async(),
                timeout_sec,
                goal_handle,
                child.cancel_goal_async,
                self._check_payload if self._guard_request is not None else None,
            )
            if wrapped is None:
                raise RuntimeError(f"{label} returned no result")
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"{label} ended with Action status {wrapped.status}")
            if self._guard_request is not None:
                self._check_payload()
            return wrapped.result
        except TaskCancelled:
            raise
        except Exception as exc:
            raise TaskFailure(failure_code, f"{label} failed: {exc}") from exc

    def _check_payload(self):
        request = self._guard_request
        if request is None:
            return
        try:
            self._call_attachment(
                self._simulated_attachment, UpdateObjectAttachment.Request.CHECK_GRASP,
                request.object_name, request.tool_frame, "physical grasp check",
            )
        except Exception as exc:
            self._grasp_lost = True
            failure_code = getattr(
                self,
                "_guard_failure_code",
                GraspObject.Result.TRAJECTORY_EXECUTION_FAILED,
            )
            raise TaskFailure(failure_code,
                              f"physical grasp lost or unverified: {exc}") from exc

    def _command_gripper(
        self,
        request,
        goal_handle,
        *,
        opening,
        feedback_fn=None,
        feedback_phase=None,
        feedback_progress=None,
        feedback_attached=False,
        failure_code=GraspObject.Result.TRAJECTORY_EXECUTION_FAILED,
        settle=None,
    ):
        client = self._gripper_clients[request.tool_frame]
        self._wait_for_endpoint(
            client.wait_for_server,
            timeout=float(self.get_parameter("dependency_timeout_sec").value),
            goal_handle=goal_handle, kind="action", name=request.tool_frame,
            label="gripper",
        )
        label = "opening_gripper" if opening else "closing_gripper"
        publish = self._feedback if feedback_fn is None else feedback_fn
        phase = (
            feedback_phase
            if feedback_phase is not None
            else (
                GraspObject.Feedback.PHASE_VALIDATING
                if opening
                else GraspObject.Feedback.PHASE_EXECUTING_INSERTION
            )
        )
        progress = (
            feedback_progress
            if feedback_progress is not None
            else (0.08 if opening else 0.52)
        )
        publish(
            goal_handle,
            phase,
            label,
            label,
            progress,
            feedback_attached,
        )
        goal = GripperCommand.Goal()
        parameter = "gripper_open_width_m" if opening else "gripper_closed_width_m"
        goal.command.position = float(self.get_parameter(parameter).value)
        goal.command.max_effort = float(self.get_parameter("gripper_max_effort_n").value)
        result = self._send_action(
            client, goal, float(self.get_parameter("gripper_timeout_sec").value),
            goal_handle, label, failure_code,
        )
        self.get_logger().info(
            f"{label}: width_m={result.position:.5f}, effort_n={result.effort:.3f}, "
            f"reached={result.reached_goal}, stalled={result.stalled}"
        )
        if not result.reached_goal and (opening or not result.stalled):
            raise TaskFailure(failure_code, f"{label} did not complete")
        should_settle = (not opening) if settle is None else bool(settle)
        if should_settle:
            # Closing/stall is not a grasp verdict. The simulation attachment
            # service independently gates on sustained bilateral target contact.
            deadline = time.monotonic() + float(self.get_parameter("gripper_settle_sec").value)
            while time.monotonic() < deadline:
                if goal_handle.is_cancel_requested:
                    raise TaskCancelled()
                if not rclpy.ok():
                    raise RuntimeError("ROS shutdown during gripper settling")
                time.sleep(0.02)

    def _execute_trajectory(
        self,
        trajectory: Any,
        goal_handle: Any,
        label: str,
        *,
        failure_code: int = GraspObject.Result.TRAJECTORY_EXECUTION_FAILED,
        goal_tolerance_rad: float | None = None,
    ) -> None:
        request = FollowJointTrajectory.Goal()
        request.trajectory = trajectory
        tolerance = goal_tolerance_rad
        if tolerance is None and label == "approach trajectory":
            tolerance = float(
                self.get_parameter("approach_goal_tolerance_rad").value
            )
        if tolerance is not None:
            request.goal_tolerance = [
                JointTolerance(name=name, position=float(tolerance))
                for name in trajectory.joint_names
            ]
        result = self._send_action(
            self._trajectory_executor,
            request,
            float(self.get_parameter("execution_timeout_sec").value),
            goal_handle,
            label,
            failure_code,
        )
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise TaskFailure(
                failure_code,
                f"{label} failed: {result.error_string}",
            )

    def _call_attachment(
        self,
        client: Any,
        operation: int,
        object_name: str,
        tool_frame: str,
        label: str,
        object_pose: PoseStamped | None = None,
    ) -> None:
        request = UpdateObjectAttachment.Request()
        request.operation = operation
        request.object_name = object_name
        request.link_name = tool_frame
        if object_pose is not None:
            request.use_object_pose = True
            request.object_pose = object_pose
        else:
            request.use_object_pose = False
        future = client.call_async(request)
        response = self._wait_future(
            future,
            float(self.get_parameter("service_timeout_sec").value),
        )
        if response is None or not response.success:
            message = "no response" if response is None else response.message
            raise RuntimeError(f"{label} failed: {message}")

    def _wait_for_endpoint(
        self,
        wait: Callable[..., bool],
        timeout: float,
        goal_handle: Any,
        kind: str,
        name: str,
        label: str,
    ) -> None:
        self.get_logger().info(
            f"waiting for {label}: {kind}={name!r}, timeout={timeout:.1f}s"
        )
        deadline = time.monotonic() + timeout
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                raise TaskCancelled("cancelled while waiting for dependencies")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                message = (
                    f"{label} {kind} {name!r} is unavailable after "
                    f"{timeout:.1f}s; the provider is still starting or exited"
                )
                self.get_logger().error(message)
                raise TaskFailure(
                    GraspObject.Result.DEPENDENCY_UNAVAILABLE, message
                )
            if wait(timeout_sec=min(0.5, remaining)):
                self.get_logger().info(
                    f"dependency ready: {kind}={name!r} ({label})"
                )
                return
        raise TaskFailure(
            GraspObject.Result.DEPENDENCY_UNAVAILABLE,
            f"ROS shutdown while waiting for {label} {kind} {name!r}",
        )

    def _wait_for_dependencies(self, goal_handle: Any) -> None:
        timeout = float(self.get_parameter("dependency_timeout_sec").value)
        action_dependencies = (
            (self._grasp_planner, self._grasp_planning_action, "grasp planner"),
            (
                self._cartesian_planner,
                self._cartesian_planning_action,
                "Cartesian planner",
            ),
            (
                self._trajectory_executor,
                self._trajectory_action,
                "trajectory executor",
            ),
        )
        service_dependencies = (
            (
                self._planner_attachment,
                self._planner_attachment_service,
                "planner attachment service",
            ),
            (
                self._simulated_attachment,
                self._simulated_attachment_service,
                "simulation attachment service",
            ),
        )
        for dependency, name, label in action_dependencies:
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_VALIDATING,
                "waiting_dependencies",
                f"waiting for {label} action {name!r}",
                0.06,
                False,
            )
            self._wait_for_endpoint(
                dependency.wait_for_server,
                timeout,
                goal_handle,
                "action",
                name,
                label,
            )
        for dependency, name, label in service_dependencies:
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_VALIDATING,
                "waiting_dependencies",
                f"waiting for {label} service {name!r}",
                0.08,
                False,
            )
            self._wait_for_endpoint(
                dependency.wait_for_service,
                timeout,
                goal_handle,
                "service",
                name,
                label,
            )

    def _planner_feedback_callback(
        self,
        goal_handle: Any,
        phase: int,
        phase_name: str,
        progress_start: float,
        progress_span: float,
        attached: bool,
        label: str,
        feedback_fn: Callable[..., None] | None = None,
    ) -> Callable[[Any], None]:
        publish = self._feedback if feedback_fn is None else feedback_fn

        def callback(message: Any) -> None:
            feedback = message.feedback
            progress = progress_start + progress_span * max(
                0.0, min(1.0, float(feedback.progress))
            )
            detail = (
                f"{label}: stage={int(feedback.stage)}, "
                f"attempt={int(feedback.current_attempt)}, "
                f"{feedback.stage_message}"
            )
            self.get_logger().info(detail)
            publish(
                goal_handle,
                phase,
                phase_name,
                detail,
                progress,
                attached,
            )

        return callback

    @staticmethod
    def _duration_seconds(duration: Any) -> float:
        return float(duration.sec) + float(duration.nanosec) * 1.0e-9

    def _prepare_planner_scene(
        self, request: GraspObject.Goal, state: GraspAttachmentState
    ) -> None:
        try:
            self._call_attachment(
                self._planner_attachment,
                UpdateObjectAttachment.Request.PREPARE_GRASP,
                request.object_name,
                request.tool_frame,
                "planner scene preparation",
            )
        except Exception as exc:
            raise TaskFailure(
                GraspObject.Result.SCENE_PREPARATION_FAILED,
                str(exc),
            ) from exc
        state.mark_planner_prepared()

    def _recover_partial_state(
        self,
        request: GraspObject.Goal,
        state: GraspAttachmentState,
    ) -> None:
        self._guard_request = None
        if self._grasp_lost and state.planner_attached:
            try:
                self._call_attachment(
                    self._planner_attachment, UpdateObjectAttachment.Request.DETACH,
                    request.object_name, request.tool_frame,
                    "remove lost payload collision model at measured object pose",
                )
                state.planner_attached = False
            except Exception as error:
                self.get_logger().error(f"lost payload cleanup failed; planner state uncertain: {error}")
        if state.needs_simulation_rollback:
            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.DETACH,
                    request.object_name,
                    request.tool_frame,
                    "simulation attachment rollback",
                )
                state.mark_simulation_detached()
            except Exception as error:
                self.get_logger().error(
                    f"simulation attachment rollback failed: {error}"
                )
        if state.needs_planner_restore:
            try:
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.RESTORE,
                    request.object_name,
                    request.tool_frame,
                    "planner scene restore",
                )
                state.mark_planner_restored()
            except Exception as error:
                self.get_logger().error(
                    f"planner scene restore failed: {error}"
                )

    def _resolve_grasp_candidates(
        self, request: GraspObject.Goal
    ) -> list[PoseStamped]:
        if request.grasp_candidates:
            return list(request.grasp_candidates)
        if not self._enable_auto_grasp_candidates or self._candidate_generator is None:
            raise TaskFailure(
                GraspObject.Result.INVALID_REQUEST,
                "grasp_candidates is empty and enable_auto_grasp_candidates is false",
            )
        try:
            measured = self._latest_object_pose(request.object_name)
        except Exception as exc:
            raise TaskFailure(
                GraspObject.Result.GRASP_PLANNING_FAILED,
                f"cannot auto-generate grasp candidates: {exc}",
            ) from exc
        max_candidates = int(self.get_parameter("max_grasp_candidates").value)
        generated = self._candidate_generator.generate(
            request.object_name,
            self._pose_values(measured),
            max_candidates=max_candidates,
        )
        if not generated:
            raise TaskFailure(
                GraspObject.Result.GRASP_PLANNING_FAILED,
                f"no valid grasp candidates generated for {request.object_name!r}",
            )
        frame_id = measured.header.frame_id or "base_Link"
        self.get_logger().info(
            f"auto-generated {len(generated)} grasp candidates for "
            f"{request.object_name!r} from measured scene pose"
        )
        return [self._pose_message(values, frame_id) for values in generated]

    def _grasp_plan(
        self,
        request: GraspObject.Goal,
        goal_handle: Any,
        candidates: Sequence[PoseStamped],
    ) -> Any:
        goal = PlanGraspMotion.Goal()
        goal.hold_inactive_arm = request.hold_inactive_arm
        goal.use_current_state = True
        goal.tool_frame = request.tool_frame
        goal.grasp_candidates = list(candidates)
        goal.approach_axis = request.approach_axis
        goal.approach_offset_m = request.approach_offset_m
        goal.approach_in_tool_frame = request.approach_in_tool_frame
        goal.path_position_tolerance = request.grasp_path_position_tolerance
        goal.path_orientation_tolerance = (
            request.grasp_path_orientation_tolerance
        )
        goal.request_id = request.request_id
        result = self._send_action(
            self._grasp_planner,
            goal,
            float(self.get_parameter("planning_timeout_sec").value),
            goal_handle,
            "grasp planning",
            GraspObject.Result.GRASP_PLANNING_FAILED,
            self._planner_feedback_callback(
                goal_handle,
                GraspObject.Feedback.PHASE_PLANNING_GRASP,
                "planning_grasp",
                0.15,
                0.14,
                False,
                "grasp planner",
            ),
        )
        self.get_logger().info(
            "grasp planner result: "
            f"success={result.success}, error_code={result.error_code}, "
            f"attempts={result.attempts}, planning_time_sec="
            f"{self._duration_seconds(result.planning_time):.3f}, "
            f"message={result.message!r}"
        )
        if not result.success:
            raise TaskFailure(
                GraspObject.Result.GRASP_PLANNING_FAILED,
                result.message,
            )
        return result

    def _lift_plan(
        self,
        request: GraspObject.Goal,
        selected_pose: PoseStamped,
        goal_handle: Any,
    ) -> Any:
        offset = (
            request.lift_offset.x,
            request.lift_offset.y,
            request.lift_offset.z,
        )
        target = offset_pose(self._pose_values(selected_pose), offset)
        goal = PlanCartesianPath.Goal()
        goal.hold_inactive_arm = request.hold_inactive_arm
        goal.use_current_state = True
        goal.tool_frame = request.tool_frame
        goal.waypoints = [
            self._pose_message(target, selected_pose.header.frame_id)
        ]
        goal.path_position_tolerance = request.lift_path_position_tolerance
        goal.path_orientation_tolerance = (
            request.lift_path_orientation_tolerance
        )
        goal.final_position_tolerance = request.lift_final_position_tolerance
        goal.final_orientation_tolerance = (
            request.lift_final_orientation_tolerance
        )
        goal.track_orientation = True
        goal.request_id = request.request_id
        goal.phase_name = "payload_lift"
        result = self._send_action(
            self._cartesian_planner,
            goal,
            float(self.get_parameter("planning_timeout_sec").value),
            goal_handle,
            "payload lift planning",
            GraspObject.Result.LIFT_PLANNING_FAILED,
            self._planner_feedback_callback(
                goal_handle,
                GraspObject.Feedback.PHASE_PLANNING_LIFT,
                "planning_lift",
                0.78,
                0.11,
                True,
                "Cartesian lift planner",
            ),
        )
        self.get_logger().info(
            "Cartesian lift planner result: "
            f"success={result.success}, error_code={result.error_code}, "
            f"attempts={result.attempts}, planning_time_sec="
            f"{self._duration_seconds(result.planning_time):.3f}, "
            f"message={result.message!r}"
        )
        if not result.success:
            raise TaskFailure(
                GraspObject.Result.LIFT_PLANNING_FAILED,
                result.message,
            )
        return result

    def _insertion_plan(self, request, selected_pose, goal_handle):
        """Replan the straight insertion from fresh measured state after approach."""
        goal = PlanCartesianPath.Goal()
        goal.use_current_state = True
        goal.tool_frame = request.tool_frame
        goal.hold_inactive_arm = request.hold_inactive_arm
        goal.waypoints = [selected_pose]
        goal.path_position_tolerance = request.grasp_path_position_tolerance
        goal.path_orientation_tolerance = request.grasp_path_orientation_tolerance
        goal.final_position_tolerance = float(self.get_parameter(
            "insertion_final_position_tolerance_m").value)
        goal.final_orientation_tolerance = float(self.get_parameter(
            "insertion_final_orientation_tolerance_rad").value)
        goal.track_orientation = True
        goal.request_id = request.request_id
        goal.phase_name = "grasp_insertion_from_measured_state"
        result = self._send_action(
            self._cartesian_planner, goal,
            float(self.get_parameter("planning_timeout_sec").value),
            goal_handle, "measured-state insertion planning",
            GraspObject.Result.GRASP_PLANNING_FAILED,
        )
        if not result.success:
            raise TaskFailure(GraspObject.Result.GRASP_PLANNING_FAILED, result.message)
        return result

    def _result(
        self,
        goal_handle: Any,
        code: int,
        message: str,
        state: GraspAttachmentState,
        selected_index: int = 0,
        selected_pose: PoseStamped | None = None,
    ) -> GraspObject.Result:
        result = GraspObject.Result()
        result.success = code == GraspObject.Result.SUCCESS
        result.error_code = code
        result.message = message
        result.selected_candidate_index = selected_index
        if selected_pose is not None:
            result.selected_grasp_pose = selected_pose
        result.object_attached = state.object_attached
        if code == GraspObject.Result.SUCCESS:
            goal_handle.succeed()
        elif code == GraspObject.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _execute(self, goal_handle: Any) -> GraspObject.Result:
        request = goal_handle.request
        state = GraspAttachmentState()
        self._guard_request = None
        self._guard_failure_code = GraspObject.Result.TRAJECTORY_EXECUTION_FAILED
        self._grasp_lost = False
        selected_index = 0
        selected_pose = None
        try:
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_VALIDATING,
                "validating",
                "checking dependencies and request",
                0.05,
                False,
            )
            lift = (
                float(request.lift_offset.x),
                float(request.lift_offset.y),
                float(request.lift_offset.z),
            )
            if not all(math.isfinite(value) for value in lift) or math.sqrt(
                sum(value * value for value in lift)
            ) < 1.0e-6:
                raise TaskFailure(
                    GraspObject.Result.INVALID_REQUEST,
                    "lift_offset must be finite and non-zero",
                )
            self._wait_for_dependencies(goal_handle)
            self._command_gripper(request, goal_handle, opening=True)
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_VALIDATING,
                "preparing_scene",
                "temporarily disabling the target planning obstacle",
                0.10,
                False,
            )
            self._prepare_planner_scene(request, state)
            if goal_handle.is_cancel_requested:
                raise TaskCancelled("cancelled after planner scene preparation")
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_PLANNING_GRASP,
                "planning_grasp",
                "selecting grasp and planning approach plus insertion",
                0.15,
                False,
            )
            candidates = self._resolve_grasp_candidates(request)
            grasp = self._grasp_plan(request, goal_handle, candidates)
            selected_index = int(grasp.selected_candidate_index)
            selected_pose = grasp.selected_grasp_pose

            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_EXECUTING_APPROACH,
                "executing_approach",
                "executing collision-checked approach",
                0.30,
                False,
            )
            self._execute_trajectory(
                grasp.approach_trajectory, goal_handle, "approach trajectory"
            )
            self._feedback(
                goal_handle, GraspObject.Feedback.PHASE_PLANNING_GRASP,
                "planning_insertion", "replanning insertion from measured approach endpoint",
                0.40, False,
            )
            insertion = self._insertion_plan(request, selected_pose, goal_handle)
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_EXECUTING_INSERTION,
                "executing_insertion",
                "executing Cartesian grasp insertion",
                0.45,
                False,
            )
            self._execute_trajectory(
                insertion.trajectory, goal_handle, "insertion trajectory"
            )
            self._command_gripper(request, goal_handle, opening=False)

            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_ATTACHING_SIMULATION,
                "attaching_simulation",
                "confirming physical grasp and registering slip monitoring",
                0.58,
                False,
            )
            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.ATTACH,
                    request.object_name,
                    request.tool_frame,
                    "simulation attachment",
                )
            except Exception as exc:
                raise TaskFailure(
                    GraspObject.Result.SIMULATION_ATTACHMENT_FAILED,
                    str(exc),
                ) from exc
            state.mark_simulation_attached()
            if goal_handle.is_cancel_requested:
                raise TaskCancelled("cancelled after simulation attachment")

            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_ATTACHING_PLANNER,
                "attaching_planner",
                "installing the CuRobo payload collision model",
                0.68,
                True,
            )
            try:
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.ATTACH,
                    request.object_name,
                    request.tool_frame,
                    "planner attachment",
                )
            except Exception as exc:
                raise TaskFailure(
                    GraspObject.Result.PLANNER_ATTACHMENT_FAILED,
                    str(exc),
                ) from exc
            state.mark_planner_attached()
            self._guard_request = request
            self._check_payload()
            if goal_handle.is_cancel_requested:
                raise TaskCancelled("cancelled with object attached")

            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_PLANNING_LIFT,
                "planning_lift",
                "planning payload-aware Cartesian lift",
                0.78,
                True,
            )
            lift_plan = self._lift_plan(request, selected_pose, goal_handle)
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_EXECUTING_LIFT,
                "executing_lift",
                "executing payload-aware lift",
                0.90,
                True,
            )
            self._execute_trajectory(
                lift_plan.trajectory, goal_handle, "payload lift trajectory"
            )
            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_COMPLETE,
                "complete",
                "physical grasp and lift complete; gripper maintains force",
                1.0,
                True,
            )
            return self._result(
                goal_handle,
                GraspObject.Result.SUCCESS,
                "grasp and payload lift completed",
                state,
                selected_index,
                selected_pose,
            )
        except TaskFailure as exc:
            self._recover_partial_state(request, state)
            return self._result(
                goal_handle,
                exc.code,
                str(exc),
                state,
                selected_index,
                selected_pose,
            )
        except Exception as exc:
            self.get_logger().error(
                f"grasp task failed: {type(exc).__name__}: {exc}"
            )
            self._recover_partial_state(request, state)
            return self._result(
                goal_handle,
                GraspObject.Result.INTERNAL_ERROR,
                f"{type(exc).__name__}: {exc}",
                state,
                selected_index,
                selected_pose,
            )
        finally:
            self._guard_request = None
            with self._goal_lock:
                self._goal_reserved = False

    def _wait_for_place_dependencies(self, goal_handle: Any) -> None:
        timeout = float(self.get_parameter("dependency_timeout_sec").value)
        action_dependencies = (
            (self._whole_body_planner, self._planning_action, "whole-body planner"),
            (
                self._cartesian_planner,
                self._cartesian_planning_action,
                "Cartesian planner",
            ),
            (
                self._trajectory_executor,
                self._trajectory_action,
                "trajectory executor",
            ),
        )
        service_dependencies = (
            (
                self._planner_attachment,
                self._planner_attachment_service,
                "planner attachment service",
            ),
            (
                self._simulated_attachment,
                self._simulated_attachment_service,
                "simulation attachment service",
            ),
        )
        for dependency, name, label in action_dependencies:
            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_VALIDATING,
                "waiting_dependencies",
                f"waiting for {label} action {name!r}",
                0.06,
                True,
            )
            self._wait_for_endpoint(
                dependency.wait_for_server,
                timeout,
                goal_handle,
                "action",
                name,
                label,
            )
        for dependency, name, label in service_dependencies:
            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_VALIDATING,
                "waiting_dependencies",
                f"waiting for {label} service {name!r}",
                0.08,
                True,
            )
            self._wait_for_endpoint(
                dependency.wait_for_service,
                timeout,
                goal_handle,
                "service",
                name,
                label,
            )

    def _transport_plan(
        self,
        request: PlaceObject.Goal,
        pre_place_pose: PoseStamped,
        goal_handle: Any,
    ) -> Any:
        goal = PlanWholeBody.Goal()
        goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE
        goal.use_current_state = True
        tool_goal = ToolPoseGoal()
        tool_goal.link_name = request.tool_frame
        tool_goal.pose = pre_place_pose
        tool_goal.position_tolerance = float(
            self.get_parameter("place_final_position_tolerance_m").value
        )
        tool_goal.orientation_tolerance = float(
            self.get_parameter("place_final_orientation_tolerance_rad").value
        )
        goal.tool_goals = [tool_goal]
        goal.hold_links = [self._inactive_tool_frame(request.tool_frame)]
        goal.request_id = request.request_id
        goal.phase_name = "payload_transport"
        result = self._send_action(
            self._whole_body_planner,
            goal,
            float(self.get_parameter("planning_timeout_sec").value),
            goal_handle,
            "payload transport planning",
            PlaceObject.Result.TRANSPORT_PLANNING_FAILED,
            self._planner_feedback_callback(
                goal_handle,
                PlaceObject.Feedback.PHASE_PLANNING_TRANSPORT,
                "planning_transport",
                0.15,
                0.14,
                True,
                "whole-body transport planner",
                feedback_fn=self._place_feedback,
            ),
        )
        self.get_logger().info(
            "transport planner result: "
            f"success={result.success}, error_code={result.error_code}, "
            f"attempts={result.attempts}, planning_time_sec="
            f"{self._duration_seconds(result.planning_time):.3f}, "
            f"message={result.message!r}"
        )
        if not result.success:
            raise TaskFailure(
                PlaceObject.Result.TRANSPORT_PLANNING_FAILED,
                result.message,
            )
        return result

    def _place_cartesian_plan(
        self,
        request: PlaceObject.Goal,
        target_pose: PoseStamped,
        goal_handle: Any,
        *,
        path_position_tolerance: float,
        path_orientation_tolerance: float,
        phase_name: str,
        label: str,
        failure_code: int,
        feedback_phase: int,
        feedback_name: str,
        progress_start: float,
        progress_span: float,
        attached: bool,
    ) -> Any:
        goal = PlanCartesianPath.Goal()
        goal.hold_inactive_arm = request.hold_inactive_arm
        goal.use_current_state = True
        goal.tool_frame = request.tool_frame
        goal.waypoints = [target_pose]
        goal.path_position_tolerance = float(path_position_tolerance)
        goal.path_orientation_tolerance = float(path_orientation_tolerance)
        goal.final_position_tolerance = float(
            self.get_parameter("place_final_position_tolerance_m").value
        )
        goal.final_orientation_tolerance = float(
            self.get_parameter("place_final_orientation_tolerance_rad").value
        )
        goal.track_orientation = True
        goal.request_id = request.request_id
        goal.phase_name = phase_name
        result = self._send_action(
            self._cartesian_planner,
            goal,
            float(self.get_parameter("planning_timeout_sec").value),
            goal_handle,
            label,
            failure_code,
            self._planner_feedback_callback(
                goal_handle,
                feedback_phase,
                feedback_name,
                progress_start,
                progress_span,
                attached,
                label,
                feedback_fn=self._place_feedback,
            ),
        )
        self.get_logger().info(
            f"{label} result: "
            f"success={result.success}, error_code={result.error_code}, "
            f"attempts={result.attempts}, planning_time_sec="
            f"{self._duration_seconds(result.planning_time):.3f}, "
            f"message={result.message!r}"
        )
        if not result.success:
            raise TaskFailure(failure_code, result.message)
        return result

    def _place_result(
        self,
        goal_handle: Any,
        code: int,
        message: str,
        attached: bool,
    ) -> PlaceObject.Result:
        result = PlaceObject.Result()
        result.success = code == PlaceObject.Result.SUCCESS
        result.error_code = code
        result.message = message
        result.object_attached = attached
        if code == PlaceObject.Result.SUCCESS:
            goal_handle.succeed()
        elif code == PlaceObject.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _recover_lost_place_payload(
        self, request: PlaceObject.Goal, attached: bool
    ) -> bool:
        self._guard_request = None
        if not (self._grasp_lost and attached):
            return attached
        try:
            measured = self._latest_object_pose(request.object_name)
        except Exception:
            measured = None
        try:
            self._call_attachment(
                self._planner_attachment,
                UpdateObjectAttachment.Request.DETACH,
                request.object_name,
                request.tool_frame,
                "remove lost payload collision model during place",
                object_pose=measured,
            )
        except Exception as error:
            self.get_logger().error(
                f"lost payload planner cleanup failed during place: {error}"
            )
        try:
            self._call_attachment(
                self._simulated_attachment,
                UpdateObjectAttachment.Request.DETACH,
                request.object_name,
                request.tool_frame,
                "remove lost simulation attachment during place",
            )
        except Exception as error:
            self.get_logger().error(
                f"lost payload simulation cleanup failed during place: {error}"
            )
        return False

    def _execute_place(self, goal_handle: Any) -> PlaceObject.Result:
        request = goal_handle.request
        attached = False
        self._guard_request = None
        self._guard_failure_code = PlaceObject.Result.TRAJECTORY_EXECUTION_FAILED
        self._grasp_lost = False
        try:
            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_VALIDATING,
                "validating",
                "checking place dependencies and request",
                0.05,
                False,
            )
            frame_id = request.place_pose.header.frame_id or "base_Link"
            if frame_id != "base_Link":
                raise TaskFailure(
                    PlaceObject.Result.INVALID_REQUEST,
                    f"place_pose frame_id must be 'base_Link', got {frame_id!r}",
                )
            pre_offset = (
                float(request.pre_place_offset.x),
                float(request.pre_place_offset.y),
                float(request.pre_place_offset.z),
            )
            retreat_offset = (
                float(request.retreat_offset.x),
                float(request.retreat_offset.y),
                float(request.retreat_offset.z),
            )
            for label, vector in (
                ("pre_place_offset", pre_offset),
                ("retreat_offset", retreat_offset),
            ):
                if not all(math.isfinite(v) for v in vector) or math.sqrt(
                    sum(v * v for v in vector)
                ) < 1.0e-6:
                    raise TaskFailure(
                        PlaceObject.Result.INVALID_REQUEST,
                        f"{label} must be finite and non-zero",
                    )
            for label, value in (
                ("place_path_position_tolerance", request.place_path_position_tolerance),
                (
                    "place_path_orientation_tolerance",
                    request.place_path_orientation_tolerance,
                ),
                (
                    "retreat_path_position_tolerance",
                    request.retreat_path_position_tolerance,
                ),
                (
                    "retreat_path_orientation_tolerance",
                    request.retreat_path_orientation_tolerance,
                ),
            ):
                if not math.isfinite(float(value)) or float(value) <= 0.0:
                    raise TaskFailure(
                        PlaceObject.Result.INVALID_REQUEST,
                        f"{label} must be finite and positive",
                    )

            self._wait_for_place_dependencies(goal_handle)

            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.CHECK_GRASP,
                    request.object_name,
                    request.tool_frame,
                    "pre-place physical grasp check",
                )
            except Exception as exc:
                raise TaskFailure(
                    PlaceObject.Result.GRASP_NOT_CONFIRMED,
                    f"cannot place without confirmed physical grasp: {exc}",
                ) from exc
            attached = True
            self._guard_request = request

            place_values = self._pose_values(request.place_pose)
            pre_place_pose = self._pose_message(
                offset_pose(place_values, pre_offset), frame_id
            )
            retreat_pose = self._pose_message(
                offset_pose(place_values, retreat_offset), frame_id
            )

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_PLANNING_TRANSPORT,
                "planning_transport",
                "planning collision-checked transport to pre-place pose",
                0.15,
                True,
            )
            transport = self._transport_plan(request, pre_place_pose, goal_handle)

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_EXECUTING_TRANSPORT,
                "executing_transport",
                "executing payload transport to pre-place pose",
                0.30,
                True,
            )
            self._execute_trajectory(
                transport.trajectory,
                goal_handle,
                "payload transport trajectory",
                failure_code=PlaceObject.Result.TRAJECTORY_EXECUTION_FAILED,
                goal_tolerance_rad=float(
                    self.get_parameter("transport_goal_tolerance_rad").value
                ),
            )

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_PLANNING_PLACE,
                "planning_place",
                "planning Cartesian descent to place pose",
                0.45,
                True,
            )
            descent = self._place_cartesian_plan(
                request,
                request.place_pose,
                goal_handle,
                path_position_tolerance=request.place_path_position_tolerance,
                path_orientation_tolerance=request.place_path_orientation_tolerance,
                phase_name="payload_place_descent",
                label="place descent planning",
                failure_code=PlaceObject.Result.PLACE_PLANNING_FAILED,
                feedback_phase=PlaceObject.Feedback.PHASE_PLANNING_PLACE,
                feedback_name="planning_place",
                progress_start=0.45,
                progress_span=0.09,
                attached=True,
            )

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_EXECUTING_PLACE,
                "executing_place",
                "executing Cartesian descent to place pose",
                0.55,
                True,
            )
            self._execute_trajectory(
                descent.trajectory,
                goal_handle,
                "place descent trajectory",
                failure_code=PlaceObject.Result.TRAJECTORY_EXECUTION_FAILED,
            )

            # Disable slip guard before intentional gripper release.
            self._guard_request = None
            self._command_gripper(
                request,
                goal_handle,
                opening=True,
                feedback_fn=self._place_feedback,
                feedback_phase=PlaceObject.Feedback.PHASE_OPENING_GRIPPER,
                feedback_progress=0.68,
                feedback_attached=True,
                failure_code=PlaceObject.Result.RELEASE_FAILED,
                settle=True,
            )

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_DETACHING_PLANNER,
                "detaching_planner",
                "detaching payload in planner at measured scene pose",
                0.76,
                True,
            )
            try:
                measured_pose = self._latest_object_pose(request.object_name)
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.DETACH,
                    request.object_name,
                    request.tool_frame,
                    "planner payload detach",
                    object_pose=measured_pose,
                )
            except Exception as exc:
                raise TaskFailure(
                    PlaceObject.Result.DETACH_FAILED, str(exc)
                ) from exc

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_DETACHING_SIMULATION,
                "detaching_simulation",
                "clearing simulation grasp monitor",
                0.82,
                False,
            )
            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.DETACH,
                    request.object_name,
                    request.tool_frame,
                    "simulation attachment detach",
                )
            except Exception as exc:
                raise TaskFailure(
                    PlaceObject.Result.DETACH_FAILED, str(exc)
                ) from exc
            attached = False

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_PLANNING_RETREAT,
                "planning_retreat",
                "planning Cartesian retreat after release",
                0.88,
                False,
            )
            # Temporarily disable only the just-released target obstacle while
            # the open fingers withdraw vertically from around it; the table
            # and all other obstacles remain active.
            self._call_attachment(
                self._planner_attachment,
                UpdateObjectAttachment.Request.PREPARE_GRASP,
                request.object_name,
                request.tool_frame,
                "temporarily disabling released object for retreat",
            )
            try:
                retreat = self._place_cartesian_plan(
                    request,
                    retreat_pose,
                    goal_handle,
                    path_position_tolerance=request.retreat_path_position_tolerance,
                    path_orientation_tolerance=request.retreat_path_orientation_tolerance,
                    phase_name="post_place_retreat",
                    label="post-place retreat planning",
                    failure_code=PlaceObject.Result.RETREAT_PLANNING_FAILED,
                    feedback_phase=PlaceObject.Feedback.PHASE_PLANNING_RETREAT,
                    feedback_name="planning_retreat",
                    progress_start=0.88,
                    progress_span=0.05,
                    attached=False,
                )

                self._place_feedback(
                    goal_handle,
                    PlaceObject.Feedback.PHASE_EXECUTING_RETREAT,
                    "executing_retreat",
                    "executing Cartesian retreat after release",
                    0.94,
                    False,
                )
                self._execute_trajectory(
                    retreat.trajectory,
                    goal_handle,
                    "post-place retreat trajectory",
                    failure_code=PlaceObject.Result.TRAJECTORY_EXECUTION_FAILED,
                )
            finally:
                try:
                    self._call_attachment(
                        self._planner_attachment,
                        UpdateObjectAttachment.Request.RESTORE,
                        request.object_name,
                        request.tool_frame,
                        "restoring released object obstacle after retreat",
                    )
                except Exception as exc:
                    self.get_logger().warning(
                        f"failed to restore released obstacle {request.object_name!r}: {exc}"
                    )

            self._place_feedback(
                goal_handle,
                PlaceObject.Feedback.PHASE_COMPLETE,
                "complete",
                "place, detach, and retreat completed",
                1.0,
                False,
            )
            return self._place_result(
                goal_handle,
                PlaceObject.Result.SUCCESS,
                "place, detach, and retreat completed",
                False,
            )
        except TaskCancelled as exc:
            attached = self._recover_lost_place_payload(request, attached)
            return self._place_result(
                goal_handle, PlaceObject.Result.CANCELLED, str(exc), attached
            )
        except TaskFailure as exc:
            attached = self._recover_lost_place_payload(request, attached)
            return self._place_result(goal_handle, exc.code, str(exc), attached)
        except Exception as exc:
            self.get_logger().error(
                f"place task failed: {type(exc).__name__}: {exc}"
            )
            attached = self._recover_lost_place_payload(request, attached)
            return self._place_result(
                goal_handle,
                PlaceObject.Result.INTERNAL_ERROR,
                f"{type(exc).__name__}: {exc}",
                attached,
            )
        finally:
            self._guard_request = None
            with self._goal_lock:
                self._goal_reserved = False

    def destroy_node(self) -> bool:
        self._action_server.destroy()
        self._place_action_server.destroy()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    """Run the simulation grasp task coordinator."""
    rclpy.init(args=args)
    node = GraspTaskCoordinatorNode()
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
