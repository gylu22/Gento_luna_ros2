"""Coordinate dual-arm synchronized pick-and-place with automatic fallback."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory, GripperCommand
from control_msgs.msg import JointTolerance
from gento_luna_interfaces.action import (
    DualArmPickPlace,
    GraspObject,
    PlaceObject,
    PlanCartesianPath,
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
from .pick_and_place_client import _match_place_orientation

LEFT_TCP = "Arm_L_Finger_TCP"
RIGHT_TCP = "Arm_R_Finger_TCP"


class DualTaskFailure(RuntimeError):
    """Dual-arm failure carrying a DualArmPickPlace.Result error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class DualTaskCancelled(DualTaskFailure):
    """Cancellation observed during a dual-arm pick-and-place transaction."""

    def __init__(self, message: str = "dual-arm task cancelled") -> None:
        super().__init__(DualArmPickPlace.Result.CANCELLED, message)


def check_dual_pair_geometry(
    left_pose_wxyz: Sequence[float],
    right_pose_wxyz: Sequence[float],
    min_separation_m: float,
) -> tuple[bool, str]:
    """Level-0 fast geometric check: non-crossed sides and sufficient spacing."""
    lx, ly = float(left_pose_wxyz[0]), float(left_pose_wxyz[1])
    rx, ry = float(right_pose_wxyz[0]), float(right_pose_wxyz[1])
    if ly < ry:
        return (
            False,
            f"left object (y={ly:.3f}) is to the right of right object (y={ry:.3f})",
        )
    sep = math.hypot(lx - rx, ly - ry)
    if sep < float(min_separation_m):
        return (
            False,
            f"objects are too close for dual-arm sync (dist={sep:.3f}m < {min_separation_m:.3f}m)",
        )
    return True, "ok"


class DualArmCoordinatorNode(Node):
    """Plan-A dual-arm coordinator: sync free-space motion + staggered short segments + fallback."""

    def __init__(self) -> None:
        super().__init__("dual_arm_coordinator_node")
        self.declare_parameter("planning_action", "plan_whole_body")
        self.declare_parameter("cartesian_planning_action", "plan_cartesian_path")
        self.declare_parameter("trajectory_action", "follow_joint_trajectory")
        self.declare_parameter("grasp_action", "grasp_object")
        self.declare_parameter("place_action", "place_object")
        self.declare_parameter("object_states_topic", "scene/object_states")
        self.declare_parameter("planner_attachment_service", "update_object_attachment")
        self.declare_parameter(
            "simulated_attachment_service", "set_simulated_attachment"
        )
        self.declare_parameter("left_gripper_action", "left_gripper/gripper_command")
        self.declare_parameter("right_gripper_action", "right_gripper/gripper_command")
        self.declare_parameter("grasp_templates_file", "")
        self.declare_parameter("min_dual_object_separation_m", 0.25)
        self.declare_parameter("dual_planning_timeout_sec", 25.0)
        self.declare_parameter("dependency_timeout_sec", 60.0)
        self.declare_parameter("execution_timeout_sec", 180.0)
        self.declare_parameter("service_timeout_sec", 5.0)
        self.declare_parameter("object_state_timeout_sec", 1.0)
        self.declare_parameter("gripper_open_width_m", 0.08)
        self.declare_parameter("gripper_closed_width_m", 0.0)
        self.declare_parameter("gripper_max_effort_n", 25.0)
        self.declare_parameter("gripper_timeout_sec", 8.0)
        self.declare_parameter("gripper_settle_sec", 0.3)
        self.declare_parameter("grasp_check_period_sec", 0.1)
        self.declare_parameter("approach_goal_tolerance_rad", 0.02)
        self.declare_parameter("transport_goal_tolerance_rad", 0.02)
        self.declare_parameter("insertion_final_position_tolerance_m", 0.005)
        self.declare_parameter("insertion_final_orientation_tolerance_rad", 0.05)
        self.declare_parameter("place_final_position_tolerance_m", 0.008)
        self.declare_parameter("place_final_orientation_tolerance_rad", 0.05)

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

        cb = ReentrantCallbackGroup()
        self._whole_body_planner = ActionClient(
            self,
            PlanWholeBody,
            str(self.get_parameter("planning_action").value),
            callback_group=cb,
        )
        self._cartesian_planner = ActionClient(
            self,
            PlanCartesianPath,
            str(self.get_parameter("cartesian_planning_action").value),
            callback_group=cb,
        )
        self._trajectory_executor = ActionClient(
            self,
            FollowJointTrajectory,
            str(self.get_parameter("trajectory_action").value),
            callback_group=cb,
        )
        self._single_grasp = ActionClient(
            self,
            GraspObject,
            str(self.get_parameter("grasp_action").value),
            callback_group=cb,
        )
        self._single_place = ActionClient(
            self,
            PlaceObject,
            str(self.get_parameter("place_action").value),
            callback_group=cb,
        )
        self._gripper_clients = {
            LEFT_TCP: ActionClient(
                self,
                GripperCommand,
                str(self.get_parameter("left_gripper_action").value),
                callback_group=cb,
            ),
            RIGHT_TCP: ActionClient(
                self,
                GripperCommand,
                str(self.get_parameter("right_gripper_action").value),
                callback_group=cb,
            ),
        }
        self._planner_attachment = self.create_client(
            UpdateObjectAttachment,
            str(self.get_parameter("planner_attachment_service").value),
            callback_group=cb,
        )
        self._simulated_attachment = self.create_client(
            UpdateObjectAttachment,
            str(self.get_parameter("simulated_attachment_service").value),
            callback_group=cb,
        )

        self._object_states_lock = threading.Lock()
        self._object_states: dict[str, tuple[PoseStamped, float]] = {}
        self._object_states_sub = self.create_subscription(
            SceneObjectStateArray,
            str(self.get_parameter("object_states_topic").value),
            self._object_states_callback,
            10,
            callback_group=cb,
        )

        self._goal_lock = threading.Lock()
        self._goal_reserved = False
        self._active_guards: dict[str, str] = {}  # tool_frame -> object_name
        self._action_server = ActionServer(
            self,
            DualArmPickPlace,
            "dual_arm_pick_place",
            execute_callback=self._execute,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=cb,
        )
        self.get_logger().info("dual_arm_coordinator_node ready")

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
            raise RuntimeError(f"no scene/object_states sample for {object_name!r}")
        pose, stamp = entry
        age = time.monotonic() - stamp
        if age > timeout:
            raise RuntimeError(
                f"scene/object_states for {object_name!r} is stale (age={age:.2f}s)"
            )
        return pose

    @staticmethod
    def _pose_values(message: PoseStamped) -> list[float]:
        p = message.pose
        return [
            p.position.x,
            p.position.y,
            p.position.z,
            p.orientation.w,
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
        ]

    @staticmethod
    def _pose_message(values: Sequence[float], frame_id: str = "base_Link") -> PoseStamped:
        msg = PoseStamped()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(values[0])
        msg.pose.position.y = float(values[1])
        msg.pose.position.z = float(values[2])
        msg.pose.orientation.w = float(values[3])
        msg.pose.orientation.x = float(values[4])
        msg.pose.orientation.y = float(values[5])
        msg.pose.orientation.z = float(values[6])
        return msg

    @staticmethod
    def _feedback(
        goal_handle: Any, phase: int, name: str, message: str, progress: float
    ) -> None:
        fb = DualArmPickPlace.Feedback()
        fb.phase = phase
        fb.phase_name = name
        fb.message = message
        fb.progress = float(progress)
        goal_handle.publish_feedback(fb)

    def _goal_callback(self, request: DualArmPickPlace.Goal) -> GoalResponse:
        left_name = request.left_object_name.strip()
        right_name = request.right_object_name.strip()
        if not left_name or not right_name or left_name == right_name:
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_reserved:
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    @staticmethod
    def _cancel_callback(_: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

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
                        self._wait_future(cancel(), 2.0)
                    raise
                next_check = time.monotonic() + float(
                    self.get_parameter("grasp_check_period_sec").value
                )
            if goal_handle is not None and goal_handle.is_cancel_requested:
                if cancel is not None:
                    cancel()
                raise DualTaskCancelled()
            if time.monotonic() >= deadline:
                if cancel is not None:
                    cancel()
                raise TimeoutError(f"operation timed out after {timeout_sec:.1f}s")
        if not complete.is_set():
            raise RuntimeError("ROS shutdown while waiting for operation")
        exc = future.exception()
        if exc is not None:
            raise exc
        return future.result()

    def _send_action(
        self,
        client: ActionClient,
        goal: Any,
        timeout_sec: float,
        goal_handle: Any,
        label: str,
        failure_code: int,
        *,
        use_guards: bool = False,
        feedback_callback: Callable[[Any], None] | None = None,
    ) -> Any:
        try:
            child = self._wait_future(
                client.send_goal_async(goal, feedback_callback=feedback_callback),
                float(self.get_parameter("dependency_timeout_sec").value),
                goal_handle,
            )
            if child is None or not child.accepted:
                raise RuntimeError(f"{label} goal was rejected")
            guard = self._check_active_payloads if (use_guards and self._active_guards) else None
            wrapped = self._wait_future(
                child.get_result_async(),
                timeout_sec,
                goal_handle,
                child.cancel_goal_async,
                guard,
            )
            if wrapped is None:
                raise RuntimeError(f"{label} returned no result")
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
                detail = ""
                if wrapped.result is not None:
                    detail = (
                        getattr(wrapped.result, "message", "")
                        or getattr(wrapped.result, "error_string", "")
                    )
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(
                    f"{label} ended with Action status {wrapped.status}{suffix}"
                )
            if guard is not None:
                self._check_active_payloads()
            return wrapped.result
        except DualTaskCancelled:
            raise
        except DualTaskFailure:
            raise
        except Exception as exc:
            raise DualTaskFailure(failure_code, f"{label} failed: {exc}") from exc

    def _call_attachment(
        self,
        client: Any,
        operation: int,
        object_name: str,
        tool_frame: str,
        label: str,
        object_pose: PoseStamped | None = None,
    ) -> None:
        req = UpdateObjectAttachment.Request()
        req.operation = operation
        req.object_name = object_name
        req.link_name = tool_frame
        if object_pose is not None:
            req.use_object_pose = True
            req.object_pose = object_pose
        else:
            req.use_object_pose = False
        resp = self._wait_future(
            client.call_async(req),
            float(self.get_parameter("service_timeout_sec").value),
        )
        if resp is None or not resp.success:
            msg = "no response" if resp is None else resp.message
            raise RuntimeError(f"{label} failed: {msg}")

    def _check_active_payloads(self) -> None:
        for tool_frame, object_name in list(self._active_guards.items()):
            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.CHECK_GRASP,
                    object_name,
                    tool_frame,
                    f"physical grasp check ({tool_frame}/{object_name})",
                )
            except Exception as exc:
                raise DualTaskFailure(
                    DualArmPickPlace.Result.TRAJECTORY_EXECUTION_FAILED,
                    f"physical grasp lost on {tool_frame} ({object_name}): {exc}",
                ) from exc

    def _command_gripper(
        self,
        tool_frame: str,
        goal_handle: Any,
        *,
        opening: bool,
        settle: bool | None = None,
    ) -> None:
        client = self._gripper_clients[tool_frame]
        if not client.wait_for_server(
            timeout_sec=float(self.get_parameter("dependency_timeout_sec").value)
        ):
            raise DualTaskFailure(
                DualArmPickPlace.Result.DEPENDENCY_UNAVAILABLE,
                f"gripper action for {tool_frame} unavailable",
            )
        goal = GripperCommand.Goal()
        param = "gripper_open_width_m" if opening else "gripper_closed_width_m"
        goal.command.position = float(self.get_parameter(param).value)
        goal.command.max_effort = float(
            self.get_parameter("gripper_max_effort_n").value
        )
        result = self._send_action(
            client,
            goal,
            float(self.get_parameter("gripper_timeout_sec").value),
            goal_handle,
            f"{'open' if opening else 'close'} {tool_frame}",
            DualArmPickPlace.Result.GRASP_FAILED
            if not opening
            else DualArmPickPlace.Result.PLACE_FAILED,
        )
        if not result.reached_goal and (opening or not result.stalled):
            raise DualTaskFailure(
                DualArmPickPlace.Result.GRASP_FAILED
                if not opening
                else DualArmPickPlace.Result.PLACE_FAILED,
                f"gripper command did not complete on {tool_frame}",
            )
        should_settle = (not opening) if settle is None else bool(settle)
        if should_settle:
            deadline = time.monotonic() + float(
                self.get_parameter("gripper_settle_sec").value
            )
            while time.monotonic() < deadline:
                if goal_handle.is_cancel_requested:
                    raise DualTaskCancelled()
                time.sleep(0.02)

    def _execute_trajectory(
        self,
        trajectory: Any,
        goal_handle: Any,
        label: str,
        *,
        goal_tolerance_rad: float | None = None,
    ) -> None:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        if goal_tolerance_rad is not None:
            goal.goal_tolerance = [
                JointTolerance(name=name, position=float(goal_tolerance_rad))
                for name in trajectory.joint_names
            ]
        result = self._send_action(
            self._trajectory_executor,
            goal,
            float(self.get_parameter("execution_timeout_sec").value),
            goal_handle,
            label,
            DualArmPickPlace.Result.TRAJECTORY_EXECUTION_FAILED,
            use_guards=True,
        )
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise DualTaskFailure(
                DualArmPickPlace.Result.TRAJECTORY_EXECUTION_FAILED,
                f"{label} failed: {result.error_string}",
            )

    def _plan_dual_pose(
        self,
        left_pose: PoseStamped,
        right_pose: PoseStamped,
        goal_handle: Any,
        *,
        phase_name: str,
        request_id: str,
        pos_tol: float,
        ori_tol: float,
        max_attempts: int = 5,
    ) -> Any | None:
        """Plan simultaneous dual-arm tool pose motion via PlanWholeBody (multi_tool_pose)."""
        goal = PlanWholeBody.Goal()
        goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE
        goal.use_current_state = True
        goal.max_attempts = max_attempts
        goal.request_id = request_id
        goal.phase_name = phase_name
        left_goal = ToolPoseGoal()
        left_goal.link_name = LEFT_TCP
        left_goal.pose = left_pose
        left_goal.position_tolerance = float(pos_tol)
        left_goal.orientation_tolerance = float(ori_tol)
        right_goal = ToolPoseGoal()
        right_goal.link_name = RIGHT_TCP
        right_goal.pose = right_pose
        right_goal.position_tolerance = float(pos_tol)
        right_goal.orientation_tolerance = float(ori_tol)
        goal.tool_goals = [left_goal, right_goal]
        goal.hold_links = []
        try:
            result = self._send_action(
                self._whole_body_planner,
                goal,
                float(self.get_parameter("dual_planning_timeout_sec").value),
                goal_handle,
                f"dual {phase_name} planning",
                DualArmPickPlace.Result.APPROACH_PLANNING_FAILED,
            )
            return result if result.success else None
        except DualTaskCancelled:
            raise
        except DualTaskFailure as exc:
            self.get_logger().warning(f"dual {phase_name} planning failed: {exc}")
            return None

    def _plan_and_execute_cartesian(
        self,
        tool_frame: str,
        target_pose: PoseStamped,
        goal_handle: Any,
        *,
        phase_name: str,
        request_id: str,
        final_pos_tol: float,
        final_ori_tol: float,
        failure_code: int,
    ) -> None:
        goal = PlanCartesianPath.Goal()
        goal.use_current_state = True
        goal.tool_frame = tool_frame
        goal.hold_inactive_arm = True
        goal.waypoints = [target_pose]
        goal.path_position_tolerance = 0.02
        goal.path_orientation_tolerance = math.radians(10.0)
        goal.final_position_tolerance = float(final_pos_tol)
        goal.final_orientation_tolerance = float(final_ori_tol)
        goal.track_orientation = True
        goal.request_id = request_id
        goal.phase_name = phase_name
        result = self._send_action(
            self._cartesian_planner,
            goal,
            float(self.get_parameter("dual_planning_timeout_sec").value),
            goal_handle,
            f"{phase_name} ({tool_frame})",
            failure_code,
        )
        if not result.success:
            raise DualTaskFailure(failure_code, result.message)
        self._execute_trajectory(result.trajectory, goal_handle, phase_name)

    def _run_single_arm_pick_place(
        self,
        object_name: str,
        tool_frame: str,
        place_pose: PoseStamped,
        request: DualArmPickPlace.Goal,
        goal_handle: Any,
    ) -> None:
        grasp_goal = GraspObject.Goal()
        grasp_goal.object_name = object_name
        grasp_goal.tool_frame = tool_frame
        grasp_goal.hold_inactive_arm = False
        grasp_goal.grasp_candidates = []  # auto-candidates on grasp_task_coordinator_node
        grasp_goal.approach_axis = GraspObject.Goal.AXIS_Y
        grasp_goal.approach_offset_m = float(request.approach_offset_m)
        grasp_goal.approach_in_tool_frame = True
        grasp_goal.grasp_path_position_tolerance = 0.02
        grasp_goal.grasp_path_orientation_tolerance = math.radians(10.0)
        grasp_goal.lift_offset = request.lift_offset
        grasp_goal.lift_path_position_tolerance = 0.02
        grasp_goal.lift_path_orientation_tolerance = math.radians(10.0)
        grasp_goal.lift_final_position_tolerance = 0.005
        grasp_goal.lift_final_orientation_tolerance = 0.05
        grasp_goal.request_id = f"{request.request_id}_seq_{object_name}"

        grasp_res = self._send_action(
            self._single_grasp,
            grasp_goal,
            float(self.get_parameter("execution_timeout_sec").value),
            goal_handle,
            f"sequential grasp ({object_name})",
            DualArmPickPlace.Result.GRASP_FAILED,
        )
        if not grasp_res.success:
            raise DualTaskFailure(
                DualArmPickPlace.Result.GRASP_FAILED, grasp_res.message
            )

        target_place = PoseStamped()
        target_place.header = place_pose.header
        target_place.pose = place_pose.pose
        if request.match_grasp_orientation:
            q = _match_place_orientation(grasp_res.selected_grasp_pose, target_place)
            target_place.pose.orientation.w = q[0]
            target_place.pose.orientation.x = q[1]
            target_place.pose.orientation.y = q[2]
            target_place.pose.orientation.z = q[3]

        self._run_single_arm_place_only(
            object_name, tool_frame, target_place, request, goal_handle
        )

    def _run_single_arm_place_only(
        self,
        object_name: str,
        tool_frame: str,
        place_pose: PoseStamped,
        request: DualArmPickPlace.Goal,
        goal_handle: Any,
    ) -> None:
        place_goal = PlaceObject.Goal()
        place_goal.object_name = object_name
        place_goal.tool_frame = tool_frame
        place_goal.hold_inactive_arm = False
        place_goal.place_pose = place_pose
        place_goal.pre_place_offset = request.pre_place_offset
        place_goal.retreat_offset = request.retreat_offset
        place_goal.place_path_position_tolerance = 0.02
        place_goal.place_path_orientation_tolerance = math.radians(10.0)
        place_goal.retreat_path_position_tolerance = 0.02
        place_goal.retreat_path_orientation_tolerance = math.radians(10.0)
        place_goal.request_id = f"{request.request_id}_place_{object_name}"

        def _place_fb(msg: Any) -> None:
            fb = msg.feedback
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_FALLBACK_STAGGERED_PLACE,
                f"place_{object_name}:{fb.phase_name}",
                fb.message,
                0.70 + 0.25 * max(0.0, min(1.0, float(fb.progress))),
            )

        place_res = self._send_action(
            self._single_place,
            place_goal,
            float(self.get_parameter("execution_timeout_sec").value),
            goal_handle,
            f"sequential place ({object_name})",
            DualArmPickPlace.Result.PLACE_FAILED,
            feedback_callback=_place_fb,
        )
        if not place_res.success:
            raise DualTaskFailure(
                DualArmPickPlace.Result.PLACE_FAILED, place_res.message
            )

    def _run_sequential_fallback(
        self,
        request: DualArmPickPlace.Goal,
        goal_handle: Any,
        reason: str,
    ) -> DualArmPickPlace.Result:
        self.get_logger().warning(
            f"falling back to sequential single-arm execution: {reason}"
        )
        self._feedback(
            goal_handle,
            DualArmPickPlace.Feedback.PHASE_FALLBACK_SEQUENTIAL,
            "fallback_sequential",
            f"falling back to sequential single-arm mode: {reason}",
            0.20,
        )
        self._run_single_arm_pick_place(
            request.left_object_name,
            LEFT_TCP,
            request.left_place_pose,
            request,
            goal_handle,
        )
        self._feedback(
            goal_handle,
            DualArmPickPlace.Feedback.PHASE_FALLBACK_SEQUENTIAL,
            "fallback_sequential",
            "left arm completed; executing right arm sequentially",
            0.60,
        )
        self._run_single_arm_pick_place(
            request.right_object_name,
            RIGHT_TCP,
            request.right_place_pose,
            request,
            goal_handle,
        )
        self._feedback(
            goal_handle,
            DualArmPickPlace.Feedback.PHASE_COMPLETE,
            "complete",
            "completed via sequential single-arm fallback",
            1.0,
        )
        return self._result(
            goal_handle,
            DualArmPickPlace.Result.SUCCESS,
            DualArmPickPlace.Result.MODE_FALLBACK_SEQUENTIAL,
            f"completed via sequential fallback ({reason})",
            left_placed=True,
            right_placed=True,
        )

    def _restore_prepared(self, prepared: set[tuple[str, str]]) -> None:
        for obj_name, tool_frame in list(prepared):
            try:
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.RESTORE,
                    obj_name,
                    tool_frame,
                    f"restore {obj_name}",
                )
            except Exception as exc:
                self.get_logger().error(f"failed to restore {obj_name}: {exc}")
            prepared.discard((obj_name, tool_frame))

    def _cleanup_on_error(
        self,
        prepared: set[tuple[str, str]],
        sim_attached: set[tuple[str, str]],
        planner_attached: set[tuple[str, str]],
    ) -> None:
        self._active_guards.clear()
        for obj_name, tool_frame in list(planner_attached):
            try:
                measured = self._latest_object_pose(obj_name)
            except Exception:
                measured = None
            try:
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.DETACH,
                    obj_name,
                    tool_frame,
                    f"cleanup planner detach {obj_name}",
                    object_pose=measured,
                )
            except Exception as exc:
                self.get_logger().error(f"cleanup planner detach failed: {exc}")
            planner_attached.discard((obj_name, tool_frame))
        for obj_name, tool_frame in list(sim_attached):
            try:
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.DETACH,
                    obj_name,
                    tool_frame,
                    f"cleanup sim detach {obj_name}",
                )
            except Exception as exc:
                self.get_logger().error(f"cleanup sim detach failed: {exc}")
            sim_attached.discard((obj_name, tool_frame))
        self._restore_prepared(prepared)

    def _wait_dependencies(self) -> None:
        timeout = float(self.get_parameter("dependency_timeout_sec").value)
        for client, name in (
            (self._whole_body_planner, "plan_whole_body"),
            (self._cartesian_planner, "plan_cartesian_path"),
            (self._trajectory_executor, "follow_joint_trajectory"),
            (self._single_grasp, "grasp_object"),
            (self._single_place, "place_object"),
        ):
            if not client.wait_for_server(timeout_sec=timeout):
                raise DualTaskFailure(
                    DualArmPickPlace.Result.DEPENDENCY_UNAVAILABLE,
                    f"action {name!r} unavailable",
                )
        for client, name in (
            (self._planner_attachment, "update_object_attachment"),
            (self._simulated_attachment, "set_simulated_attachment"),
        ):
            if not client.wait_for_service(timeout_sec=timeout):
                raise DualTaskFailure(
                    DualArmPickPlace.Result.DEPENDENCY_UNAVAILABLE,
                    f"service {name!r} unavailable",
                )

    @staticmethod
    def _result(
        goal_handle: Any,
        code: int,
        mode: int,
        message: str,
        *,
        left_placed: bool,
        right_placed: bool,
    ) -> DualArmPickPlace.Result:
        res = DualArmPickPlace.Result()
        res.success = code == DualArmPickPlace.Result.SUCCESS
        res.error_code = code
        res.execution_mode = mode
        res.message = message
        res.left_placed = left_placed
        res.right_placed = right_placed
        if res.success:
            goal_handle.succeed()
        elif code == DualArmPickPlace.Result.CANCELLED:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return res

    def _place_one_arm_from_pre_place(
        self,
        object_name: str,
        tool_frame: str,
        place_pose: PoseStamped,
        retreat_offset: tuple[float, float, float],
        goal_handle: Any,
        request_id: str,
        sim_attached: set[tuple[str, str]],
        planner_attached: set[tuple[str, str]],
    ) -> None:
        self._plan_and_execute_cartesian(
            tool_frame,
            place_pose,
            goal_handle,
            phase_name=f"dual_place_descent_{object_name}",
            request_id=request_id,
            final_pos_tol=float(
                self.get_parameter("place_final_position_tolerance_m").value
            ),
            final_ori_tol=float(
                self.get_parameter("place_final_orientation_tolerance_rad").value
            ),
            failure_code=DualArmPickPlace.Result.PLACE_FAILED,
        )
        # Disable slip guard for this arm right before intentional release.
        self._active_guards.pop(tool_frame, None)
        self._command_gripper(tool_frame, goal_handle, opening=True, settle=True)
        measured = self._latest_object_pose(object_name)
        self._call_attachment(
            self._planner_attachment,
            UpdateObjectAttachment.Request.DETACH,
            object_name,
            tool_frame,
            f"planner detach {object_name}",
            object_pose=measured,
        )
        planner_attached.discard((object_name, tool_frame))
        self._call_attachment(
            self._simulated_attachment,
            UpdateObjectAttachment.Request.DETACH,
            object_name,
            tool_frame,
            f"sim detach {object_name}",
        )
        sim_attached.discard((object_name, tool_frame))
        retreat_pose = self._pose_message(
            offset_pose(self._pose_values(place_pose), retreat_offset), "base_Link"
        )
        self._call_attachment(
            self._planner_attachment,
            UpdateObjectAttachment.Request.PREPARE_GRASP,
            object_name,
            tool_frame,
            f"temporarily disabling released {object_name} for retreat",
        )
        try:
            self._plan_and_execute_cartesian(
                tool_frame,
                retreat_pose,
                goal_handle,
                phase_name=f"dual_place_retreat_{object_name}",
                request_id=request_id,
                final_pos_tol=float(
                    self.get_parameter("place_final_position_tolerance_m").value
                ),
                final_ori_tol=float(
                    self.get_parameter("place_final_orientation_tolerance_rad").value
                ),
                failure_code=DualArmPickPlace.Result.PLACE_FAILED,
            )
        finally:
            try:
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.RESTORE,
                    object_name,
                    tool_frame,
                    f"restoring released {object_name} obstacle after retreat",
                )
            except Exception as exc:
                self.get_logger().warning(
                    f"failed to restore released obstacle {object_name!r}: {exc}"
                )

    def _execute(self, goal_handle: Any) -> DualArmPickPlace.Result:
        request = goal_handle.request
        left_obj = request.left_object_name.strip()
        right_obj = request.right_object_name.strip()
        prepared: set[tuple[str, str]] = set()
        sim_attached: set[tuple[str, str]] = set()
        planner_attached: set[tuple[str, str]] = set()
        left_placed = False
        right_placed = False
        self._active_guards.clear()

        try:
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_VALIDATING,
                "validating",
                "validating dual-arm request and dependencies",
                0.05,
            )
            self._wait_dependencies()

            left_obj_pose = self._latest_object_pose(left_obj)
            right_obj_pose = self._latest_object_pose(right_obj)
            left_vals = self._pose_values(left_obj_pose)
            right_vals = self._pose_values(right_obj_pose)

            # Level 0: fast geometric check before attempting dual-arm sync.
            min_sep = float(
                self.get_parameter("min_dual_object_separation_m").value
            )
            geom_ok, geom_reason = check_dual_pair_geometry(
                left_vals, right_vals, min_sep
            )
            if not geom_ok:
                if request.allow_sequential_fallback:
                    return self._run_sequential_fallback(
                        request, goal_handle, geom_reason
                    )
                raise DualTaskFailure(
                    DualArmPickPlace.Result.INVALID_REQUEST, geom_reason
                )

            # Open both grippers before approaching.
            self._command_gripper(LEFT_TCP, goal_handle, opening=True, settle=False)
            self._command_gripper(RIGHT_TCP, goal_handle, opening=True, settle=False)

            # Prepare both objects in planner scene.
            for obj_name, tcp in ((left_obj, LEFT_TCP), (right_obj, RIGHT_TCP)):
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.PREPARE_GRASP,
                    obj_name,
                    tcp,
                    f"prepare planner scene ({obj_name})",
                )
                prepared.add((obj_name, tcp))

            # Generate natural top-down candidates per side:
            # Left arm prefers yaw=180 deg (index -1), right arm prefers yaw=0 deg (index 0).
            left_cands = self._candidate_generator.generate(
                left_obj, left_vals, max_candidates=4
            )
            right_cands = self._candidate_generator.generate(
                right_obj, right_vals, max_candidates=4
            )
            if not left_cands or not right_cands:
                self._restore_prepared(prepared)
                if request.allow_sequential_fallback:
                    return self._run_sequential_fallback(
                        request, goal_handle, "empty grasp candidates for dual pair"
                    )
                raise DualTaskFailure(
                    DualArmPickPlace.Result.APPROACH_PLANNING_FAILED,
                    "empty grasp candidates for dual pair",
                )

            approach_z = float(request.approach_offset_m)
            cand_pairs = [(left_cands[-1], right_cands[0])]
            if len(left_cands) > 1 or len(right_cands) > 1:
                cand_pairs.append((left_cands[0], right_cands[-1]))

            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_DUAL_APPROACH,
                "dual_approach",
                "planning synchronized dual-arm approach to pre-grasp poses",
                0.15,
            )
            dual_approach_res = None
            selected_left_grasp = None
            selected_right_grasp = None
            for l_cand, r_cand in cand_pairs:
                l_pre = self._pose_message(
                    offset_pose(l_cand, (0.0, 0.0, approach_z)), "base_Link"
                )
                r_pre = self._pose_message(
                    offset_pose(r_cand, (0.0, 0.0, approach_z)), "base_Link"
                )
                res = self._plan_dual_pose(
                    l_pre,
                    r_pre,
                    goal_handle,
                    phase_name="dual_approach",
                    request_id=request.request_id,
                    pos_tol=0.01,
                    ori_tol=0.08,
                )
                if res is not None:
                    dual_approach_res = res
                    selected_left_grasp = self._pose_message(l_cand, "base_Link")
                    selected_right_grasp = self._pose_message(r_cand, "base_Link")
                    break

            # Level 1 fallback: dual approach failed before any grasp -> sequential single-arm.
            if dual_approach_res is None:
                self._restore_prepared(prepared)
                if request.allow_sequential_fallback:
                    return self._run_sequential_fallback(
                        request,
                        goal_handle,
                        "dual-arm approach planning failed",
                    )
                raise DualTaskFailure(
                    DualArmPickPlace.Result.APPROACH_PLANNING_FAILED,
                    "dual-arm approach planning failed",
                )

            self._execute_trajectory(
                dual_approach_res.trajectory,
                goal_handle,
                "dual approach trajectory",
                goal_tolerance_rad=float(
                    self.get_parameter("approach_goal_tolerance_rad").value
                ),
            )

            # Phase 2: staggered short Cartesian insertion + grasp + attach.
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_INSERT_AND_GRASP,
                "insert_and_grasp",
                "executing short Cartesian insertion and physical grasp",
                0.35,
            )
            ins_pos_tol = float(
                self.get_parameter("insertion_final_position_tolerance_m").value
            )
            ins_ori_tol = float(
                self.get_parameter("insertion_final_orientation_tolerance_rad").value
            )
            for obj_name, tcp, grasp_pose in (
                (left_obj, LEFT_TCP, selected_left_grasp),
                (right_obj, RIGHT_TCP, selected_right_grasp),
            ):
                self._plan_and_execute_cartesian(
                    tcp,
                    grasp_pose,
                    goal_handle,
                    phase_name=f"dual_insert_{obj_name}",
                    request_id=request.request_id,
                    final_pos_tol=ins_pos_tol,
                    final_ori_tol=ins_ori_tol,
                    failure_code=DualArmPickPlace.Result.GRASP_FAILED,
                )
                self._command_gripper(tcp, goal_handle, opening=False, settle=True)
                self._call_attachment(
                    self._simulated_attachment,
                    UpdateObjectAttachment.Request.ATTACH,
                    obj_name,
                    tcp,
                    f"sim attach {obj_name}",
                )
                sim_attached.add((obj_name, tcp))
                self._call_attachment(
                    self._planner_attachment,
                    UpdateObjectAttachment.Request.ATTACH,
                    obj_name,
                    tcp,
                    f"planner attach {obj_name}",
                )
                planner_attached.add((obj_name, tcp))
                prepared.discard((obj_name, tcp))
                self._active_guards[tcp] = obj_name
                self._check_active_payloads()

            # Phase 3: synchronized dual-arm payload lift (fallback to staggered Cartesian lift).
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_LIFT,
                "lift",
                "planning synchronized dual-arm lift clear of the bin",
                0.52,
            )
            lift_vec = (
                float(request.lift_offset.x),
                float(request.lift_offset.y),
                float(request.lift_offset.z),
            )
            left_lift_pose = self._pose_message(
                offset_pose(self._pose_values(selected_left_grasp), lift_vec),
                "base_Link",
            )
            right_lift_pose = self._pose_message(
                offset_pose(self._pose_values(selected_right_grasp), lift_vec),
                "base_Link",
            )
            dual_lift_res = self._plan_dual_pose(
                left_lift_pose,
                right_lift_pose,
                goal_handle,
                phase_name="dual_lift",
                request_id=request.request_id,
                pos_tol=ins_pos_tol,
                ori_tol=ins_ori_tol,
            )
            if dual_lift_res is not None:
                self._feedback(
                    goal_handle,
                    DualArmPickPlace.Feedback.PHASE_LIFT,
                    "lift",
                    "executing synchronized dual-arm lift",
                    0.56,
                )
                self._execute_trajectory(
                    dual_lift_res.trajectory,
                    goal_handle,
                    "dual lift trajectory",
                )
            else:
                self.get_logger().warning(
                    "synchronized dual-arm lift planning failed; "
                    "falling back to staggered Cartesian lift"
                )
                self._feedback(
                    goal_handle,
                    DualArmPickPlace.Feedback.PHASE_LIFT,
                    "lift",
                    "dual lift failed; falling back to staggered Cartesian lift",
                    0.54,
                )
                for obj_name, tcp, lift_pose in (
                    (left_obj, LEFT_TCP, left_lift_pose),
                    (right_obj, RIGHT_TCP, right_lift_pose),
                ):
                    self._plan_and_execute_cartesian(
                        tcp,
                        lift_pose,
                        goal_handle,
                        phase_name=f"dual_lift_{obj_name}",
                        request_id=request.request_id,
                        final_pos_tol=ins_pos_tol,
                        final_ori_tol=ins_ori_tol,
                        failure_code=DualArmPickPlace.Result.GRASP_FAILED,
                    )

            # Prepare final place poses (optionally azimuth-matched to selected grasp).
            left_place = PoseStamped()
            left_place.header = request.left_place_pose.header
            left_place.pose = request.left_place_pose.pose
            right_place = PoseStamped()
            right_place.header = request.right_place_pose.header
            right_place.pose = request.right_place_pose.pose
            if request.match_grasp_orientation:
                lq = _match_place_orientation(selected_left_grasp, left_place)
                left_place.pose.orientation.w = lq[0]
                left_place.pose.orientation.x = lq[1]
                left_place.pose.orientation.y = lq[2]
                left_place.pose.orientation.z = lq[3]
                rq = _match_place_orientation(selected_right_grasp, right_place)
                right_place.pose.orientation.w = rq[0]
                right_place.pose.orientation.x = rq[1]
                right_place.pose.orientation.y = rq[2]
                right_place.pose.orientation.z = rq[3]

            pre_vec = (
                float(request.pre_place_offset.x),
                float(request.pre_place_offset.y),
                float(request.pre_place_offset.z),
            )
            retreat_vec = (
                float(request.retreat_offset.x),
                float(request.retreat_offset.y),
                float(request.retreat_offset.z),
            )
            left_pre_place = self._pose_message(
                offset_pose(self._pose_values(left_place), pre_vec), "base_Link"
            )
            right_pre_place = self._pose_message(
                offset_pose(self._pose_values(right_place), pre_vec), "base_Link"
            )

            # Phase 4: synchronized dual-arm transport to pre-place poses.
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_DUAL_TRANSPORT,
                "dual_transport",
                "planning synchronized dual-arm transport to side tables",
                0.65,
            )
            dual_transport_res = self._plan_dual_pose(
                left_pre_place,
                right_pre_place,
                goal_handle,
                phase_name="dual_transport",
                request_id=request.request_id,
                pos_tol=float(
                    self.get_parameter("place_final_position_tolerance_m").value
                ),
                ori_tol=float(
                    self.get_parameter("place_final_orientation_tolerance_rad").value
                ),
            )

            # Level 2 fallback: both objects are already held -> staggered single-arm place!
            if dual_transport_res is None:
                if not request.allow_sequential_fallback:
                    raise DualTaskFailure(
                        DualArmPickPlace.Result.TRANSPORT_PLANNING_FAILED,
                        "dual-arm transport planning failed",
                    )
                self.get_logger().warning(
                    "dual-arm transport planning failed; falling back to staggered single-arm place"
                )
                self._feedback(
                    goal_handle,
                    DualArmPickPlace.Feedback.PHASE_FALLBACK_STAGGERED_PLACE,
                    "fallback_staggered_place",
                    "dual transport failed; placing left then right via place_object",
                    0.70,
                )
                self._active_guards.clear()
                self._run_single_arm_place_only(
                    left_obj, LEFT_TCP, left_place, request, goal_handle
                )
                left_placed = True
                sim_attached.discard((left_obj, LEFT_TCP))
                planner_attached.discard((left_obj, LEFT_TCP))

                self._run_single_arm_place_only(
                    right_obj, RIGHT_TCP, right_place, request, goal_handle
                )
                right_placed = True
                sim_attached.discard((right_obj, RIGHT_TCP))
                planner_attached.discard((right_obj, RIGHT_TCP))

                self._feedback(
                    goal_handle,
                    DualArmPickPlace.Feedback.PHASE_COMPLETE,
                    "complete",
                    "completed via staggered single-arm place fallback",
                    1.0,
                )
                return self._result(
                    goal_handle,
                    DualArmPickPlace.Result.SUCCESS,
                    DualArmPickPlace.Result.MODE_FALLBACK_STAGGERED_PLACE,
                    "completed via staggered place fallback",
                    left_placed=True,
                    right_placed=True,
                )

            self._execute_trajectory(
                dual_transport_res.trajectory,
                goal_handle,
                "dual transport trajectory",
                goal_tolerance_rad=float(
                    self.get_parameter("transport_goal_tolerance_rad").value
                ),
            )

            # Phase 5: staggered short Cartesian descent, release, detach, and retreat.
            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_PLACE_AND_RETREAT,
                "place_and_retreat",
                "placing left and right objects onto side tables and retreating",
                0.82,
            )
            self._place_one_arm_from_pre_place(
                left_obj,
                LEFT_TCP,
                left_place,
                retreat_vec,
                goal_handle,
                request.request_id,
                sim_attached,
                planner_attached,
            )
            left_placed = True

            self._place_one_arm_from_pre_place(
                right_obj,
                RIGHT_TCP,
                right_place,
                retreat_vec,
                goal_handle,
                request.request_id,
                sim_attached,
                planner_attached,
            )
            right_placed = True

            self._feedback(
                goal_handle,
                DualArmPickPlace.Feedback.PHASE_COMPLETE,
                "complete",
                "dual-arm synchronized pick and place completed",
                1.0,
            )
            return self._result(
                goal_handle,
                DualArmPickPlace.Result.SUCCESS,
                DualArmPickPlace.Result.MODE_DUAL_SYNC,
                "dual-arm synchronized pick and place completed",
                left_placed=True,
                right_placed=True,
            )
        except DualTaskCancelled as exc:
            self._cleanup_on_error(prepared, sim_attached, planner_attached)
            return self._result(
                goal_handle,
                DualArmPickPlace.Result.CANCELLED,
                DualArmPickPlace.Result.MODE_DUAL_SYNC,
                str(exc),
                left_placed=left_placed,
                right_placed=right_placed,
            )
        except DualTaskFailure as exc:
            self._cleanup_on_error(prepared, sim_attached, planner_attached)
            return self._result(
                goal_handle,
                exc.code,
                DualArmPickPlace.Result.MODE_DUAL_SYNC,
                str(exc),
                left_placed=left_placed,
                right_placed=right_placed,
            )
        except Exception as exc:
            self.get_logger().error(
                f"dual-arm task failed: {type(exc).__name__}: {exc}"
            )
            self._cleanup_on_error(prepared, sim_attached, planner_attached)
            return self._result(
                goal_handle,
                DualArmPickPlace.Result.INTERNAL_ERROR,
                DualArmPickPlace.Result.MODE_DUAL_SYNC,
                f"{type(exc).__name__}: {exc}",
                left_placed=left_placed,
                right_placed=right_placed,
            )
        finally:
            self._active_guards.clear()
            with self._goal_lock:
                self._goal_reserved = False

    def destroy_node(self) -> bool:
        self._action_server.destroy()
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    """Run the dual-arm pick-and-place task coordinator."""
    rclpy.init(args=args)
    node = DualArmCoordinatorNode()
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
