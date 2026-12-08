"""Coordinate simulation grasp planning, execution, attachment, and lift."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Sequence

from control_msgs.action import FollowJointTrajectory
from gento_luna_interfaces.action import (
    GraspObject,
    PlanCartesianPath,
    PlanGraspMotion,
)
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
        self.declare_parameter("grasp_planning_action", "plan_grasp_motion")
        self.declare_parameter(
            "cartesian_planning_action", "plan_cartesian_path"
        )
        self.declare_parameter("trajectory_action", "follow_joint_trajectory")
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
        self._validate_parameters()

        self._grasp_planning_action = str(
            self.get_parameter("grasp_planning_action").value
        )
        self._cartesian_planning_action = str(
            self.get_parameter("cartesian_planning_action").value
        )
        self._trajectory_action = str(
            self.get_parameter("trajectory_action").value
        )
        self._planner_attachment_service = str(
            self.get_parameter("planner_attachment_service").value
        )
        self._simulated_attachment_service = str(
            self.get_parameter("simulated_attachment_service").value
        )
        callback_group = ReentrantCallbackGroup()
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
        self._goal_lock = threading.Lock()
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
        self.get_logger().info(
            "simulation grasp task coordinator ready: "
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
        ):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"parameter {name!r} must be finite and positive"
                )

    def _goal_callback(self, request: GraspObject.Goal) -> GoalResponse:
        if not request.object_name.strip() or request.tool_frame not in (
            "Arm_L_Finger_TCP",
            "Arm_R_Finger_TCP",
        ):
            return GoalResponse.REJECT
        if not request.grasp_candidates:
            return GoalResponse.REJECT
        with self._goal_lock:
            if self._goal_reserved:
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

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
    ) -> Any:
        complete = threading.Event()
        future.add_done_callback(lambda _: complete.set())
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and not complete.wait(0.05):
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
            )
            if wrapped is None:
                raise RuntimeError(f"{label} returned no result")
            return wrapped.result
        except TaskCancelled:
            raise
        except Exception as exc:
            raise TaskFailure(failure_code, f"{label} failed: {exc}") from exc

    def _execute_trajectory(
        self, trajectory: Any, goal_handle: Any, label: str
    ) -> None:
        request = FollowJointTrajectory.Goal()
        request.trajectory = trajectory
        result = self._send_action(
            self._trajectory_executor,
            request,
            float(self.get_parameter("execution_timeout_sec").value),
            goal_handle,
            label,
            GraspObject.Result.TRAJECTORY_EXECUTION_FAILED,
        )
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise TaskFailure(
                GraspObject.Result.TRAJECTORY_EXECUTION_FAILED,
                f"{label} failed: {result.error_string}",
            )

    def _call_attachment(
        self,
        client: Any,
        operation: int,
        object_name: str,
        tool_frame: str,
        label: str,
    ) -> None:
        request = UpdateObjectAttachment.Request()
        request.operation = operation
        request.object_name = object_name
        request.link_name = tool_frame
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
    ) -> Callable[[Any], None]:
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
            self._feedback(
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

    def _grasp_plan(self, request: GraspObject.Goal, goal_handle: Any) -> Any:
        goal = PlanGraspMotion.Goal()
        goal.use_current_state = True
        goal.tool_frame = request.tool_frame
        goal.grasp_candidates = request.grasp_candidates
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
            grasp = self._grasp_plan(request, goal_handle)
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
                goal_handle,
                GraspObject.Feedback.PHASE_EXECUTING_INSERTION,
                "executing_insertion",
                "executing Cartesian grasp insertion",
                0.45,
                False,
            )
            self._execute_trajectory(
                grasp.insertion_trajectory, goal_handle, "insertion trajectory"
            )

            self._feedback(
                goal_handle,
                GraspObject.Feedback.PHASE_ATTACHING_SIMULATION,
                "attaching_simulation",
                "attaching object to the MuJoCo Finger TCP",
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
                "grasp complete; object remains attached",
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
            with self._goal_lock:
                self._goal_reserved = False

    def destroy_node(self) -> bool:
        self._action_server.destroy()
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
