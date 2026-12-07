#!/usr/bin/env python3
"""Plan one Finger-TCP pose motion and execute it in simulation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
import time
from typing import Any, Sequence

from control_msgs.action import FollowJointTrajectory
from gento_luna_interfaces.action import PlanWholeBody
from gento_luna_interfaces.msg import ToolPoseGoal
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from .joint_model import load_joint_model, ordered_values


LEFT_TCP = "Arm_L_Finger_TCP"
RIGHT_TCP = "Arm_R_Finger_TCP"
DEFAULT_BASE_FRAME = "base_Link"


def duration_seconds(duration: Any) -> float:
    """Convert a ROS duration message to seconds."""
    return float(duration.sec) + float(duration.nanosec) * 1.0e-9


def scale_trajectory_time(
    trajectory: JointTrajectory, time_scale: float
) -> JointTrajectory:
    """Return a slower trajectory with consistent velocity derivatives."""
    scaled = deepcopy(trajectory)
    for point in scaled.points:
        total_nanoseconds = int(
            round(duration_seconds(point.time_from_start) * time_scale * 1.0e9)
        )
        point.time_from_start.sec = total_nanoseconds // 1_000_000_000
        point.time_from_start.nanosec = total_nanoseconds % 1_000_000_000
        if point.velocities:
            point.velocities = [value / time_scale for value in point.velocities]
        if point.accelerations:
            scale_squared = time_scale * time_scale
            point.accelerations = [
                value / scale_squared for value in point.accelerations
            ]
    return scaled


def maximum_joint_travel(trajectory: JointTrajectory) -> float:
    """Return maximum absolute joint travel from the first trajectory point."""
    first = trajectory.points[0].positions
    return max(
        abs(float(point.positions[index]) - float(first[index]))
        for point in trajectory.points
        for index in range(len(first))
    )


def tool_pose_goal(
    link_name: str,
    values: Sequence[float],
    frame_id: str,
    position_tolerance: float,
    orientation_tolerance: float,
) -> ToolPoseGoal:
    """Build one absolute TCP pose goal expressed as xyz + wxyz."""
    pose = PoseStamped()
    pose.header.frame_id = frame_id
    pose.pose.position.x = float(values[0])
    pose.pose.position.y = float(values[1])
    pose.pose.position.z = float(values[2])
    pose.pose.orientation.w = float(values[3])
    pose.pose.orientation.x = float(values[4])
    pose.pose.orientation.y = float(values[5])
    pose.pose.orientation.z = float(values[6])
    return ToolPoseGoal(
        link_name=link_name,
        pose=pose,
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
    )


class PlanAndExecuteClient(Node):
    """Chain the plan-only and execute-only action boundaries."""

    def __init__(
        self,
        planning_action: str,
        execution_action: str,
        joint_states_topic: str,
    ) -> None:
        super().__init__("plan_and_execute_client")
        self._model = load_joint_model()
        self._latest_state: JointState | None = None
        state_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._subscription = self.create_subscription(
            JointState, joint_states_topic, self._state_callback, state_qos
        )
        self._planner = ActionClient(self, PlanWholeBody, planning_action)
        self._executor = ActionClient(
            self, FollowJointTrajectory, execution_action
        )
        self._maximum_tracking_error = 0.0

    def _state_callback(self, message: JointState) -> None:
        self._latest_state = message

    def current_state(self, timeout_sec: float = 5.0) -> tuple[JointState, list[float]]:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and self._latest_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._latest_state is None:
            raise RuntimeError("no joint state received")
        positions = ordered_values(
            self._latest_state.name,
            self._latest_state.position,
            self._model.names,
            "joint_states",
        )
        return self._latest_state, positions

    def run(
        self,
        left_pose: Sequence[float] | None,
        right_pose: Sequence[float] | None,
        frame_id: str,
        position_tolerance: float,
        orientation_tolerance: float,
        max_attempts: int,
        time_scale: float,
    ) -> int:
        _, start_positions = self.current_state()

        planning_goal = PlanWholeBody.Goal()
        planning_goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE
        planning_goal.use_current_state = True
        planning_goal.start_state = JointState(
            name=list(self._model.names), position=start_positions
        )
        for link_name, values in (
            (LEFT_TCP, left_pose),
            (RIGHT_TCP, right_pose),
        ):
            if values is None:
                planning_goal.hold_links.append(link_name)
            else:
                planning_goal.tool_goals.append(
                    tool_pose_goal(
                        link_name,
                        values,
                        frame_id,
                        position_tolerance,
                        orientation_tolerance,
                    )
                )
        planning_goal.max_attempts = max_attempts
        planning_goal.request_id = "pose_plan_and_execute_client"

        if not self._planner.wait_for_server(timeout_sec=20.0):
            self.get_logger().error("planning action server is unavailable")
            return 2
        plan_future = self._planner.send_goal_async(
            planning_goal, feedback_callback=self._planning_feedback
        )
        rclpy.spin_until_future_complete(self, plan_future)
        plan_handle = plan_future.result()
        if plan_handle is None or not plan_handle.accepted:
            self.get_logger().error("planning goal was rejected")
            return 3
        plan_result_future = plan_handle.get_result_async()
        rclpy.spin_until_future_complete(self, plan_result_future)
        wrapped_plan = plan_result_future.result()
        if wrapped_plan is None or not wrapped_plan.result.success:
            message = "no planning result" if wrapped_plan is None else (
                wrapped_plan.result.message
            )
            self.get_logger().error(f"planning failed: {message}")
            return 4
        trajectory = wrapped_plan.result.trajectory
        if (
            tuple(trajectory.joint_names) != self._model.names
            or len(trajectory.points) < 2
        ):
            self.get_logger().error("planner returned an incompatible trajectory")
            return 5
        self.get_logger().info(
            f"planning succeeded: attempts={wrapped_plan.result.attempts}, "
            f"planning_time_sec="
            f"{duration_seconds(wrapped_plan.result.planning_time):.6f}, "
            f"points={len(trajectory.points)}, "
            f"duration_sec={duration_seconds(trajectory.points[-1].time_from_start):.3f}, "
            f"maximum_joint_travel_rad={maximum_joint_travel(trajectory):.6f}"
        )
        trajectory = scale_trajectory_time(trajectory, time_scale)
        self.get_logger().info(
            f"execution time scale={time_scale:.3f}, "
            f"scaled_duration_sec="
            f"{duration_seconds(trajectory.points[-1].time_from_start):.3f}"
        )

        if not self._executor.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("execution action server is unavailable")
            return 6
        execution_goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        execute_future = self._executor.send_goal_async(
            execution_goal, feedback_callback=self._execution_feedback
        )
        rclpy.spin_until_future_complete(self, execute_future)
        execute_handle = execute_future.result()
        if execute_handle is None or not execute_handle.accepted:
            self.get_logger().error("execution goal was rejected")
            return 7
        execute_result_future = execute_handle.get_result_async()
        rclpy.spin_until_future_complete(self, execute_result_future)
        wrapped_execution = execute_result_future.result()
        if wrapped_execution is None:
            self.get_logger().error("execution action returned no result")
            return 8
        result = wrapped_execution.result
        self.get_logger().info(
            f"execution code={result.error_code}, message={result.error_string!r}, "
            f"maximum_tracking_error_rad={self._maximum_tracking_error:.6f}"
        )
        return (
            0
            if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
            else 9
        )

    def _planning_feedback(self, message: Any) -> None:
        feedback = message.feedback
        self.get_logger().info(
            f"planning stage={feedback.stage} progress={feedback.progress:.0%} "
            f"attempt={feedback.current_attempt} {feedback.stage_message}"
        )

    def _execution_feedback(self, message: Any) -> None:
        errors = message.feedback.error.positions
        if errors:
            maximum = max(abs(float(value)) for value in errors)
            if math.isfinite(maximum):
                self._maximum_tracking_error = max(
                    self._maximum_tracking_error, maximum
                )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one posture-aware Finger-TCP pose plan-and-execute request."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--planning-action", default="plan_whole_body")
    parser.add_argument("--execution-action", default="follow_joint_trajectory")
    parser.add_argument("--joint-states-topic", default="joint_states")
    parser.add_argument(
        "--left-pose",
        type=float,
        nargs=7,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    )
    parser.add_argument(
        "--right-pose",
        type=float,
        nargs=7,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    )
    parser.add_argument("--frame-id", default=DEFAULT_BASE_FRAME)
    parser.add_argument("--position-tolerance", type=float, default=0.005)
    parser.add_argument("--orientation-tolerance", type=float, default=0.05)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--time-scale",
        type=float,
        default=10.0,
        help="multiply trajectory duration for visible simulation playback",
    )
    args = parser.parse_args(argv)
    if args.left_pose is None and args.right_pose is None:
        parser.error("at least one of --left-pose or --right-pose is required")
    for option, values in (
        ("--left-pose", args.left_pose),
        ("--right-pose", args.right_pose),
    ):
        if values is None:
            continue
        if not all(math.isfinite(value) for value in values):
            parser.error(f"{option} values must be finite")
        if math.sqrt(sum(value * value for value in values[3:])) < 1.0e-9:
            parser.error(f"{option} quaternion must have non-zero norm")
    if not args.frame_id:
        parser.error("--frame-id must not be empty")
    if not math.isfinite(args.position_tolerance) or args.position_tolerance <= 0:
        parser.error("--position-tolerance must be positive and finite")
    if (
        not math.isfinite(args.orientation_tolerance)
        or args.orientation_tolerance <= 0
    ):
        parser.error("--orientation-tolerance must be positive and finite")
    if args.max_attempts <= 0:
        parser.error("--max-attempts must be positive")
    if not math.isfinite(args.time_scale) or args.time_scale < 1.0:
        parser.error("--time-scale must be finite and at least 1.0")

    rclpy.init(args=None)
    node = PlanAndExecuteClient(
        args.planning_action,
        args.execution_action,
        args.joint_states_topic,
    )
    try:
        return node.run(
            args.left_pose,
            args.right_pose,
            args.frame_id,
            args.position_tolerance,
            args.orientation_tolerance,
            args.max_attempts,
            args.time_scale,
        )
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
