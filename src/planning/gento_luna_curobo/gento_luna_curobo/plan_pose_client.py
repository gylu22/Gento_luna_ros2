#!/usr/bin/env python3
"""Send one non-executing Finger-TCP planning request."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from gento_luna_interfaces.action import PlanWholeBody
from gento_luna_interfaces.msg import ToolPoseGoal
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState

from gento_luna_curobo.config import load_joint_name_map, load_robot_contract


LEFT_TCP = "Arm_L_Finger_TCP"
RIGHT_TCP = "Arm_R_Finger_TCP"


class PlanPoseClient(Node):
    """Send a Finger-TCP goal and report the resulting trajectory."""

    def __init__(self, action_name: str) -> None:
        super().__init__("gento_luna_plan_pose_client")
        self._client = ActionClient(self, PlanWholeBody, action_name)

    def send(self, goal: PlanWholeBody.Goal) -> int:
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("planning action server is unavailable")
            return 2
        send_future = self._client.send_goal_async(
            goal, feedback_callback=self._feedback
        )
        rclpy.spin_until_future_complete(self, send_future)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("planning goal was rejected")
            return 3
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("planning action returned no result")
            return 4
        result = wrapped.result
        planning_time_sec = (
            float(result.planning_time.sec)
            + float(result.planning_time.nanosec) * 1.0e-9
        )
        self.get_logger().info(
            f"success={result.success}, code={result.error_code}, "
            f"message={result.message!r}, attempts={result.attempts}, "
            f"planning_time_sec={planning_time_sec:.6f}, "
            f"joints={len(result.trajectory.joint_names)}, "
            f"points={len(result.trajectory.points)}"
        )
        return 0 if result.success else 5

    def _feedback(self, message: Any) -> None:
        feedback = message.feedback
        self.get_logger().info(
            f"stage={feedback.stage} progress={feedback.progress:.0%} "
            f"attempt={feedback.current_attempt} {feedback.stage_message}"
        )


def tool_goal(
    link_name: str,
    values: Sequence[float],
    frame_id: str,
    position_tolerance: float,
    orientation_tolerance: float,
) -> ToolPoseGoal:
    """Create one validated-shape TCP target from xyz + wxyz values."""
    pose = PoseStamped()
    pose.header.frame_id = frame_id
    pose.pose.position.x = values[0]
    pose.pose.position.y = values[1]
    pose.pose.position.z = values[2]
    pose.pose.orientation.w = values[3]
    pose.pose.orientation.x = values[4]
    pose.pose.orientation.y = values[5]
    pose.pose.orientation.z = values[6]
    return ToolPoseGoal(
        link_name=link_name,
        pose=pose,
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build a posture-aware single- or dual-Finger-TCP planning request."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="plan_whole_body")
    parser.add_argument("--left-pose", type=float, nargs=7, metavar="VALUE")
    parser.add_argument("--right-pose", type=float, nargs=7, metavar="VALUE")
    parser.add_argument("--position-tolerance", type=float, default=0.005)
    parser.add_argument("--orientation-tolerance", type=float, default=0.05)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--use-current-state", action="store_true")
    args = parser.parse_args(argv)
    if args.left_pose is None and args.right_pose is None:
        parser.error("at least one of --left-pose or --right-pose is required")

    share = Path(get_package_share_directory("gento_luna_curobo"))
    contract = load_robot_contract(share / "config" / "gento_luna.yml")
    mapping = load_joint_name_map(
        share / "config" / "joint_name_map.yml", contract
    )
    ros_names = mapping.to_ros(contract.joint_names)

    goal = PlanWholeBody.Goal()
    goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE
    goal.use_current_state = args.use_current_state
    goal.start_state = JointState(
        name=ros_names,
        position=list(contract.default_joint_position),
    )
    for link_name, values in (
        (LEFT_TCP, args.left_pose),
        (RIGHT_TCP, args.right_pose),
    ):
        if values is None:
            goal.hold_links.append(link_name)
        else:
            goal.tool_goals.append(
                tool_goal(
                    link_name,
                    values,
                    contract.base_link,
                    args.position_tolerance,
                    args.orientation_tolerance,
                )
            )
    goal.max_attempts = args.max_attempts
    goal.request_id = "plan_pose_client"

    rclpy.init(args=None)
    node = PlanPoseClient(args.action_name)
    try:
        return node.send(goal)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
