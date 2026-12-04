#!/usr/bin/env python3
"""Send one non-executing joint-space planning request."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from gento_luna_interfaces.action import PlanWholeBody
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState

from gento_luna_curobo.config import load_joint_name_map, load_robot_contract


class PlanJointClient(Node):
    """Wait for the planning server and print its resulting trajectory summary."""

    def __init__(self, action_name: str) -> None:
        super().__init__("gento_luna_plan_joint_client")
        self._client = ActionClient(self, PlanWholeBody, action_name)

    def send(self, goal: PlanWholeBody.Goal) -> int:
        """Send a goal synchronously while allowing ROS callbacks to progress."""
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
        self.get_logger().info(
            f"success={result.success}, code={result.error_code}, "
            f"message={result.message!r}, attempts={result.attempts}, "
            f"points={len(result.trajectory.points)}"
        )
        return 0 if result.success else 5

    def _feedback(self, message: Any) -> None:
        feedback = message.feedback
        self.get_logger().info(
            f"stage={feedback.stage} progress={feedback.progress:.0%} "
            f"{feedback.stage_message}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Build a default-state goal with one configurable joint perturbation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="plan_whole_body")
    parser.add_argument("--joint", default="Joint1_L")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--use-current-state", action="store_true")
    args = parser.parse_args(argv)

    share = Path(get_package_share_directory("gento_luna_curobo"))
    contract = load_robot_contract(share / "config" / "gento_luna.yml")
    mapping = load_joint_name_map(
        share / "config" / "joint_name_map.yml", contract
    )
    if args.joint not in contract.joint_names:
        parser.error(f"--joint must be one of {list(contract.joint_names)}")
    ros_names = mapping.to_ros(contract.joint_names)
    start = list(contract.default_joint_position)
    goal_positions = list(start)
    goal_positions[contract.joint_names.index(args.joint)] += args.delta

    goal = PlanWholeBody.Goal()
    goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE
    goal.use_current_state = args.use_current_state
    goal.start_state = JointState(name=ros_names, position=start)
    goal.goal_joint_state = JointState(name=ros_names, position=goal_positions)
    goal.max_attempts = args.max_attempts
    goal.request_id = "plan_joint_client"

    rclpy.init(args=None)
    node = PlanJointClient(args.action_name)
    try:
        return node.send(goal)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
