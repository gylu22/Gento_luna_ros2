"""Request one ordered Finger-TCP Cartesian path."""

from __future__ import annotations

import argparse
import math
from typing import Sequence

from gento_luna_interfaces.action import PlanCartesianPath
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node


class CartesianPlanClient(Node):
    """Send one Cartesian waypoint request and print its trajectory summary."""

    def __init__(self, action_name: str) -> None:
        super().__init__("plan_cartesian_client")
        self._client = ActionClient(self, PlanCartesianPath, action_name)

    def plan(self, goal: PlanCartesianPath.Goal) -> bool:
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Cartesian planning action is unavailable")
            return False
        goal_future = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, goal_future)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("Cartesian planning goal was rejected")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("Cartesian planning returned no result")
            return False
        result = wrapped.result
        if not result.success:
            self.get_logger().error(
                f"Cartesian planning failed: code={result.error_code}, "
                f"message={result.message}"
            )
            return False
        duration = result.trajectory.points[-1].time_from_start
        duration_sec = float(duration.sec) + float(duration.nanosec) * 1.0e-9
        self.get_logger().info(
            f"Cartesian planning succeeded: joints="
            f"{len(result.trajectory.joint_names)}, "
            f"points={len(result.trajectory.points)}, "
            f"duration_sec={duration_sec:.3f}, attempts={result.attempts}"
        )
        return True


def _pose(values: Sequence[float], frame_id: str) -> PoseStamped:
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


def main(args: Sequence[str] | None = None) -> None:
    """Run the Cartesian planning client."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="plan_cartesian_path")
    parser.add_argument("--frame-id", default="base_Link")
    parser.add_argument(
        "--tool-frame",
        choices=("Arm_L_Finger_TCP", "Arm_R_Finger_TCP"),
        required=True,
    )
    parser.add_argument(
        "--waypoint",
        action="append",
        nargs=7,
        type=float,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
        required=True,
    )
    parser.add_argument(
        "--path-position-tolerance", type=float, default=0.02
    )
    parser.add_argument(
        "--path-orientation-tolerance",
        type=float,
        default=math.radians(10.0),
    )
    parser.add_argument(
        "--final-position-tolerance", type=float, default=0.005
    )
    parser.add_argument(
        "--final-orientation-tolerance", type=float, default=0.05
    )
    parser.add_argument("--position-only", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=0)
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = CartesianPlanClient(parsed.action_name)
    try:
        goal = PlanCartesianPath.Goal()
        goal.use_current_state = True
        goal.tool_frame = parsed.tool_frame
        goal.waypoints = [
            _pose(values, parsed.frame_id) for values in parsed.waypoint
        ]
        goal.path_position_tolerance = parsed.path_position_tolerance
        goal.path_orientation_tolerance = parsed.path_orientation_tolerance
        goal.final_position_tolerance = parsed.final_position_tolerance
        goal.final_orientation_tolerance = parsed.final_orientation_tolerance
        goal.track_orientation = not parsed.position_only
        goal.max_attempts = parsed.max_attempts
        goal.request_id = "plan_cartesian_client"
        goal.phase_name = "cartesian_path"
        success = node.plan(goal)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not success:
        raise SystemExit(1)
