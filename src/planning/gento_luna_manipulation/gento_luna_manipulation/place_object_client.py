"""Send one simulation place transaction request."""

from __future__ import annotations

import argparse
import math
from typing import Any, Sequence

from gento_luna_interfaces.action import PlaceObject
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node


class PlaceObjectClient(Node):
    """CLI client for the high-level simulation place action."""

    def __init__(self, action_name: str) -> None:
        super().__init__("place_object_client")
        self._client = ActionClient(self, PlaceObject, action_name)

    def execute(self, goal: PlaceObject.Goal) -> bool:
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("place_object action is unavailable")
            return False
        goal_future = self._client.send_goal_async(
            goal, feedback_callback=self._feedback
        )
        rclpy.spin_until_future_complete(self, goal_future)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("place_object goal was rejected")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("place_object returned no result")
            return False
        result = wrapped.result
        log = (
            self.get_logger().info
            if result.success
            else self.get_logger().error
        )
        log(
            f"place result: success={result.success}, "
            f"code={result.error_code}, "
            f"attached={result.object_attached}, message={result.message}"
        )
        return bool(result.success)

    def _feedback(self, message: Any) -> None:
        feedback = message.feedback
        self.get_logger().info(
            f"phase={feedback.phase_name}, progress={feedback.progress:.2f}, "
            f"attached={feedback.object_attached}, message={feedback.message}"
        )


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
    """Run the place transaction client."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="place_object")
    parser.add_argument("--object-name", required=True)
    parser.add_argument(
        "--tool-frame",
        choices=("Arm_L_Finger_TCP", "Arm_R_Finger_TCP"),
        required=True,
    )
    parser.add_argument("--frame-id", default="base_Link")
    parser.add_argument(
        "--place-pose",
        nargs=7,
        type=float,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
        required=True,
    )
    parser.add_argument(
        "--pre-place-offset", nargs=3, type=float, default=(0.0, 0.0, 0.12)
    )
    parser.add_argument(
        "--retreat-offset", nargs=3, type=float, default=(0.0, 0.0, 0.12)
    )
    parser.add_argument(
        "--hold-inactive-arm",
        action="store_true",
        help="Hold the other TCP during descent and retreat (default: free)",
    )
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = PlaceObjectClient(parsed.action_name)
    try:
        goal = PlaceObject.Goal()
        goal.object_name = parsed.object_name
        goal.tool_frame = parsed.tool_frame
        goal.hold_inactive_arm = parsed.hold_inactive_arm
        goal.place_pose = _pose(parsed.place_pose, parsed.frame_id)
        goal.pre_place_offset.x = parsed.pre_place_offset[0]
        goal.pre_place_offset.y = parsed.pre_place_offset[1]
        goal.pre_place_offset.z = parsed.pre_place_offset[2]
        goal.retreat_offset.x = parsed.retreat_offset[0]
        goal.retreat_offset.y = parsed.retreat_offset[1]
        goal.retreat_offset.z = parsed.retreat_offset[2]
        goal.place_path_position_tolerance = 0.02
        goal.place_path_orientation_tolerance = math.radians(10.0)
        goal.retreat_path_position_tolerance = 0.02
        goal.retreat_path_orientation_tolerance = math.radians(10.0)
        goal.request_id = "place_object_client"
        success = node.execute(goal)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not success:
        raise SystemExit(1)
