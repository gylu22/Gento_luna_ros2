"""Send one simulation grasp transaction request."""

from __future__ import annotations

import argparse
import math
from typing import Any, Sequence

from gento_luna_interfaces.action import GraspObject
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node


class GraspObjectClient(Node):
    """CLI client for the high-level simulation grasp action."""

    def __init__(self, action_name: str) -> None:
        super().__init__("grasp_object_client")
        self._client = ActionClient(self, GraspObject, action_name)

    def execute(self, goal: GraspObject.Goal) -> bool:
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("grasp_object action is unavailable")
            return False
        goal_future = self._client.send_goal_async(
            goal, feedback_callback=self._feedback
        )
        rclpy.spin_until_future_complete(self, goal_future)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("grasp_object goal was rejected")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("grasp_object returned no result")
            return False
        result = wrapped.result
        log = (
            self.get_logger().info
            if result.success
            else self.get_logger().error
        )
        log(
            f"grasp result: success={result.success}, "
            f"code={result.error_code}, "
            f"selected={result.selected_candidate_index}, "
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
    """Run the grasp transaction client."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="grasp_object")
    parser.add_argument("--object-name", required=True)
    parser.add_argument(
        "--tool-frame",
        choices=("Arm_L_Finger_TCP", "Arm_R_Finger_TCP"),
        required=True,
    )
    parser.add_argument("--frame-id", default="base_Link")
    candidate_group = parser.add_mutually_exclusive_group(required=True)
    candidate_group.add_argument(
        "--candidate",
        action="append",
        nargs=7,
        type=float,
        metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
    )
    candidate_group.add_argument(
        "--auto-candidates",
        action="store_true",
        help="Auto-generate multi-candidate grasp poses on the coordinator from scene/object_states.",
    )
    parser.add_argument(
        "--approach-axis", choices=("x", "y", "z"), default="z"
    )
    parser.add_argument("--approach-offset", type=float, default=-0.15)
    parser.add_argument("--approach-in-world", action="store_true")
    parser.add_argument(
        "--hold-inactive-arm", action="store_true",
        help="Hold the other TCP during approach, insertion and lift (default: free)",
    )
    parser.add_argument(
        "--lift-offset", nargs=3, type=float, default=(0.0, 0.0, 0.10)
    )
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = GraspObjectClient(parsed.action_name)
    try:
        goal = GraspObject.Goal()
        goal.hold_inactive_arm = parsed.hold_inactive_arm
        goal.object_name = parsed.object_name
        goal.tool_frame = parsed.tool_frame
        goal.grasp_candidates = (
            []
            if parsed.auto_candidates
            else [_pose(values, parsed.frame_id) for values in parsed.candidate]
        )
        goal.approach_axis = {
            "x": GraspObject.Goal.AXIS_X,
            "y": GraspObject.Goal.AXIS_Y,
            "z": GraspObject.Goal.AXIS_Z,
        }[parsed.approach_axis]
        goal.approach_offset_m = parsed.approach_offset
        goal.approach_in_tool_frame = not parsed.approach_in_world
        goal.grasp_path_position_tolerance = 0.02
        goal.grasp_path_orientation_tolerance = math.radians(10.0)
        goal.lift_offset.x = parsed.lift_offset[0]
        goal.lift_offset.y = parsed.lift_offset[1]
        goal.lift_offset.z = parsed.lift_offset[2]
        goal.lift_path_position_tolerance = 0.02
        goal.lift_path_orientation_tolerance = math.radians(10.0)
        goal.lift_final_position_tolerance = 0.005
        goal.lift_final_orientation_tolerance = 0.05
        goal.request_id = "grasp_object_client"
        success = node.execute(goal)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not success:
        raise SystemExit(1)
