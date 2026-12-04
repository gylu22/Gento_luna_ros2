#!/usr/bin/env python3
"""Execute one small joint trajectory against the simulation executor."""

from __future__ import annotations

import argparse
import math
import time
from typing import Any, Sequence

from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .joint_model import load_joint_model, ordered_values


def duration_message(seconds: float):
    """Convert non-negative seconds to a ROS duration message."""
    from builtin_interfaces.msg import Duration

    value = max(0.0, float(seconds))
    sec = int(value)
    nanosec = int(round((value - sec) * 1.0e9))
    if nanosec == 1_000_000_000:
        sec += 1
        nanosec = 0
    return Duration(sec=sec, nanosec=nanosec)


class ExecutorSmokeClient(Node):
    """Capture the current state and send a two-point trajectory."""

    def __init__(self, action_name: str, joint_states_topic: str) -> None:
        super().__init__("trajectory_executor_smoke_client")
        self._model = load_joint_model()
        self._latest_state: JointState | None = None
        state_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._subscription = self.create_subscription(
            JointState, joint_states_topic, self._state_callback, state_qos
        )
        self._client = ActionClient(self, FollowJointTrajectory, action_name)
        self._maximum_error = 0.0

    def _state_callback(self, message: JointState) -> None:
        self._latest_state = message

    def current_positions(self, timeout_sec: float = 5.0) -> list[float]:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and self._latest_state is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._latest_state is None:
            raise RuntimeError("no joint state received")
        return ordered_values(
            self._latest_state.name,
            self._latest_state.position,
            self._model.names,
            "joint_states",
        )

    def send(self, joint_name: str, delta: float, duration_sec: float) -> int:
        if joint_name not in self._model.names:
            raise ValueError(f"unknown controlled joint: {joint_name}")
        start = self.current_positions()
        goal_positions = list(start)
        joint_index = self._model.names.index(joint_name)
        goal_positions[joint_index] += delta
        limit = self._model.limits[joint_name]
        if not limit.lower <= goal_positions[joint_index] <= limit.upper:
            raise ValueError(
                f"goal {joint_name}={goal_positions[joint_index]} is outside limits"
            )

        trajectory = JointTrajectory(joint_names=list(self._model.names))
        trajectory.points = [
            JointTrajectoryPoint(
                positions=start,
                velocities=[0.0] * len(start),
                time_from_start=duration_message(0.0),
            ),
            JointTrajectoryPoint(
                positions=goal_positions,
                velocities=[0.0] * len(start),
                time_from_start=duration_message(duration_sec),
            ),
        ]
        action_goal = FollowJointTrajectory.Goal(trajectory=trajectory)
        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("trajectory action server is unavailable")
            return 2
        send_future = self._client.send_goal_async(
            action_goal, feedback_callback=self._feedback
        )
        rclpy.spin_until_future_complete(self, send_future)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("trajectory goal was rejected")
            return 3
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("trajectory action returned no result")
            return 4
        result = wrapped.result
        self.get_logger().info(
            f"code={result.error_code}, message={result.error_string!r}, "
            f"maximum_tracking_error_rad={self._maximum_error:.6f}"
        )
        return 0 if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL else 5

    def _feedback(self, message: Any) -> None:
        errors = message.feedback.error.positions
        if errors:
            maximum = max(abs(float(value)) for value in errors)
            if math.isfinite(maximum):
                self._maximum_error = max(self._maximum_error, maximum)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a small configurable trajectory execution test."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--action-name", default="follow_joint_trajectory")
    parser.add_argument("--joint-states-topic", default="joint_states")
    parser.add_argument("--joint", default="Joint1_L")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--duration", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0.0:
        parser.error("--duration must be finite and positive")

    rclpy.init(args=None)
    node = ExecutorSmokeClient(args.action_name, args.joint_states_topic)
    try:
        return node.send(args.joint, args.delta, args.duration)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
