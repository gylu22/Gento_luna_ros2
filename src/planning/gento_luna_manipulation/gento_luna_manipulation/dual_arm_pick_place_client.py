"""CLI client for dual-arm synchronized pick-and-place with standby return."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from gento_luna_interfaces.action import DualArmPickPlace
import rclpy
from rclpy.action import ActionClient
import yaml

from .pick_and_place_client import PickAndPlaceClient, _pose

_MODE_NAMES = {
    DualArmPickPlace.Result.MODE_DUAL_SYNC: "DUAL_SYNC",
    DualArmPickPlace.Result.MODE_FALLBACK_SEQUENTIAL: "FALLBACK_SEQUENTIAL",
    DualArmPickPlace.Result.MODE_FALLBACK_STAGGERED_PLACE: "FALLBACK_STAGGERED_PLACE",
}


class DualArmPickPlaceClient(PickAndPlaceClient):
    """Call dual_arm_pick_place and optionally return to standby posture."""

    def __init__(
        self,
        dual_action: str,
        planning_action: str,
        trajectory_action: str,
    ) -> None:
        super().__init__(
            "grasp_object", "place_object", planning_action, trajectory_action
        )
        self._dual_client = ActionClient(self, DualArmPickPlace, dual_action)

    def _dual_feedback(self, message: Any) -> None:
        fb = message.feedback
        self.get_logger().info(
            f"[dual] phase={fb.phase_name}, progress={fb.progress:.2f}, "
            f"message={fb.message}"
        )

    def run_dual(
        self,
        goal: DualArmPickPlace.Goal,
        *,
        return_home: bool,
        standby_config: str,
    ) -> bool:
        self.get_logger().info(
            f"executing dual_arm_pick_place: left={goal.left_object_name!r}, "
            f"right={goal.right_object_name!r}, "
            f"fallback={goal.allow_sequential_fallback}"
        )
        result = self._call_action(
            self._dual_client,
            goal,
            "dual_arm_pick_place",
            feedback_callback=self._dual_feedback,
        )
        if result is None or not result.success:
            msg = "" if result is None else result.message
            self.get_logger().error(f"dual_arm_pick_place failed: {msg}")
            return False

        mode_name = _MODE_NAMES.get(int(result.execution_mode), str(result.execution_mode))
        self.get_logger().info(
            f"dual_arm_pick_place succeeded: mode={mode_name}, "
            f"left_placed={result.left_placed}, right_placed={result.right_placed}, "
            f"message={result.message}"
        )
        if not return_home:
            return True

        self.get_logger().info("returning to standby posture")
        if not self.return_to_standby(standby_config):
            self.get_logger().error("return-to-standby failed")
            return False
        self.get_logger().info("dual-arm pick, place, and return-to-standby completed")
        return True


def main(args: Sequence[str] | None = None) -> None:
    """Run the dual-arm pick-and-place CLI demo."""
    default_config = str(
        Path(get_package_share_directory("gento_luna_manipulation"))
        / "config"
        / "dual_arm_pick_place_demo.yaml"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--dual-action", default="dual_arm_pick_place")
    parser.add_argument("--planning-action", default="plan_whole_body")
    parser.add_argument("--trajectory-action", default="follow_joint_trajectory")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--no-return-home", action="store_true")
    parser.add_argument("--standby-config", default="")
    parsed, ros_args = parser.parse_known_args(args)

    cfg = yaml.safe_load(Path(parsed.config).read_text(encoding="utf-8"))
    frame_id = str(cfg.get("frame_id", "base_Link"))

    goal = DualArmPickPlace.Goal()
    goal.left_object_name = str(cfg["left_object_name"])
    goal.right_object_name = str(cfg["right_object_name"])
    goal.left_place_pose = _pose(cfg["left_place_pose"], frame_id)
    goal.right_place_pose = _pose(cfg["right_place_pose"], frame_id)
    goal.approach_offset_m = float(cfg.get("approach_offset_m", 0.15))
    lift = cfg.get("lift_offset", [0.0, 0.0, 0.26])
    pre = cfg.get("pre_place_offset", [0.0, 0.0, 0.12])
    ret = cfg.get("retreat_offset", [0.0, 0.0, 0.12])
    goal.lift_offset.x, goal.lift_offset.y, goal.lift_offset.z = (
        float(lift[0]),
        float(lift[1]),
        float(lift[2]),
    )
    goal.pre_place_offset.x, goal.pre_place_offset.y, goal.pre_place_offset.z = (
        float(pre[0]),
        float(pre[1]),
        float(pre[2]),
    )
    goal.retreat_offset.x, goal.retreat_offset.y, goal.retreat_offset.z = (
        float(ret[0]),
        float(ret[1]),
        float(ret[2]),
    )
    goal.match_grasp_orientation = bool(cfg.get("match_grasp_orientation", True))
    goal.allow_sequential_fallback = (
        False
        if parsed.no_fallback
        else bool(cfg.get("allow_sequential_fallback", True))
    )
    goal.request_id = "dual_arm_pick_place_client"

    return_home = (
        False
        if parsed.no_return_home
        else bool(cfg.get("return_home_at_end", True))
    )

    rclpy.init(args=ros_args)
    client = DualArmPickPlaceClient(
        parsed.dual_action, parsed.planning_action, parsed.trajectory_action
    )
    try:
        ok = client.run_dual(
            goal, return_home=return_home, standby_config=parsed.standby_config
        )
    finally:
        client.destroy_node()
        rclpy.try_shutdown()
    if not ok:
        raise SystemExit(1)
