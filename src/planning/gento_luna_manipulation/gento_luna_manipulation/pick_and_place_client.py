"""Orchestrate end-to-end pick, place, and optional return-to-standby."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from gento_luna_interfaces.action import GraspObject, PlaceObject, PlanWholeBody
from gento_luna_interfaces.msg import ToolPoseGoal
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
import yaml


def load_standby_joint_state(config_path: str = "") -> JointState:
    """Load the standby joint posture from CuRobo's gento_luna.yml."""
    path = (
        Path(config_path)
        if config_path
        else Path(get_package_share_directory("gento_luna_curobo"))
        / "config"
        / "gento_luna.yml"
    )
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cspace = data["kinematics"]["cspace"]
    names = list(cspace["joint_names"])
    positions = [float(value) for value in cspace["default_joint_position"]]
    if len(names) != len(positions):
        raise ValueError(
            f"standby joint_names ({len(names)}) and default_joint_position "
            f"({len(positions)}) length mismatch in {path}"
        )
    message = JointState()
    message.name = names
    message.position = positions
    return message


def _quat_multiply(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _match_place_orientation(
    grasp_pose: PoseStamped,
    place_pose: PoseStamped,
    *,
    yaw_symmetry_rad: float = math.pi / 2.0,
) -> tuple[float, float, float, float]:
    """Rotate selected grasp orientation around world +Z by workspace azimuth delta.

    Keeping the same world quaternion when swinging from +x (bin) to +y (table)
    forces a -90 deg wrist counter-twist; rotating by the azimuth delta (snapped
    to object yaw symmetry) preserves natural forearm/wrist posture.
    """
    q = grasp_pose.pose.orientation
    gq = (float(q.w), float(q.x), float(q.y), float(q.z))
    norm = math.sqrt(sum(v * v for v in gq))
    gq = tuple(v / norm for v in gq)
    az_grasp = math.atan2(
        float(grasp_pose.pose.position.y), float(grasp_pose.pose.position.x)
    )
    az_place = math.atan2(
        float(place_pose.pose.position.y), float(place_pose.pose.position.x)
    )
    delta_az = math.atan2(
        math.sin(az_place - az_grasp), math.cos(az_place - az_grasp)
    )
    if yaw_symmetry_rad > 0.0:
        delta_az = round(delta_az / yaw_symmetry_rad) * yaw_symmetry_rad
    half = 0.5 * delta_az
    qz = (math.cos(half), 0.0, 0.0, math.sin(half))
    out = _quat_multiply(qz, gq)
    out_norm = math.sqrt(sum(v * v for v in out))
    return tuple(v / out_norm for v in out)


def _has_valid_orientation(orientation: Any) -> bool:
    values = (
        float(orientation.w),
        float(orientation.x),
        float(orientation.y),
        float(orientation.z),
    )
    if not all(math.isfinite(v) for v in values):
        return False
    norm = math.sqrt(sum(v * v for v in values))
    return norm > 1.0e-6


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


class PickAndPlaceClient(Node):
    """Top-level client composing grasp_object, place_object, and return-home."""

    def __init__(
        self,
        grasp_action: str,
        place_action: str,
        planning_action: str,
        trajectory_action: str,
    ) -> None:
        super().__init__("pick_and_place_client")
        self._grasp_client = ActionClient(self, GraspObject, grasp_action)
        self._place_client = ActionClient(self, PlaceObject, place_action)
        self._planner_client = ActionClient(self, PlanWholeBody, planning_action)
        self._trajectory_client = ActionClient(
            self, FollowJointTrajectory, trajectory_action
        )

    def _call_action(
        self,
        client: ActionClient,
        goal: Any,
        label: str,
        feedback_callback: Any = None,
        wait_timeout_sec: float = 15.0,
    ) -> Any:
        if not client.wait_for_server(timeout_sec=wait_timeout_sec):
            self.get_logger().error(f"{label} action server is unavailable")
            return None
        goal_future = client.send_goal_async(
            goal, feedback_callback=feedback_callback
        )
        rclpy.spin_until_future_complete(self, goal_future)
        handle = goal_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label} goal was rejected")
            return None
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error(f"{label} returned no result")
            return None
        return wrapped.result

    def _grasp_feedback(self, message: Any) -> None:
        fb = message.feedback
        self.get_logger().info(
            f"[pick] phase={fb.phase_name}, progress={fb.progress:.2f}, "
            f"attached={fb.object_attached}, message={fb.message}"
        )

    def _place_feedback(self, message: Any) -> None:
        fb = message.feedback
        self.get_logger().info(
            f"[place] phase={fb.phase_name}, progress={fb.progress:.2f}, "
            f"attached={fb.object_attached}, message={fb.message}"
        )

    def _planner_feedback(self, message: Any) -> None:
        fb = message.feedback
        self.get_logger().info(
            f"[return_home] stage={int(fb.stage)}, "
            f"attempt={int(fb.current_attempt)}, {fb.stage_message}"
        )

    def _plan_and_execute_joint_goal(
        self,
        joint_state: JointState,
        *,
        request_id: str,
        phase_name: str,
        max_attempts: int = 10,
    ) -> bool:
        goal = PlanWholeBody.Goal()
        goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_JOINT_STATE
        goal.use_current_state = True
        goal.goal_joint_state = joint_state
        goal.max_attempts = max_attempts
        goal.request_id = request_id
        goal.phase_name = phase_name
        plan_result = self._call_action(
            self._planner_client,
            goal,
            "plan_whole_body",
            feedback_callback=self._planner_feedback,
        )
        if plan_result is None or not plan_result.success:
            msg = "" if plan_result is None else plan_result.message
            self.get_logger().warning(f"{phase_name} planning failed: {msg}")
            return False

        traj_goal = FollowJointTrajectory.Goal()
        traj_goal.trajectory = plan_result.trajectory
        exec_result = self._call_action(
            self._trajectory_client,
            traj_goal,
            "follow_joint_trajectory",
        )
        if (
            exec_result is None
            or exec_result.error_code != FollowJointTrajectory.Result.SUCCESSFUL
        ):
            msg = "" if exec_result is None else exec_result.error_string
            self.get_logger().error(f"{phase_name} execution failed: {msg}")
            return False
        return True

    def return_to_standby(
        self,
        standby_config: str = "",
        *,
        active_tool_frame: str = "Arm_L_Finger_TCP",
    ) -> bool:
        """Return to standby joint posture, using a safe open-air waypoint fallback."""
        standby = load_standby_joint_state(standby_config)
        if self._plan_and_execute_joint_goal(
            standby,
            request_id="pick_and_place_return_home",
            phase_name="return_to_standby",
            max_attempts=10,
        ):
            return True

        # Fallback: move the active TCP to a clear open-air staging pose above
        # the workspace to unwind large joint deltas, then return to standby.
        self.get_logger().info(
            "direct return_to_standby failed; unwinding via open-air staging pose"
        )
        inactive = (
            "Arm_R_Finger_TCP"
            if active_tool_frame == "Arm_L_Finger_TCP"
            else "Arm_L_Finger_TCP"
        )
        y_sign = 1.0 if active_tool_frame == "Arm_L_Finger_TCP" else -1.0
        stage_goal = PlanWholeBody.Goal()
        stage_goal.goal_type = PlanWholeBody.Goal.GOAL_TYPE_TOOL_POSE
        stage_goal.use_current_state = True
        stage_goal.max_attempts = 10
        stage_goal.request_id = "pick_and_place_return_home_stage"
        stage_goal.phase_name = "return_to_standby_stage"
        tool_goal = ToolPoseGoal()
        tool_goal.link_name = active_tool_frame
        tool_goal.pose = _pose(
            (0.42, 0.35 * y_sign, 1.25, 0.7071068, 0.7071068, 0.0, 0.0),
            "base_Link",
        )
        tool_goal.position_tolerance = 0.02
        tool_goal.orientation_tolerance = 0.2
        stage_goal.tool_goals = [tool_goal]
        stage_goal.hold_links = [inactive]
        stage_plan = self._call_action(
            self._planner_client,
            stage_goal,
            "plan_whole_body",
            feedback_callback=self._planner_feedback,
        )
        if stage_plan is None or not stage_plan.success:
            msg = "" if stage_plan is None else stage_plan.message
            self.get_logger().error(
                f"return-to-standby staging planning failed: {msg}"
            )
            return False

        stage_exec = FollowJointTrajectory.Goal()
        stage_exec.trajectory = stage_plan.trajectory
        exec_res = self._call_action(
            self._trajectory_client, stage_exec, "follow_joint_trajectory"
        )
        if (
            exec_res is None
            or exec_res.error_code != FollowJointTrajectory.Result.SUCCESSFUL
        ):
            msg = "" if exec_res is None else exec_res.error_string
            self.get_logger().error(
                f"return-to-standby staging execution failed: {msg}"
            )
            return False

        return self._plan_and_execute_joint_goal(
            standby,
            request_id="pick_and_place_return_home_final",
            phase_name="return_to_standby",
            max_attempts=10,
        )

    def run_pick_and_place(
        self,
        grasp_goal: GraspObject.Goal,
        place_goal: PlaceObject.Goal,
        *,
        return_home: bool,
        standby_config: str,
        match_grasp_orientation: bool = True,
    ) -> bool:
        self.get_logger().info("step 1/3: executing grasp_object")
        grasp_result = self._call_action(
            self._grasp_client,
            grasp_goal,
            "grasp_object",
            feedback_callback=self._grasp_feedback,
        )
        if grasp_result is None or not grasp_result.success:
            msg = "" if grasp_result is None else grasp_result.message
            self.get_logger().error(f"pick failed: {msg}")
            return False

        if match_grasp_orientation and _has_valid_orientation(
            grasp_result.selected_grasp_pose.pose.orientation
        ):
            matched_q = _match_place_orientation(
                grasp_result.selected_grasp_pose, place_goal.place_pose
            )
            place_goal.place_pose.pose.orientation.w = matched_q[0]
            place_goal.place_pose.pose.orientation.x = matched_q[1]
            place_goal.place_pose.pose.orientation.y = matched_q[2]
            place_goal.place_pose.pose.orientation.z = matched_q[3]
            self.get_logger().info(
                "matched place_pose orientation to grasp + workspace azimuth: "
                f"wxyz=[{matched_q[0]:.4f}, {matched_q[1]:.4f}, "
                f"{matched_q[2]:.4f}, {matched_q[3]:.4f}]"
            )

        self.get_logger().info("step 2/3: executing place_object")
        place_result = self._call_action(
            self._place_client,
            place_goal,
            "place_object",
            feedback_callback=self._place_feedback,
        )
        if place_result is None or not place_result.success:
            msg = "" if place_result is None else place_result.message
            self.get_logger().error(f"place failed: {msg}")
            return False

        if not return_home:
            self.get_logger().info(
                "pick and place complete (return-to-standby skipped)"
            )
            return True

        self.get_logger().info(
            "step 3/3: planning and executing return to standby posture"
        )
        if not self.return_to_standby(
            standby_config, active_tool_frame=place_goal.tool_frame
        ):
            self.get_logger().error("return-to-standby failed")
            return False

        self.get_logger().info(
            "pick, place, and return-to-standby completed successfully"
        )
        return True


def main(args: Sequence[str] | None = None) -> None:
    """Run the full pick-and-place CLI workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--grasp-action", default="grasp_object")
    parser.add_argument("--place-action", default="place_object")
    parser.add_argument("--planning-action", default="plan_whole_body")
    parser.add_argument("--trajectory-action", default="follow_joint_trajectory")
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
    parser.add_argument("--approach-axis", choices=("x", "y", "z"), default="z")
    parser.add_argument("--approach-offset", type=float, default=-0.15)
    parser.add_argument("--approach-in-world", action="store_true")
    parser.add_argument("--hold-inactive-arm", action="store_true")
    parser.add_argument(
        "--lift-offset", nargs=3, type=float, default=(0.0, 0.0, 0.10)
    )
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
        "--keep-place-orientation",
        action="store_true",
        help="Keep the exact CLI --place-pose orientation instead of matching the selected grasp orientation.",
    )
    parser.add_argument(
        "--no-return-home",
        action="store_true",
        help="Skip returning to the standby joint posture after place.",
    )
    parser.add_argument(
        "--standby-config",
        default="",
        help="Optional path to gento_luna.yml containing cspace standby joints.",
    )
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = PickAndPlaceClient(
        parsed.grasp_action,
        parsed.place_action,
        parsed.planning_action,
        parsed.trajectory_action,
    )
    try:
        grasp_goal = GraspObject.Goal()
        grasp_goal.hold_inactive_arm = parsed.hold_inactive_arm
        grasp_goal.object_name = parsed.object_name
        grasp_goal.tool_frame = parsed.tool_frame
        grasp_goal.grasp_candidates = (
            []
            if parsed.auto_candidates
            else [_pose(values, parsed.frame_id) for values in parsed.candidate]
        )
        grasp_goal.approach_axis = {
            "x": GraspObject.Goal.AXIS_X,
            "y": GraspObject.Goal.AXIS_Y,
            "z": GraspObject.Goal.AXIS_Z,
        }[parsed.approach_axis]
        grasp_goal.approach_offset_m = parsed.approach_offset
        grasp_goal.approach_in_tool_frame = not parsed.approach_in_world
        grasp_goal.grasp_path_position_tolerance = 0.02
        grasp_goal.grasp_path_orientation_tolerance = math.radians(10.0)
        grasp_goal.lift_offset.x = parsed.lift_offset[0]
        grasp_goal.lift_offset.y = parsed.lift_offset[1]
        grasp_goal.lift_offset.z = parsed.lift_offset[2]
        grasp_goal.lift_path_position_tolerance = 0.02
        grasp_goal.lift_path_orientation_tolerance = math.radians(10.0)
        grasp_goal.lift_final_position_tolerance = 0.005
        grasp_goal.lift_final_orientation_tolerance = 0.05
        grasp_goal.request_id = "pick_and_place_client"

        place_goal = PlaceObject.Goal()
        place_goal.object_name = parsed.object_name
        place_goal.tool_frame = parsed.tool_frame
        place_goal.hold_inactive_arm = parsed.hold_inactive_arm
        place_goal.place_pose = _pose(parsed.place_pose, parsed.frame_id)
        place_goal.pre_place_offset.x = parsed.pre_place_offset[0]
        place_goal.pre_place_offset.y = parsed.pre_place_offset[1]
        place_goal.pre_place_offset.z = parsed.pre_place_offset[2]
        place_goal.retreat_offset.x = parsed.retreat_offset[0]
        place_goal.retreat_offset.y = parsed.retreat_offset[1]
        place_goal.retreat_offset.z = parsed.retreat_offset[2]
        place_goal.place_path_position_tolerance = 0.02
        place_goal.place_path_orientation_tolerance = math.radians(10.0)
        place_goal.retreat_path_position_tolerance = 0.02
        place_goal.retreat_path_orientation_tolerance = math.radians(10.0)
        place_goal.request_id = "pick_and_place_client"

        success = node.run_pick_and_place(
            grasp_goal,
            place_goal,
            return_home=not parsed.no_return_home,
            standby_config=parsed.standby_config,
            match_grasp_orientation=not parsed.keep_place_orientation,
        )
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if not success:
        raise SystemExit(1)
