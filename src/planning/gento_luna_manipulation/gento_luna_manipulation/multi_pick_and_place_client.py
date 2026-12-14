"""Run a sequential multi-object pick-and-place demo from a YAML task list."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from gento_luna_interfaces.action import GraspObject, PlaceObject, PlanWholeBody
import rclpy
import yaml

from .pick_and_place_client import (
    PickAndPlaceClient,
    _pose,
    load_standby_joint_state,
)

_AXIS_MAP = {
    "x": GraspObject.Goal.AXIS_X,
    "y": GraspObject.Goal.AXIS_Y,
    "z": GraspObject.Goal.AXIS_Z,
}


@dataclass(frozen=True)
class PickPlaceTaskSpec:
    """One pick-and-place item in a sequential demo."""

    object_name: str
    tool_frame: str
    frame_id: str
    place_pose: tuple[float, float, float, float, float, float, float]
    approach_axis: str = "y"
    approach_offset_m: float = 0.15
    approach_in_tool_frame: bool = True
    hold_inactive_arm: bool = False
    lift_offset: tuple[float, float, float] = (0.0, 0.0, 0.20)
    pre_place_offset: tuple[float, float, float] = (0.0, 0.0, 0.12)
    retreat_offset: tuple[float, float, float] = (0.0, 0.0, 0.12)
    candidates: tuple[tuple[float, ...], ...] = ()
    match_grasp_orientation: bool = True


@dataclass(frozen=True)
class MultiPickPlaceConfig:
    """Parsed sequential multi-object demo configuration."""

    tasks: tuple[PickPlaceTaskSpec, ...]
    return_home_between_tasks: bool = False
    return_home_at_end: bool = True
    stop_on_failure: bool = False


def load_demo_config(path: str | Path) -> MultiPickPlaceConfig:
    """Load and validate a sequential multi-object pick-and-place YAML."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not data.get("tasks"):
        raise ValueError(f"demo config {path} must define a non-empty 'tasks' list")
    frame_id = str(data.get("frame_id", "base_Link"))
    defaults = data.get("defaults") or {}
    if not isinstance(defaults, Mapping):
        raise ValueError("'defaults' must be a mapping")

    specs: list[PickPlaceTaskSpec] = []
    for index, raw in enumerate(data["tasks"]):
        if not isinstance(raw, Mapping):
            raise ValueError(f"task[{index}] must be a mapping")
        merged = {**defaults, **raw}
        object_name = str(merged.get("object_name", "")).strip()
        if not object_name:
            raise ValueError(f"task[{index}] is missing 'object_name'")
        tool_frame = str(merged.get("tool_frame", "Arm_L_Finger_TCP"))
        if tool_frame not in ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP"):
            raise ValueError(f"task[{index}] invalid tool_frame {tool_frame!r}")
        place_pose = tuple(float(v) for v in merged["place_pose"])
        if len(place_pose) != 7 or not all(math.isfinite(v) for v in place_pose):
            raise ValueError(f"task[{index}] place_pose must have 7 finite floats")
        approach_axis = str(merged.get("approach_axis", "y"))
        if approach_axis not in _AXIS_MAP:
            raise ValueError(f"task[{index}] invalid approach_axis {approach_axis!r}")
        raw_cands = merged.get("candidates") or ()
        candidates = tuple(tuple(float(v) for v in c) for c in raw_cands)
        specs.append(
            PickPlaceTaskSpec(
                object_name=object_name,
                tool_frame=tool_frame,
                frame_id=str(merged.get("frame_id", frame_id)),
                place_pose=place_pose,
                approach_axis=approach_axis,
                approach_offset_m=float(merged.get("approach_offset_m", 0.15)),
                approach_in_tool_frame=bool(
                    merged.get("approach_in_tool_frame", True)
                ),
                hold_inactive_arm=bool(merged.get("hold_inactive_arm", False)),
                lift_offset=tuple(
                    float(v) for v in merged.get("lift_offset", (0.0, 0.0, 0.20))
                ),
                pre_place_offset=tuple(
                    float(v)
                    for v in merged.get("pre_place_offset", (0.0, 0.0, 0.12))
                ),
                retreat_offset=tuple(
                    float(v) for v in merged.get("retreat_offset", (0.0, 0.0, 0.12))
                ),
                candidates=candidates,
                match_grasp_orientation=bool(
                    merged.get("match_grasp_orientation", True)
                ),
            )
        )
    return MultiPickPlaceConfig(
        tasks=tuple(specs),
        return_home_between_tasks=bool(
            data.get("return_home_between_tasks", False)
        ),
        return_home_at_end=bool(data.get("return_home_at_end", True)),
        stop_on_failure=bool(data.get("stop_on_failure", False)),
    )


def build_goals(
    spec: PickPlaceTaskSpec, request_id: str
) -> tuple[GraspObject.Goal, PlaceObject.Goal]:
    """Build GraspObject and PlaceObject goals from a task spec."""
    grasp_goal = GraspObject.Goal()
    grasp_goal.object_name = spec.object_name
    grasp_goal.tool_frame = spec.tool_frame
    grasp_goal.hold_inactive_arm = spec.hold_inactive_arm
    grasp_goal.grasp_candidates = [
        _pose(values, spec.frame_id) for values in spec.candidates
    ]
    grasp_goal.approach_axis = _AXIS_MAP[spec.approach_axis]
    grasp_goal.approach_offset_m = spec.approach_offset_m
    grasp_goal.approach_in_tool_frame = spec.approach_in_tool_frame
    grasp_goal.grasp_path_position_tolerance = 0.02
    grasp_goal.grasp_path_orientation_tolerance = math.radians(10.0)
    grasp_goal.lift_offset.x = spec.lift_offset[0]
    grasp_goal.lift_offset.y = spec.lift_offset[1]
    grasp_goal.lift_offset.z = spec.lift_offset[2]
    grasp_goal.lift_path_position_tolerance = 0.02
    grasp_goal.lift_path_orientation_tolerance = math.radians(10.0)
    grasp_goal.lift_final_position_tolerance = 0.005
    grasp_goal.lift_final_orientation_tolerance = 0.05
    grasp_goal.request_id = request_id

    place_goal = PlaceObject.Goal()
    place_goal.object_name = spec.object_name
    place_goal.tool_frame = spec.tool_frame
    place_goal.hold_inactive_arm = spec.hold_inactive_arm
    place_goal.place_pose = _pose(spec.place_pose, spec.frame_id)
    place_goal.pre_place_offset.x = spec.pre_place_offset[0]
    place_goal.pre_place_offset.y = spec.pre_place_offset[1]
    place_goal.pre_place_offset.z = spec.pre_place_offset[2]
    place_goal.retreat_offset.x = spec.retreat_offset[0]
    place_goal.retreat_offset.y = spec.retreat_offset[1]
    place_goal.retreat_offset.z = spec.retreat_offset[2]
    place_goal.place_path_position_tolerance = 0.02
    place_goal.place_path_orientation_tolerance = math.radians(10.0)
    place_goal.retreat_path_position_tolerance = 0.02
    place_goal.retreat_path_orientation_tolerance = math.radians(10.0)
    place_goal.request_id = request_id
    return grasp_goal, place_goal


def return_to_standby(client: PickAndPlaceClient, standby_config: str = "") -> bool:
    """Plan and execute a whole-body return to the standby joint posture."""
    return client.return_to_standby(standby_config)


def run_sequence(
    client: Any,
    config: MultiPickPlaceConfig,
    *,
    standby_config: str = "",
    return_home_fn: Any = return_to_standby,
) -> tuple[int, int]:
    """Execute all configured pick-and-place tasks sequentially.

    Returns (succeeded_count, total_count).
    """
    total = len(config.tasks)
    succeeded = 0
    returned_on_last = False

    for index, spec in enumerate(config.tasks, start=1):
        is_last = index == total
        should_return_now = config.return_home_between_tasks or (
            is_last and config.return_home_at_end
        )
        client.get_logger().info(
            f"=== task {index}/{total}: object={spec.object_name!r}, "
            f"tool={spec.tool_frame!r}, return_home={should_return_now} ==="
        )
        grasp_goal, place_goal = build_goals(
            spec, request_id=f"multi_demo_{index}_{spec.object_name}"
        )
        ok = client.run_pick_and_place(
            grasp_goal,
            place_goal,
            return_home=should_return_now,
            standby_config=standby_config,
            match_grasp_orientation=spec.match_grasp_orientation,
        )
        if ok:
            succeeded += 1
            if is_last and should_return_now:
                returned_on_last = True
        else:
            client.get_logger().error(
                f"task {index}/{total} ({spec.object_name!r}) failed"
            )
            if config.stop_on_failure:
                break

    if config.return_home_at_end and not returned_on_last and succeeded > 0:
        client.get_logger().info(
            "=== final step: returning to standby posture ==="
        )
        if not return_home_fn(client, standby_config):
            return succeeded, total

    client.get_logger().info(
        f"sequential demo summary: {succeeded}/{total} objects placed"
    )
    return succeeded, total


def main(args: Sequence[str] | None = None) -> None:
    """Run the sequential multi-cube pick-and-place CLI demo."""
    default_config = str(
        Path(get_package_share_directory("gento_luna_manipulation"))
        / "config"
        / "multi_pick_place_demo.yaml"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--grasp-action", default="grasp_object")
    parser.add_argument("--place-action", default="place_object")
    parser.add_argument("--planning-action", default="plan_whole_body")
    parser.add_argument("--trajectory-action", default="follow_joint_trajectory")
    parser.add_argument("--standby-config", default="")
    parsed, ros_args = parser.parse_known_args(args)

    demo_config = load_demo_config(parsed.config)
    rclpy.init(args=ros_args)
    client = PickAndPlaceClient(
        parsed.grasp_action,
        parsed.place_action,
        parsed.planning_action,
        parsed.trajectory_action,
    )
    try:
        succeeded, total = run_sequence(
            client, demo_config, standby_config=parsed.standby_config
        )
    finally:
        client.destroy_node()
        rclpy.try_shutdown()
    if succeeded != total:
        raise SystemExit(1)
