#!/usr/bin/env python3
"""Validate the robot contract and optionally run one CuRobo v2 plan."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory

from gento_luna_curobo.backend import CuroboBackend, PlannerOptions
from gento_luna_curobo.config import (
    load_curobo_scene,
    load_joint_name_map,
    load_robot_contract,
)
from gento_luna_curobo.posture_aware_ik import PostureAwareOptions


def package_config(name: str) -> Path:
    return Path(get_package_share_directory("gento_luna_curobo")) / "config" / name


def description_config(name: str) -> Path:
    return Path(get_package_share_directory("gento_luna_description")) / "config" / name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-config", type=Path, default=package_config("gento_luna.yml"))
    parser.add_argument(
        "--world-config", type=Path, default=description_config("world_scene.yml")
    )
    parser.add_argument(
        "--joint-name-map",
        type=Path,
        default=package_config("joint_name_map.yml"),
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("joint", "single-left", "single-right", "dual"),
        default="joint",
        help="Planning mode; single-tool modes use posture-aware IK.",
    )
    parser.add_argument("--joint", default="Joint1_L")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()

    contract = load_robot_contract(args.robot_config)
    world = load_curobo_scene(args.world_config, contract.base_link)
    name_map = load_joint_name_map(args.joint_name_map, contract)
    print(f"robot_config={contract.config_path}")
    print(f"urdf={contract.urdf_path}")
    print(f"asset_root={contract.asset_root_path}")
    print(f"base_link={contract.base_link}")
    print(f"active_dof={len(contract.joint_names)}")
    print(f"curobo_joint_names={list(contract.joint_names)}")
    print(f"ros_joint_names={name_map.to_ros(contract.joint_names)}")
    print(f"tool_frames={list(contract.tool_frames)}")
    print(f"world_config={args.world_config.resolve()}")
    print(f"world_cuboids={list(world['cuboid'])}")
    if args.validate_only:
        return 0
    if args.mode == "joint" and args.joint not in contract.joint_names:
        parser.error(f"--joint must be one of {list(contract.joint_names)}")

    options = PlannerOptions(use_cuda_graph=args.warmup)
    with CuroboBackend(args.robot_config, args.world_config, options) as backend:
        if args.warmup:
            print(f"warmup_success={backend.warmup()}")
        start = backend.default_positions
        if args.mode == "joint":
            goal = list(start)
            goal[backend.joint_names.index(args.joint)] += args.delta
            result = backend.plan_cspace(
                start,
                goal,
                max_attempts=args.max_attempts,
            )
        else:
            targets = backend.compute_tool_poses(start)
            moved_links: list[str]
            if args.mode == "single-left":
                moved_links = ["Arm_L_Finger_TCP"]
            elif args.mode == "single-right":
                moved_links = ["Arm_R_Finger_TCP"]
            else:
                moved_links = list(backend.tool_frames)
            for link_name in moved_links:
                targets[link_name][0] += args.delta
            print(f"moved_tool_frames={moved_links}")
            print(f"tool_targets={targets}")
            if len(moved_links) == 1:
                outcome = backend.plan_posture_aware_pose(
                    start,
                    targets,
                    moved_links[0],
                    PostureAwareOptions(candidate_count=backend.num_ik_seeds),
                    max_attempts=args.max_attempts,
                )
                print(f"posture_aware_ik={outcome.diagnostics.summary()}")
                print(f"used_pose_fallback={outcome.used_pose_fallback}")
                result = outcome.planner_result
            else:
                result = backend.plan_pose(
                    start,
                    targets,
                    max_attempts=args.max_attempts,
                )
        success = backend.succeeded(result)
        print(f"planning_success={success}")
        print(f"planning_attempts={backend.last_planning_attempts}")
        if result is not None:
            print(f"solve_time={float(result.solve_time):.6f}")
            if success:
                trajectory = backend.interpolated_plan(result)
                print(f"trajectory_shape={tuple(trajectory.position.shape)}")
                print(f"trajectory_dt={trajectory.dt}")
        return 0 if success else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
