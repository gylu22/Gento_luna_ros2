"""Small public-API adapter around the installed CuRobo v2 package."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import RobotContract, load_curobo_scene, load_robot_contract
from .planner_diagnostics import PlannerTelemetry, planner_telemetry
from .posture_aware_ik import (
    PostureAwareIkDiagnostics,
    PostureAwareOptions,
    joint_groups_for_active_tool,
    posture_distance_weights,
)


@dataclass(frozen=True)
class PlannerOptions:
    num_ik_seeds: int | None = None
    num_trajopt_seeds: int | None = None
    random_seed: int = 123
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    interpolation_dt: float = 0.025
    use_cuda_graph: bool = True
    self_collision_check: bool = True


@dataclass(frozen=True)
class PostureAwarePlanOutcome:
    """Result and diagnostics from one posture-aware single-arm request."""

    planner_result: Any
    diagnostics: PostureAwareIkDiagnostics
    inactive_joint_names: tuple[str, ...]
    used_pose_fallback: bool = False


class CuroboBackend:
    """Own one persistent MotionPlanner and hide CuRobo API changes from ROS."""

    def __init__(
        self,
        robot_config: str | Path,
        world_config: str | Path | None = None,
        options: PlannerOptions = PlannerOptions(),
    ) -> None:
        self.contract: RobotContract = load_robot_contract(robot_config)
        self._position_tolerance = float(options.position_tolerance)
        self._orientation_tolerance = float(options.orientation_tolerance)
        world_path = None if world_config is None else Path(world_config).resolve()

        # Keep imports local so config validation and ROS package discovery work
        # without initializing torch/CUDA.
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CuRobo MotionPlanner cannot start")
        scene_model = (
            None
            if world_path is None
            else load_curobo_scene(world_path, self.contract.base_link)
        )
        self._world_cuboids = {} if scene_model is None else scene_model["cuboid"]
        kwargs: dict[str, Any] = {
            "robot": self.contract.robot_data,
            "scene_model": scene_model,
            "position_tolerance": options.position_tolerance,
            "orientation_tolerance": options.orientation_tolerance,
            "interpolation_dt": options.interpolation_dt,
            "use_cuda_graph": options.use_cuda_graph,
            "self_collision_check": options.self_collision_check,
            "random_seed": options.random_seed,
        }
        if options.num_ik_seeds is not None:
            kwargs["num_ik_seeds"] = options.num_ik_seeds
        if options.num_trajopt_seeds is not None:
            kwargs["num_trajopt_seeds"] = options.num_trajopt_seeds
        self._planner = MotionPlanner(MotionPlannerCfg.create(**kwargs))

        if tuple(self._planner.joint_names) != self.contract.joint_names:
            self.close()
            raise RuntimeError(
                "CuRobo planner joint order differs from gento_luna.yml: "
                f"{self._planner.joint_names}"
            )
        if tuple(self._planner.tool_frames) != self.contract.tool_frames:
            self.close()
            raise RuntimeError(
                "CuRobo planner tool frames differ from gento_luna.yml: "
                f"{self._planner.tool_frames}"
            )

    @property
    def joint_names(self) -> list[str]:
        return list(self._planner.joint_names)

    @property
    def tool_frames(self) -> list[str]:
        return list(self._planner.tool_frames)

    @property
    def num_ik_seeds(self) -> int:
        """Return the effective IK seed count after CuRobo defaults."""
        return int(self._planner.ik_solver.config.num_seeds)

    @property
    def num_trajopt_seeds(self) -> int:
        """Return the effective trajectory optimization seed count."""
        return int(self._planner.trajopt_solver.config.num_seeds)

    @property
    def default_positions(self) -> list[float]:
        return self._planner.default_joint_state.position.reshape(-1).detach().cpu().tolist()

    @property
    def last_planning_attempts(self) -> int:
        return int(self._planner.last_planning_attempts)

    def telemetry(self, result: Any) -> PlannerTelemetry:
        """Return a CPU-only snapshot of telemetry from the latest plan call."""
        return planner_telemetry(result, self._planner)

    @property
    def world_object_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._world_cuboids))

    def world_object_pose(self, object_name: str) -> list[float]:
        if object_name not in self._world_cuboids:
            raise ValueError(f"unknown world object {object_name!r}")
        return list(self._world_cuboids[object_name]["pose"])

    def update_world_object_pose(
        self, object_name: str, pose_wxyz: Sequence[float]
    ) -> None:
        """Move one existing CuRobo world obstacle."""
        if object_name not in self._world_cuboids:
            raise ValueError(f"unknown world object {object_name!r}")
        from curobo.types import Pose

        pose = Pose.from_list(
            list(pose_wxyz), device_cfg=self._planner.default_joint_state.device_cfg
        )
        self._planner.scene_collision_checker.update_obstacle_pose(
            object_name, pose, env_idx=0
        )
        self._world_cuboids[object_name]["pose"] = list(pose_wxyz)

    def enable_world_object(self, object_name: str, *, enable: bool) -> None:
        if object_name not in self._world_cuboids:
            raise ValueError(f"unknown world object {object_name!r}")
        self._planner.scene_collision_checker.enable_obstacle(
            object_name, enable=enable, env_idx=0
        )

    def attach_world_object(
        self,
        object_name: str,
        finger_tcp: str,
        positions: Sequence[float],
        pose_wxyz: Sequence[float],
    ) -> str:
        """Represent one cuboid with eight payload spheres at a Finger TCP."""
        if object_name not in self._world_cuboids:
            raise ValueError(f"unknown world object {object_name!r}")
        payload_links = {
            "Arm_L_Finger_TCP": "gento_luna_payload_left",
            "Arm_R_Finger_TCP": "gento_luna_payload_right",
        }
        if finger_tcp not in payload_links:
            raise ValueError(f"unsupported attachment link {finger_tcp!r}")

        import torch
        from curobo.types import Pose

        device_cfg = self._planner.default_joint_state.device_cfg
        tcp_values = self.compute_tool_poses(positions)[finger_tcp]
        tcp_pose = Pose.from_list(tcp_values, device_cfg=device_cfg)
        object_pose = Pose.from_list(list(pose_wxyz), device_cfg=device_cfg)
        object_in_tcp = tcp_pose.inverse().multiply(object_pose)
        dims = self._world_cuboids[object_name]["dims"]
        centers = device_cfg.to_device(
            [
                [sx * dims[0] * 0.25, sy * dims[1] * 0.25, sz * dims[2] * 0.25]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        )
        centers = object_in_tcp.transform_points(centers).reshape(8, 3)
        radius = 0.25 * math.sqrt(sum(float(value) ** 2 for value in dims))
        spheres = torch.cat(
            [centers, device_cfg.to_device([[radius]]).repeat(8, 1)], dim=-1
        )
        payload_link = payload_links[finger_tcp]
        self._planner.attachment_manager.update(
            spheres, self.make_joint_state(positions), link_name=payload_link
        )
        self.update_world_object_pose(object_name, pose_wxyz)
        self.enable_world_object(object_name, enable=False)
        torch.cuda.synchronize(device_cfg.device)
        return payload_link

    def detach_world_object(
        self, object_name: str, payload_link: str, pose_wxyz: Sequence[float]
    ) -> None:
        """Clear payload spheres and restore the world obstacle."""
        self.update_world_object_pose(object_name, pose_wxyz)
        self._planner.attachment_manager.detach(
            link_name=payload_link, enable_obstacle_names=[]
        )
        self.enable_world_object(object_name, enable=True)

    def warmup(self, *, enable_graph: bool = True, iterations: int = 5) -> bool:
        return bool(
            self._planner.warmup(
                enable_graph=enable_graph,
                num_warmup_iterations=iterations,
            )
        )

    def make_joint_state(self, positions: Sequence[float]):
        if len(positions) != len(self.joint_names):
            raise ValueError(
                f"received {len(positions)} positions; expected {len(self.joint_names)}"
            )
        from curobo.types import JointState

        template = self._planner.default_joint_state.position
        tensor = template.new_tensor(positions).reshape(1, -1)
        return JointState.from_position(tensor, joint_names=self.joint_names)

    def compute_tool_poses(self, positions: Sequence[float]) -> dict[str, list[float]]:
        """Return configured tool poses as ``xyz + wxyz`` lists."""
        state = self._planner.compute_kinematics(self.make_joint_state(positions))
        if state.tool_poses is None:
            raise RuntimeError("CuRobo kinematics returned no tool poses")
        result: dict[str, list[float]] = {}
        for name in self.tool_frames:
            pose = state.tool_poses.get_link_pose(name)
            position = pose.position.reshape(-1, 3)[0].detach().cpu().tolist()
            quaternion = pose.quaternion.reshape(-1, 4)[0].detach().cpu().tolist()
            result[name] = position + quaternion
        return result

    def _make_pose_goal(self, targets_wxyz: Mapping[str, Sequence[float]]):
        if set(targets_wxyz) != set(self.tool_frames):
            raise ValueError(
                "pose planning requires exactly all configured tool frames; "
                f"expected {self.tool_frames}, received {sorted(targets_wxyz)}"
            )
        from curobo.types import GoalToolPose, Pose

        device_cfg = self._planner.default_joint_state.device_cfg
        poses = {
            name: Pose.from_list(list(targets_wxyz[name]), device_cfg=device_cfg)
            for name in self.tool_frames
        }
        return GoalToolPose.from_poses(poses, ordered_tool_frames=self.tool_frames)

    def _set_tool_pose_tracking(self, tool_frame: str, *, enabled: bool) -> None:
        """Update both IK and TrajOpt through the MotionPlanner public API."""
        from curobo.types import ToolPoseCriteria

        device_cfg = self._planner.default_joint_state.device_cfg
        if enabled:
            ik_scale = float(
                self._planner.ik_solver.config.non_terminal_tool_pose_weight_factor
            )
            trajopt_scale = float(
                self._planner.trajopt_solver.config.non_terminal_tool_pose_weight_factor
            )
            if ik_scale != trajopt_scale:
                raise RuntimeError(
                    "IK and TrajOpt use different non-terminal tool-pose scales; "
                    "cannot restore one shared criterion safely"
                )
            criterion = ToolPoseCriteria.track_pose(
                non_terminal_scale=ik_scale,
                device_cfg=device_cfg,
            )
        else:
            criterion = ToolPoseCriteria.disabled(device_cfg=device_cfg)
        self._planner.update_tool_pose_criteria({tool_frame: criterion})

    def plan_posture_aware_pose(
        self,
        start_positions: Sequence[float],
        targets_wxyz: Mapping[str, Sequence[float]],
        active_tool: str,
        options: PostureAwareOptions,
        *,
        max_attempts: int = 5,
        enable_graph_attempt: int = 1,
        finetune_attempts: int = 1,
    ) -> PostureAwarePlanOutcome:
        """Select a posture-safe IK endpoint, then plan a c-space connection."""
        options.validate()
        if options.candidate_count > self.num_ik_seeds:
            raise ValueError(
                "posture-aware candidate_count must not exceed configured IK seeds: "
                f"{options.candidate_count} > {self.num_ik_seeds}"
            )

        import torch
        from curobo.types import JointState

        groups = joint_groups_for_active_tool(self.joint_names, active_tool)
        if groups.inactive_tool not in targets_wxyz:
            raise ValueError(
                f"posture-aware request is missing inactive tool {groups.inactive_tool}"
            )
        goal = self._make_pose_goal(targets_wxyz)
        start_state = self.make_joint_state(start_positions)
        start = start_state.position.reshape(-1)
        limits = self._planner.kinematics.get_joint_limits().position
        lower = limits[0].to(device=start.device, dtype=start.dtype)
        upper = limits[1].to(device=start.device, dtype=start.dtype)
        generator = torch.Generator(device=start.device)
        generator.manual_seed(options.random_seed)
        seeds = lower + torch.rand(
            (options.candidate_count, len(self.joint_names)),
            device=start.device,
            dtype=start.dtype,
            generator=generator,
        ) * (upper - lower)
        seeds[0] = start
        inactive_indices = list(groups.inactive_arm)
        body_indices = list(groups.body)
        head_indices = list(groups.head)
        seeds[:, inactive_indices] = start[inactive_indices]
        seeds[:, head_indices] = start[head_indices]

        self._set_tool_pose_tracking(groups.inactive_tool, enabled=False)
        try:
            ik_result = self._planner.ik_solver.solve_pose(
                goal,
                current_state=start_state,
                seed_config=seeds.unsqueeze(0),
                return_seeds=options.candidate_count,
            )
            success = ik_result.success[0]
            solutions = ik_result.solution[0]
            delta = solutions - start.unsqueeze(0)
            inactive_delta = torch.max(
                torch.abs(delta[:, inactive_indices]), dim=1
            ).values

            candidate_state = JointState.from_position(
                solutions, joint_names=self.joint_names
            )
            candidate_kinematics = self._planner.compute_kinematics(candidate_state)
            if candidate_kinematics.tool_poses is None:
                raise RuntimeError("candidate FK returned no tool poses")
            actual_pose = candidate_kinematics.tool_poses.get_link_pose(active_tool)
            target_pose = goal.get_link_pose(active_tool)
            actual_position = actual_pose.position.reshape(-1, 3)
            actual_quaternion = actual_pose.quaternion.reshape(-1, 4)
            target_position = target_pose.position.reshape(-1, 3)[0]
            target_quaternion = target_pose.quaternion.reshape(-1, 4)[0]
            position_error = torch.linalg.norm(
                actual_position - target_position.unsqueeze(0), dim=-1
            )
            quaternion_dot = torch.sum(
                actual_quaternion * target_quaternion.unsqueeze(0), dim=-1
            )
            orientation_error = 2.0 * torch.acos(
                torch.clamp(torch.abs(quaternion_dot), 0.0, 1.0)
            )
            pose_safe = torch.logical_and(
                position_error <= self._position_tolerance,
                orientation_error <= self._orientation_tolerance,
            )
            safe = torch.logical_and(
                torch.logical_and(success, pose_safe),
                inactive_delta <= options.inactive_arm_max_delta_rad,
            )
            success_count = int(torch.count_nonzero(success).item())
            pose_safe_count = int(
                torch.count_nonzero(torch.logical_and(success, pose_safe)).item()
            )
            safe_count = int(torch.count_nonzero(safe).item())
            minimum_inactive_delta = (
                float(torch.min(inactive_delta[success]).item())
                if success_count
                else math.inf
            )
            diagnostic_values: dict[str, Any] = {
                "candidate_count": options.candidate_count,
                "solver_success_count": success_count,
                "pose_safe_count": pose_safe_count,
                "posture_safe_count": safe_count,
                "minimum_position_error_m": float(torch.min(position_error).item()),
                "minimum_orientation_error_rad": float(
                    torch.min(orientation_error).item()
                ),
                "minimum_inactive_arm_max_delta_rad": minimum_inactive_delta,
                "ik_solve_time_sec": float(ik_result.solve_time),
                "ik_total_time_sec": float(ik_result.total_time),
            }
            inactive_names = tuple(
                self.joint_names[index] for index in groups.inactive_arm
            )
            if safe_count == 0:
                return PostureAwarePlanOutcome(
                    planner_result=None,
                    diagnostics=PostureAwareIkDiagnostics(**diagnostic_values),
                    inactive_joint_names=inactive_names,
                )

            base_weights = self.contract.robot_data["kinematics"]["cspace"][
                "cspace_distance_weight"
            ]
            weights = start.new_tensor(
                posture_distance_weights(base_weights, groups, options)
            )
            scores = torch.sum(weights.unsqueeze(0) * delta.square(), dim=1)
            scores[~safe] = torch.inf
            selected = int(torch.argmin(scores).item())
            selected_inactive_delta = float(inactive_delta[selected].item())
            selected_body_delta = float(
                torch.max(torch.abs(delta[selected, body_indices])).item()
            )
            selected_head_delta = float(
                torch.max(torch.abs(delta[selected, head_indices])).item()
            )
            diagnostics = PostureAwareIkDiagnostics(
                **diagnostic_values,
                selected_candidate=selected,
                selected_score=float(scores[selected].item()),
                selected_inactive_arm_max_delta_rad=selected_inactive_delta,
                selected_body_max_delta_rad=selected_body_delta,
                selected_head_max_delta_rad=selected_head_delta,
            )
            goal_state = JointState.from_position(
                solutions[selected].unsqueeze(0), joint_names=self.joint_names
            )
            planner_result = self._planner.plan_cspace(
                goal_state,
                start_state,
                max_attempts=max_attempts,
                enable_graph_attempt=enable_graph_attempt,
                finetune_attempts=finetune_attempts,
            )
            used_pose_fallback = False
            if not self.succeeded(planner_result) and options.enable_pose_fallback:
                used_pose_fallback = True
                planner_result = self._planner.plan_pose(
                    goal,
                    start_state,
                    max_attempts=max_attempts,
                    enable_graph_attempt=enable_graph_attempt,
                    finetune_attempts=finetune_attempts,
                )
            return PostureAwarePlanOutcome(
                planner_result=planner_result,
                diagnostics=diagnostics,
                inactive_joint_names=inactive_names,
                used_pose_fallback=used_pose_fallback,
            )
        finally:
            self._set_tool_pose_tracking(groups.inactive_tool, enabled=True)

    def plan_cspace(
        self,
        start_positions: Sequence[float],
        goal_positions: Sequence[float],
        *,
        max_attempts: int = 5,
        enable_graph_attempt: int = 1,
        finetune_attempts: int = 1,
    ):
        return self._planner.plan_cspace(
            self.make_joint_state(goal_positions),
            self.make_joint_state(start_positions),
            max_attempts=max_attempts,
            enable_graph_attempt=enable_graph_attempt,
            finetune_attempts=finetune_attempts,
        )

    def plan_pose(
        self,
        start_positions: Sequence[float],
        targets_wxyz: Mapping[str, Sequence[float]],
        *,
        max_attempts: int = 5,
        enable_graph_attempt: int = 1,
        finetune_attempts: int = 1,
        outer_iterations: int = 2,
    ):
        """
        Plan to explicit targets for every configured tool frame.

        Each target is ``[x, y, z, qw, qx, qy, qz]``. Partial tool tracking
        is deliberately deferred until its policy is defined at the ROS layer.
        """
        goal = self._make_pose_goal(targets_wxyz)
        return self._planner.plan_pose(
            goal,
            self.make_joint_state(start_positions),
            max_attempts=max_attempts,
            enable_graph_attempt=enable_graph_attempt,
            finetune_attempts=finetune_attempts,
            outer_iterations=outer_iterations,
        )

    @staticmethod
    def succeeded(result: Any) -> bool:
        return result is not None and bool(result.success.any().item())

    @staticmethod
    def interpolated_plan(result: Any):
        if result is None:
            raise ValueError("planning result is None")
        return result.get_interpolated_plan()

    def close(self) -> None:
        planner = getattr(self, "_planner", None)
        if planner is not None:
            planner.destroy()
            self._planner = None

    def __enter__(self) -> "CuroboBackend":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
