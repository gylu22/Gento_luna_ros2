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
class ComSupportOptions:
    """2D center-of-mass (CoM) support-region constraint options."""

    enabled: bool = False
    support_bounds_m: tuple[float, float, float, float] = (-0.23, 0.23, -0.205, 0.205)
    margin_m: float = 0.05
    constraint_margin_m: float = 0.03
    weight: float = 100.0
    center_weight: float = 1.0
    constraint_weight: float = 100.0

    def validate(self) -> None:
        if not self.enabled:
            return
        if len(self.support_bounds_m) != 4 or not all(
            math.isfinite(float(v)) for v in self.support_bounds_m
        ):
            raise ValueError("com_support_bounds_m must be 4 finite values [xmin, xmax, ymin, ymax]")
        x_min, x_max, y_min, y_max = (float(v) for v in self.support_bounds_m)
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("com_support_bounds_m must satisfy xmin < xmax and ymin < ymax")
        for name, val in (
            ("com_support_margin_m", self.margin_m),
            ("com_support_constraint_margin_m", self.constraint_margin_m),
            ("com_support_weight", self.weight),
            ("com_support_center_weight", self.center_weight),
            ("com_support_constraint_weight", self.constraint_weight),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")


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
    max_goalset: int = 16
    free_arm_plan_trials: int = 2
    free_arm_motion_weight: float = 10.0
    com_support: ComSupportOptions = ComSupportOptions()


@dataclass(frozen=True)
class PostureAwarePlanOutcome:
    """Result and diagnostics from one posture-aware single-arm request."""

    planner_result: Any
    diagnostics: PostureAwareIkDiagnostics
    inactive_joint_names: tuple[str, ...]
    used_pose_fallback: bool = False


def waypoint_target_rows(
    tool_frames: Sequence[str],
    start_poses: Mapping[str, Sequence[float]],
    active_tool: str,
    waypoints_wxyz: Sequence[Sequence[float]],
) -> tuple[
    list[list[list[list[float]]]],
    list[list[list[list[float]]]],
]:
    """Build normalized waypoint rows and hold every inactive tool pose."""
    if active_tool not in tool_frames:
        raise ValueError(
            f"active tool must be one of {list(tool_frames)}; "
            f"received {active_tool!r}"
        )
    if not waypoints_wxyz:
        raise ValueError("at least one Cartesian waypoint is required")
    if len(waypoints_wxyz) > 72:
        raise ValueError(
            "the configured 16-knot planner supports at most 72 waypoints"
        )
    missing = [frame for frame in tool_frames if frame not in start_poses]
    if missing:
        raise ValueError(f"start poses are missing tool frames: {missing}")

    position_rows: list[list[list[list[float]]]] = []
    quaternion_rows: list[list[list[list[float]]]] = []
    for index, waypoint in enumerate(waypoints_wxyz):
        values = [float(value) for value in waypoint]
        if len(values) != 7 or not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"waypoint {index} must contain seven finite xyz+wxyz values"
            )
        norm = math.sqrt(sum(value * value for value in values[3:]))
        if norm < 1.0e-9:
            raise ValueError(f"waypoint {index} quaternion has zero norm")
        values[3:] = [value / norm for value in values[3:]]
        targets = {
            frame: values if frame == active_tool else list(start_poses[frame])
            for frame in tool_frames
        }
        position_rows.append(
            [[list(targets[frame][:3])] for frame in tool_frames]
        )
        quaternion_rows.append(
            [[list(targets[frame][3:])] for frame in tool_frames]
        )
    return position_rows, quaternion_rows


def grasp_candidate_rows(
    tool_frames: Sequence[str],
    start_poses: Mapping[str, Sequence[float]],
    active_tool: str,
    candidates_wxyz: Sequence[Sequence[float]],
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Build a padded multi-tool goalset for one active tool.

    CuRobo requires every configured tool in the tensor. The inactive row uses
    its measured pose, but its pose criterion is disabled while planning so
    that arm remains collision-checked and otherwise free to move.
    """
    if active_tool not in tool_frames:
        raise ValueError(
            f"active tool must be one of {list(tool_frames)}; "
            f"received {active_tool!r}"
        )
    if not candidates_wxyz or len(candidates_wxyz) > 16:
        raise ValueError("grasp candidates must contain between 1 and 16 poses")
    missing = [frame for frame in tool_frames if frame not in start_poses]
    if missing:
        raise ValueError(f"start poses are missing tool frames: {missing}")

    normalized: list[list[float]] = []
    for index, candidate in enumerate(candidates_wxyz):
        values = [float(value) for value in candidate]
        if len(values) != 7 or not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"candidate {index} must contain seven finite xyz+wxyz values"
            )
        norm = math.sqrt(sum(value * value for value in values[3:]))
        if norm < 1.0e-9:
            raise ValueError(f"candidate {index} quaternion has zero norm")
        values[3:] = [value / norm for value in values[3:]]
        normalized.append(values)

    positions: list[list[list[float]]] = []
    quaternions: list[list[list[float]]] = []
    for frame in tool_frames:
        targets = (
            normalized
            if frame == active_tool
            else [list(start_poses[frame]) for _ in normalized]
        )
        positions.append([list(target[:3]) for target in targets])
        quaternions.append([list(target[3:]) for target in targets])
    return positions, quaternions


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
        self._free_arm_plan_trials = options.free_arm_plan_trials
        self._free_arm_motion_weight = options.free_arm_motion_weight
        if not 1 <= self._free_arm_plan_trials <= 8:
            raise ValueError("free_arm_plan_trials must be between 1 and 8")
        if not math.isfinite(self._free_arm_motion_weight) or self._free_arm_motion_weight <= 0:
            raise ValueError("free_arm_motion_weight must be finite and positive")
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
            "max_goalset": options.max_goalset,
            "optimizer_collision_activation_distance": 0.025,
        }
        if options.num_ik_seeds is not None:
            kwargs["num_ik_seeds"] = options.num_ik_seeds
        if options.num_trajopt_seeds is not None:
            kwargs["num_trajopt_seeds"] = options.num_trajopt_seeds
        options.com_support.validate()
        planner_cfg = MotionPlannerCfg.create(**kwargs)
        if options.com_support.enabled:
            self._apply_com_support(planner_cfg, options.com_support)
        self._planner = MotionPlanner(planner_cfg)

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

    @staticmethod
    def _apply_com_support(planner_cfg: Any, com_options: ComSupportOptions) -> None:
        """Inject 2D CoM support cost and constraint into IK and TrajOpt rollouts."""
        from curobo._src.cost.cost_com_support_cfg import ComSupportCostCfg

        bounds = [float(v) for v in com_options.support_bounds_m]
        for solver_attr in ("ik_solver_config", "trajopt_solver_config"):
            solver_cfg = getattr(planner_cfg, solver_attr, None)
            if solver_cfg is None:
                continue
            rollouts: list[Any] = []
            opt_rollouts = getattr(solver_cfg, "optimizer_rollout_configs", None)
            if opt_rollouts:
                rollouts.extend(opt_rollouts)
            metrics_rollout = getattr(solver_cfg, "metrics_rollout_config", None)
            if metrics_rollout is not None:
                rollouts.append(metrics_rollout)
            for rollout_cfg in rollouts:
                if rollout_cfg.cost_cfg is not None:
                    rollout_cfg.cost_cfg.com_support_cfg = ComSupportCostCfg(
                        weight=float(com_options.weight),
                        support_bounds=bounds,
                        margin=float(com_options.margin_m),
                        center_weight=float(com_options.center_weight),
                        convert_to_binary=False,
                        device_cfg=rollout_cfg.device_cfg,
                    )
                if rollout_cfg.constraint_cfg is not None:
                    rollout_cfg.constraint_cfg.com_support_cfg = ComSupportCostCfg(
                        weight=float(com_options.constraint_weight),
                        support_bounds=bounds,
                        margin=float(com_options.constraint_margin_m),
                        center_weight=0.0,
                        convert_to_binary=True,
                        device_cfg=rollout_cfg.device_cfg,
                    )
                if rollout_cfg.transition_model_cfg is not None:
                    rollout_cfg.transition_model_cfg.compute_com = True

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

    def clamp_positions(
        self, positions: Sequence[float], *, epsilon: float = 2.0e-3
    ) -> list[float]:
        """Clamp joint positions into CuRobo's active joint position limits."""
        limits = self._planner.kinematics.get_joint_limits().position
        lowers = limits[0].reshape(-1).detach().cpu().tolist()
        uppers = limits[1].reshape(-1).detach().cpu().tolist()
        clamped: list[float] = []
        for value, lower, upper in zip(positions, lowers, uppers):
            lo = lower + epsilon if upper - lower > 2.0 * epsilon else lower
            hi = upper - epsilon if upper - lower > 2.0 * epsilon else upper
            clamped.append(min(max(float(value), lo), hi))
        return clamped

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
        self._planner.reset_seed()

    def enable_world_object(self, object_name: str, *, enable: bool) -> None:
        if object_name not in self._world_cuboids:
            raise ValueError(f"unknown world object {object_name!r}")
        self._planner.scene_collision_checker.enable_obstacle(
            object_name, enable=enable, env_idx=0
        )
        self._planner.reset_seed()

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
        # Use inscribed octant spheres (with 1 mm clearance) so a grasped
        # cuboid resting on a support surface does not bulge into it at lift
        # start.
        radius = max(1.0e-3, 0.25 * min(float(value) for value in dims) - 1.0e-3)
        spheres = torch.cat(
            [centers, device_cfg.to_device([[radius]]).repeat(8, 1)], dim=-1
        )
        payload_link = payload_links[finger_tcp]
        self._planner.attachment_manager.update(
            spheres, self.make_joint_state(positions), link_name=payload_link
        )
        self.update_world_object_pose(object_name, pose_wxyz)
        self.enable_world_object(object_name, enable=False)
        self._planner.reset_seed()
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
        self._planner.reset_seed()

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

    def _make_waypoint_goal(
        self,
        start_positions: Sequence[float],
        active_tool: str,
        waypoints_wxyz: Sequence[Sequence[float]],
        *,
        hold_inactive_arm: bool = False,
    ):
        """Track only the active TCP unless an inactive TCP hold is requested."""
        if active_tool not in self.tool_frames:
            raise ValueError(f"unknown tool frame: {active_tool!r}")
        tracked_frames = list(self.tool_frames) if hold_inactive_arm else [active_tool]
        start_poses = self.compute_tool_poses(start_positions)
        position_rows, quaternion_rows = waypoint_target_rows(
            tracked_frames,
            start_poses,
            active_tool,
            waypoints_wxyz,
        )

        from curobo.types import GoalToolPose

        device_cfg = self._planner.default_joint_state.device_cfg
        position = device_cfg.to_device([position_rows])
        quaternion = device_cfg.to_device([quaternion_rows])
        return GoalToolPose(tracked_frames, position, quaternion)

    def _make_grasp_goal(
        self,
        start_positions: Sequence[float],
        active_tool: str,
        candidates_wxyz: Sequence[Sequence[float]],
    ):
        """Build ``[1, 1, links, candidates, xyz/wxyz]`` grasp targets."""
        start_poses = self.compute_tool_poses(start_positions)
        positions, quaternions = grasp_candidate_rows(
            self.tool_frames,
            start_poses,
            active_tool,
            candidates_wxyz,
        )
        from curobo.types import GoalToolPose

        device_cfg = self._planner.default_joint_state.device_cfg
        position = device_cfg.to_device([[positions]])
        quaternion = device_cfg.to_device([[quaternions]])
        return GoalToolPose(self.tool_frames, position, quaternion)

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
        position_tolerance: float | None = None,
        orientation_tolerance: float | None = None,
    ):
        """
        Plan to explicit targets for every configured tool frame.

        Each target is ``[x, y, z, qw, qx, qy, qz]``. Prefers posture-seeded
        nearby dual-arm IK + C-space connection before falling back to
        unseeded ``MotionPlanner.plan_pose`` to avoid waist twists and large
        arm flips.
        """
        goal = self._make_pose_goal(targets_wxyz)
        start_state = self.make_joint_state(start_positions)
        if hasattr(self._planner, "ik_solver") and hasattr(
            self._planner, "plan_cspace"
        ):
            solutions = self._solve_dual_arm_seeded_ik(
                start_positions,
                goal,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
            )
            if solutions is not None:
                from curobo.types import JointState

                goal_state = JointState.from_position(
                    solutions[0].unsqueeze(0), joint_names=self.joint_names
                )
                cspace_result = self._planner.plan_cspace(
                    goal_state,
                    start_state,
                    max_attempts=max_attempts,
                    enable_graph_attempt=enable_graph_attempt,
                    finetune_attempts=finetune_attempts,
                )
                if self.succeeded(cspace_result):
                    return cspace_result
        return self._planner.plan_pose(
            goal,
            start_state,
            max_attempts=max_attempts,
            enable_graph_attempt=enable_graph_attempt,
            finetune_attempts=finetune_attempts,
            outer_iterations=outer_iterations,
        )

    def _dual_arm_posture_weights_tensor(self, template: Any) -> Any:
        """Build per-joint posture weights with both arms active and body/head penalized."""
        weights = [1.0] * len(self.joint_names)
        try:
            groups = joint_groups_for_active_tool(
                self.joint_names, self.tool_frames[0]
            )
        except (ValueError, IndexError):
            return template.new_tensor(weights)
        for index in groups.body:
            weights[index] = 5.0
        for index in groups.head:
            weights[index] = 10.0
        return template.new_tensor(weights)

    def _solve_dual_arm_seeded_ik(
        self,
        start_positions: Sequence[float],
        goal: Any,
        *,
        position_tolerance: float | None = None,
        orientation_tolerance: float | None = None,
    ) -> Any:
        """Return valid dual-arm IK solutions sorted by posture-weighted distance from start."""
        import torch
        from curobo.types import JointState

        pos_tol = (
            self._position_tolerance
            if position_tolerance is None
            else float(position_tolerance)
        )
        rot_tol = (
            self._orientation_tolerance
            if orientation_tolerance is None
            else float(orientation_tolerance)
        )
        start_state = self.make_joint_state(start_positions)
        start = start_state.position.reshape(-1)
        limits = self._planner.kinematics.get_joint_limits().position
        lower = limits[0].to(device=start.device, dtype=start.dtype)
        upper = limits[1].to(device=start.device, dtype=start.dtype)
        num_seeds = self.num_ik_seeds
        generator = torch.Generator(device=start.device)
        generator.manual_seed(123)

        try:
            groups = joint_groups_for_active_tool(
                self.joint_names, self.tool_frames[0]
            )
            arm_indices = list(groups.active_arm) + list(groups.inactive_arm)
            body_indices = list(groups.body)
            head_indices = list(groups.head)
        except (ValueError, IndexError):
            arm_indices = list(range(len(self.joint_names)))
            body_indices = []
            head_indices = []

        seeds = lower + torch.rand(
            (num_seeds, len(self.joint_names)),
            device=start.device,
            dtype=start.dtype,
            generator=generator,
        ) * (upper - lower)
        seeds[0] = start
        if head_indices:
            seeds[:, head_indices] = start[head_indices]

        tight_end = min(num_seeds, max(1, num_seeds // 4))
        local_end = min(num_seeds, max(tight_end, num_seeds // 2))
        if local_end > 1:
            noise = torch.randn(
                (local_end - 1, len(self.joint_names)),
                device=start.device,
                dtype=start.dtype,
                generator=generator,
            )
            if tight_end > 1:
                tight_scale = torch.zeros_like(start)
                for idx in arm_indices:
                    tight_scale[idx] = 0.10
                for idx in body_indices:
                    tight_scale[idx] = 0.04
                seeds[1:tight_end] = torch.clamp(
                    start.unsqueeze(0) + noise[: tight_end - 1] * tight_scale.unsqueeze(0),
                    lower,
                    upper,
                )
            if local_end > tight_end:
                med_scale = torch.zeros_like(start)
                for idx in arm_indices:
                    med_scale[idx] = 0.30
                for idx in body_indices:
                    med_scale[idx] = 0.12
                seeds[tight_end:local_end] = torch.clamp(
                    start.unsqueeze(0)
                    + noise[tight_end - 1 : local_end - 1] * med_scale.unsqueeze(0),
                    lower,
                    upper,
                )

        ik_result = self._planner.ik_solver.solve_pose(
            goal,
            current_state=start_state,
            seed_config=seeds.unsqueeze(0),
            return_seeds=num_seeds,
        )
        if ik_result is None or not bool(ik_result.success.any().item()):
            return None
        success = ik_result.success[0]
        solutions = ik_result.solution[0]
        candidate_state = JointState.from_position(
            solutions, joint_names=self.joint_names
        )
        candidate_kin = self._planner.compute_kinematics(candidate_state)
        if candidate_kin.tool_poses is None:
            return None

        valid = success.clone()
        for frame in goal.tool_frames:
            actual = candidate_kin.tool_poses.get_link_pose(frame)
            target = goal.get_link_pose(frame)
            pos_err = torch.linalg.norm(
                actual.position.reshape(-1, 3)
                - target.position.reshape(-1, 3)[0].unsqueeze(0),
                dim=-1,
            )
            q_dot = torch.sum(
                actual.quaternion.reshape(-1, 4)
                * target.quaternion.reshape(-1, 4)[0].unsqueeze(0),
                dim=-1,
            )
            rot_err = 2.0 * torch.acos(torch.clamp(torch.abs(q_dot), 0.0, 1.0))
            valid = torch.logical_and(valid, pos_err <= pos_tol)
            valid = torch.logical_and(valid, rot_err <= rot_tol)

        if not bool(valid.any().item()):
            return None
        weights = self._dual_arm_posture_weights_tensor(start)
        delta = solutions - start.unsqueeze(0)
        scores = torch.sum(weights.unsqueeze(0) * delta.square(), dim=1)
        scores[~valid] = torch.inf
        order = torch.argsort(scores)
        valid_count = int(torch.count_nonzero(valid).item())
        return solutions[order[:valid_count]]

    def _posture_weights_tensor(self, active_tool: str, template: Any) -> Any:
        """Build per-joint posture weights favoring active-arm motion."""
        groups = joint_groups_for_active_tool(self.joint_names, active_tool)
        weights = [1.0] * len(self.joint_names)
        for index in groups.inactive_arm:
            weights[index] = float(getattr(self, "_free_arm_motion_weight", 10.0))
        for index in groups.body:
            weights[index] = 5.0
        for index in groups.head:
            weights[index] = 10.0
        return template.new_tensor(weights)

    def _solve_posture_seeded_ik(
        self,
        start_positions: Sequence[float],
        goal: Any,
        active_tool: str,
        *,
        hold_inactive_arm: bool,
        local_only: bool,
        position_tolerance: float | None = None,
        orientation_tolerance: float | None = None,
    ) -> Any:
        """Return valid IK solutions sorted by posture-weighted distance from start."""
        import torch
        from curobo.types import JointState

        pos_tol = (
            self._position_tolerance
            if position_tolerance is None
            else float(position_tolerance)
        )
        rot_tol = (
            self._orientation_tolerance
            if orientation_tolerance is None
            else float(orientation_tolerance)
        )
        groups = joint_groups_for_active_tool(self.joint_names, active_tool)
        start_state = self.make_joint_state(start_positions)
        start = start_state.position.reshape(-1)
        limits = self._planner.kinematics.get_joint_limits().position
        lower = limits[0].to(device=start.device, dtype=start.dtype)
        upper = limits[1].to(device=start.device, dtype=start.dtype)
        num_seeds = self.num_ik_seeds
        generator = torch.Generator(device=start.device)
        generator.manual_seed(123)

        if local_only:
            noise = torch.randn(
                (num_seeds, len(self.joint_names)),
                device=start.device,
                dtype=start.dtype,
                generator=generator,
            )
            scale = torch.zeros_like(start)
            half = max(1, num_seeds // 2)
            seeds = start.unsqueeze(0).repeat(num_seeds, 1)
            for idx in groups.active_arm:
                scale[idx] = 0.08
            for idx in groups.body:
                scale[idx] = 0.03
            seeds[1:half] = torch.clamp(
                start.unsqueeze(0) + noise[1:half] * scale.unsqueeze(0), lower, upper
            )
            for idx in groups.active_arm:
                scale[idx] = 0.25
            for idx in groups.body:
                scale[idx] = 0.08
            seeds[half:] = torch.clamp(
                start.unsqueeze(0) + noise[half:] * scale.unsqueeze(0), lower, upper
            )
            seeds[0] = start
        else:
            seeds = lower + torch.rand(
                (num_seeds, len(self.joint_names)),
                device=start.device,
                dtype=start.dtype,
                generator=generator,
            ) * (upper - lower)
            seeds[0] = start
            # Keep inactive arm and head anchored near start on most seeds,
            # leaving a small tail free if obstacle avoidance requires movement.
            pin_end = max(1, num_seeds - 4)
            seeds[:pin_end, list(groups.inactive_arm)] = start[list(groups.inactive_arm)]
            seeds[:, list(groups.head)] = start[list(groups.head)]
            # Also seed a local neighborhood around start for natural branch selection.
            local_end = min(pin_end, 8)
            if local_end > 1:
                noise = torch.randn(
                    (local_end - 1, len(self.joint_names)),
                    device=start.device,
                    dtype=start.dtype,
                    generator=generator,
                )
                scale = torch.zeros_like(start)
                for idx in groups.active_arm:
                    scale[idx] = 0.30
                for idx in groups.body:
                    scale[idx] = 0.10
                seeds[1:local_end] = torch.clamp(
                    start.unsqueeze(0) + noise * scale.unsqueeze(0), lower, upper
                )

        ik_result = self._planner.ik_solver.solve_pose(
            goal,
            current_state=start_state,
            seed_config=seeds.unsqueeze(0),
            return_seeds=num_seeds,
        )
        if ik_result is None or not bool(ik_result.success.any().item()):
            return None
        success = ik_result.success[0]
        solutions = ik_result.solution[0]
        candidate_state = JointState.from_position(
            solutions, joint_names=self.joint_names
        )
        candidate_kin = self._planner.compute_kinematics(candidate_state)
        if candidate_kin.tool_poses is None:
            return None

        check_frames = (
            list(goal.tool_frames)
            if hold_inactive_arm
            else [active_tool]
        )
        valid = success.clone()
        for frame in check_frames:
            actual = candidate_kin.tool_poses.get_link_pose(frame)
            target = goal.get_link_pose(frame)
            pos_err = torch.linalg.norm(
                actual.position.reshape(-1, 3) - target.position.reshape(-1, 3)[0].unsqueeze(0),
                dim=-1,
            )
            q_dot = torch.sum(
                actual.quaternion.reshape(-1, 4) * target.quaternion.reshape(-1, 4)[0].unsqueeze(0),
                dim=-1,
            )
            rot_err = 2.0 * torch.acos(torch.clamp(torch.abs(q_dot), 0.0, 1.0))
            valid = torch.logical_and(valid, pos_err <= pos_tol)
            valid = torch.logical_and(valid, rot_err <= rot_tol)

        if not bool(valid.any().item()):
            return None
        weights = self._posture_weights_tensor(active_tool, start)
        delta = solutions - start.unsqueeze(0)
        scores = torch.sum(weights.unsqueeze(0) * delta.square(), dim=1)
        scores[~valid] = torch.inf
        order = torch.argsort(scores)
        valid_count = int(torch.count_nonzero(valid).item())
        return solutions[order[:valid_count]]

    def _plan_local_pose_waypoints(
        self,
        start_positions: Sequence[float],
        active_tool: str,
        goal: Any,
        *,
        path_tolerance: tuple[float, float],
        final_tolerance: tuple[float, float],
        finetune_attempts: int,
        track_orientation: bool,
        outer_iterations: int,
        hold_inactive_arm: bool,
    ) -> Any:
        """Try local-branch Cartesian TrajOpt first to prevent elbow/waist flips."""
        import torch
        from curobo._src.motion.motion_planner import (
            _fit_linear_seed_trajectories,
            _initial_iteration_budget,
            _prepare_waypoint_problem,
        )
        from curobo.types import GoalToolPose

        start_state = self.make_joint_state(start_positions)
        state, reference = _prepare_waypoint_problem(self._planner, goal, start_state)
        terminal = GoalToolPose(
            reference.tool_frames,
            reference.position[:, -1:].contiguous(),
            reference.quaternion[:, -1:].contiguous(),
        )
        local_solutions = self._solve_posture_seeded_ik(
            start_positions,
            terminal,
            active_tool,
            hold_inactive_arm=hold_inactive_arm,
            local_only=True,
            position_tolerance=final_tolerance[0],
            orientation_tolerance=(
                final_tolerance[1] if track_orientation else math.pi
            ),
        )
        if local_solutions is None:
            return None

        solver = self._planner.trajopt_solver
        num_seeds = int(solver.config.num_seeds)
        if local_solutions.shape[0] >= num_seeds:
            chosen = local_solutions[:num_seeds]
        else:
            pad = local_solutions[:1].repeat(num_seeds - local_solutions.shape[0], 1)
            chosen = torch.cat([local_solutions, pad], dim=0)
        seed_config = chosen.unsqueeze(0)
        seed = _fit_linear_seed_trajectories(
            state,
            seed_config,
            solver.action_horizon,
            getattr(self._planner, "graph_seed_fitter", None),
        )
        initial_iters = _initial_iteration_budget(solver, outer_iterations)
        result = solver.solve_pose(
            reference,
            state,
            seed_config=seed_config,
            seed_traj=seed,
            use_implicit_goal=True,
            finetune_attempts=finetune_attempts,
            initial_iters=initial_iters,
            track_intermediate=True,
            path_tolerance=path_tolerance,
            final_tolerance=final_tolerance,
            track_orientation=track_orientation,
        )
        if result is None or not self.succeeded(result):
            return None
        result.waypoint_indices = torch.tensor(
            solver.spline_layout.waypoint_indices(goal.horizon),
            device=state.position.device,
            dtype=torch.long,
        )
        result.debug_info["trajectory_source"] = "waypoints"
        result.trajectory_source = "waypoints"
        return result

    def _prefer_nearby_plan(self, solve, start_positions, active_tool, hold):
        """Soft-rank successful full-body paths, never reject necessary arm travel."""
        if hold or self._free_arm_plan_trials == 1:
            return solve()
        groups = joint_groups_for_active_tool(self.joint_names, active_tool)
        best, best_score, last = None, float("inf"), None
        for _ in range(self._free_arm_plan_trials):
            last = solve()
            if not self.succeeded(last):
                continue
            path = last.get_interpolated_plan()
            names = list(path.joint_names)
            q = path.position.reshape(-1, len(names))
            score = 0.0
            for index, name in enumerate(self.joint_names):
                delta = q[:, names.index(name)] - start_positions[index]
                if index in groups.inactive_arm:
                    weight = self._free_arm_motion_weight
                elif index in groups.body:
                    weight = 5.0
                elif index in groups.head:
                    weight = 10.0
                else:
                    weight = 1.0
                score += weight * float((delta * delta).mean().item())
            if score < best_score:
                best, best_score = last.clone(), score
        return best if best is not None else last

    def plan_pose_waypoints(
        self,
        start_positions: Sequence[float],
        active_tool: str,
        waypoints_wxyz: Sequence[Sequence[float]],
        *,
        path_tolerance: tuple[float, float],
        final_tolerance: tuple[float, float],
        max_attempts: int = 5,
        finetune_attempts: int = 1,
        track_orientation: bool = True,
        outer_iterations: int = 4,
        hold_inactive_arm: bool = False,
    ):
        """Plan waypoints with local-branch preference and full-body collision checks."""
        goal = self._make_waypoint_goal(
            start_positions, active_tool, waypoints_wxyz,
            hold_inactive_arm=hold_inactive_arm,
        )
        if (
            hasattr(self._planner, "trajopt_solver")
            and hasattr(self._planner, "ik_solver")
        ):
            local_result = self._plan_local_pose_waypoints(
                start_positions,
                active_tool,
                goal,
                path_tolerance=path_tolerance,
                final_tolerance=final_tolerance,
                finetune_attempts=finetune_attempts,
                track_orientation=track_orientation,
                outer_iterations=outer_iterations,
                hold_inactive_arm=hold_inactive_arm,
            )
            if local_result is not None and self.succeeded(local_result):
                return local_result
        return self._prefer_nearby_plan(lambda: self._planner.plan_pose_waypoints(
            goal,
            self.make_joint_state(start_positions),
            path_tolerance=path_tolerance,
            final_tolerance=final_tolerance,
            max_attempts=max_attempts,
            finetune_attempts=finetune_attempts,
            track_orientation=track_orientation,
            outer_iterations=outer_iterations,
        ), start_positions, active_tool, hold_inactive_arm)

    def _plan_grasp_approach(
        self, start_positions, active_tool, candidates, axis, offset, in_tool_frame,
        hold_inactive_arm,
    ):
        """Use posture-seeded IK + C-space connection; offset only the active TCP."""
        import torch
        from curobo.motion_planner import GraspPlanResult
        from curobo.types import Pose

        state = self.make_joint_state(start_positions)
        result = GraspPlanResult()
        for field in ("success", "approach_success", "grasp_success", "lift_success"):
            setattr(result, field, torch.tensor([False], device=state.device))
        goal = self._make_grasp_goal(start_positions, active_tool, candidates)
        ik = self._planner.ik_solver.solve_goalset(goal, current_state=state, return_seeds=1)
        result.goalset_result = ik.clone()
        if not self.succeeded(ik):
            result.status = "No collision-free grasp IK candidate was reachable."
            return result
        result.goalset_index = ik.goalset_index.clone()
        selected = int(result.goalset_index.reshape(-1)[0].item())
        device = self._planner.default_joint_state.device_cfg
        delta = [0.0, 0.0, 0.0]
        delta["xyz".index(axis)] = offset
        transform = Pose.from_list(delta + [1, 0, 0, 0], device_cfg=device)
        pose = Pose.from_list(list(candidates[selected]), device_cfg=device)
        approach = pose.multiply(transform) if in_tool_frame else transform.multiply(pose)
        targets = self.compute_tool_poses(start_positions)
        targets[active_tool] = (
            approach.position.reshape(-1).tolist() + approach.quaternion.reshape(-1).tolist()
        )
        planned = None
        if not hold_inactive_arm:
            from curobo.types import JointState

            approach_goal = self._make_pose_goal(targets)
            ik_solutions = self._solve_posture_seeded_ik(
                start_positions,
                approach_goal,
                active_tool,
                hold_inactive_arm=False,
                local_only=False,
            )
            if ik_solutions is not None:
                goal_state = JointState.from_position(
                    ik_solutions[0].unsqueeze(0), joint_names=self.joint_names
                )
                planned = self._planner.plan_cspace(
                    goal_state, state, max_attempts=5
                )
        if planned is None or not self.succeeded(planned):
            planned = self._prefer_nearby_plan(
                lambda: self.plan_pose(start_positions, targets),
                start_positions, active_tool, hold_inactive_arm,
            )
        result._approach_attempted = True
        if not self.succeeded(planned):
            result.status = "Collision-checked approach planning failed."
            return result
        result.approach_success = planned.success.clone()
        result.approach_trajectory = planned.js_solution.clone()
        result.approach_trajectory_dt = result.approach_trajectory.dt
        result.approach_interpolated_trajectory = planned.interpolated_trajectory.clone()
        result.approach_interpolated_last_tstep = planned.interpolated_last_tstep.clone()
        if planned.spline_trajectory is not None:
            result.approach_spline = planned.get_trajectory().clone()
        return result

    def plan_grasp(
        self,
        start_positions: Sequence[float],
        active_tool: str,
        candidates_wxyz: Sequence[Sequence[float]],
        *,
        approach_axis: str,
        approach_offset_m: float,
        approach_in_tool_frame: bool,
        path_tolerance: tuple[float, float],
        disable_collision_links: Sequence[str],
        hold_inactive_arm: bool = False,
    ):
        """Select/approach via public IK and pose APIs, then preview Cartesian insertion.

        Insertion starts from the approach end; optional hold targets use that
        state's FK. Gripper control and attached-object lift remain task-level.
        """
        groups = joint_groups_for_active_tool(self.joint_names, active_tool)
        # Compatibility argument only: never disable whole finger collision links.
        self._set_tool_pose_tracking(groups.inactive_tool, enabled=hold_inactive_arm)
        try:
            result = self._plan_grasp_approach(
                start_positions, active_tool, candidates_wxyz,
                approach_axis, approach_offset_m, approach_in_tool_frame,
                hold_inactive_arm,
            )
        finally:
            self._set_tool_pose_tracking(groups.inactive_tool, enabled=True)
        if result is None or not bool(result.approach_success.any().item()):
            return result

        # The approach already succeeded; insertion must succeed too.
        result.success[:] = False
        result.grasp_success[:] = False
        approach_end = self._approach_end_positions(result)
        selected = int(result.goalset_index.reshape(-1)[0].item())
        trajopt_cfg = self._planner.trajopt_solver.config
        final_tolerance = (
            float(getattr(trajopt_cfg, "position_tolerance", self._position_tolerance)),
            float(
                getattr(trajopt_cfg, "orientation_tolerance", self._orientation_tolerance)
            ),
        )
        insertion = self.plan_pose_waypoints(
            approach_end,
            active_tool,
            [list(candidates_wxyz[selected])],
            path_tolerance=path_tolerance,
            final_tolerance=final_tolerance,
            max_attempts=5,
            finetune_attempts=0,
            track_orientation=True,
            outer_iterations=4,
            hold_inactive_arm=hold_inactive_arm,
        )
        result._grasp_attempted = True
        if insertion is None or not bool(insertion.success.any().item()):
            result.status = "Planning to grasp pose failed."
            return result
        result.grasp_trajectory = insertion.js_solution.clone()
        result.grasp_trajectory_dt = result.grasp_trajectory.dt
        result.grasp_interpolated_trajectory = (
            insertion.interpolated_trajectory.clone()
        )
        result.grasp_interpolated_last_tstep = (
            insertion.interpolated_last_tstep.clone()
        )
        result.grasp_success = insertion.success.clone()
        if insertion.spline_trajectory is not None:
            result.grasp_spline = insertion.get_trajectory().clone()
        result.success = insertion.success.clone()
        result.status = "Planning to grasp pose succeeded."
        return result

    def _approach_end_positions(self, result: Any) -> list[float]:
        """Return the approach endpoint in planner active-joint order."""
        trajectory = result.get_approach_interpolated_plan()
        names = list(trajectory.joint_names)
        last = trajectory.position.reshape(-1, len(names))[-1].detach().cpu().tolist()
        return [last[names.index(name)] for name in self.joint_names]

    @staticmethod
    def grasp_phase_plans(result: Any) -> tuple[Any, Any]:
        """Return trimmed approach and insertion trajectories."""
        if result is None:
            raise ValueError("grasp planning result is None")
        return (
            result.get_approach_interpolated_plan(),
            result.get_grasp_interpolated_plan(),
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
