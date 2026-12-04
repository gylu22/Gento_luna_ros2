"""Small public-API adapter around the installed CuRobo v2 package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import RobotContract, load_robot_contract, scene_config_or_none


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


class CuroboBackend:
    """Own one persistent MotionPlanner and hide CuRobo API changes from ROS."""

    def __init__(
        self,
        robot_config: str | Path,
        world_config: str | Path | None = None,
        options: PlannerOptions = PlannerOptions(),
    ) -> None:
        self.contract: RobotContract = load_robot_contract(robot_config)
        world_path = None if world_config is None else Path(world_config).resolve()

        # Keep imports local so config validation and ROS package discovery work
        # without initializing torch/CUDA.
        import torch
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CuRobo MotionPlanner cannot start")
        kwargs: dict[str, Any] = {
            "robot": self.contract.robot_data,
            "scene_model": scene_config_or_none(world_path),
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
        if set(targets_wxyz) != set(self.tool_frames):
            raise ValueError(
                "pose planning currently requires exactly all configured tool frames; "
                f"expected {self.tool_frames}, received {sorted(targets_wxyz)}"
            )
        from curobo.types import GoalToolPose, Pose

        device_cfg = self._planner.default_joint_state.device_cfg
        poses = {
            name: Pose.from_list(list(targets_wxyz[name]), device_cfg=device_cfg)
            for name in self.tool_frames
        }
        goal = GoalToolPose.from_poses(poses, ordered_tool_frames=self.tool_frames)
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
