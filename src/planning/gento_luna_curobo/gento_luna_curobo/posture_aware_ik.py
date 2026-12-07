"""Robot-specific policy data for posture-aware single-arm planning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


LEFT_TCP = "Arm_L_Finger_TCP"
RIGHT_TCP = "Arm_R_Finger_TCP"


@dataclass(frozen=True)
class PostureAwareOptions:
    """Tunable policy for selecting a single-arm IK endpoint."""

    candidate_count: int = 32
    inactive_arm_max_delta_rad: float = 0.35
    inactive_arm_distance_weight: float = 10.0
    body_distance_weight: float = 5.0
    head_distance_weight: float = 10.0
    enable_pose_fallback: bool = True
    random_seed: int = 123

    def validate(self) -> None:
        if self.candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        if self.random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        for name in (
            "inactive_arm_max_delta_rad",
            "inactive_arm_distance_weight",
            "body_distance_weight",
            "head_distance_weight",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class JointGroups:
    """Indices of the active arm and posture-preference joints."""

    active_arm: tuple[int, ...]
    inactive_arm: tuple[int, ...]
    body: tuple[int, ...]
    head: tuple[int, ...]
    inactive_tool: str


@dataclass(frozen=True)
class PostureAwareIkDiagnostics:
    """Scalar evidence from candidate generation and selection."""

    candidate_count: int
    solver_success_count: int
    pose_safe_count: int
    posture_safe_count: int
    minimum_position_error_m: float
    minimum_orientation_error_rad: float
    minimum_inactive_arm_max_delta_rad: float
    selected_candidate: int | None = None
    selected_score: float | None = None
    selected_inactive_arm_max_delta_rad: float | None = None
    selected_body_max_delta_rad: float | None = None
    selected_head_max_delta_rad: float | None = None
    ik_solve_time_sec: float = 0.0
    ik_total_time_sec: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.selected_candidate is not None

    def summary(self) -> str:
        selected = "none"
        if self.selected_candidate is not None:
            selected = (
                f"index={self.selected_candidate}, score={self.selected_score:.6f}, "
                f"inactive_arm_max_delta_rad="
                f"{self.selected_inactive_arm_max_delta_rad:.6f}, "
                f"body_max_delta_rad={self.selected_body_max_delta_rad:.6f}, "
                f"head_max_delta_rad={self.selected_head_max_delta_rad:.6f}"
            )
        return (
            f"candidates={self.candidate_count}, "
            f"solver_successes={self.solver_success_count}, "
            f"pose_safe={self.pose_safe_count}, "
            f"posture_safe={self.posture_safe_count}, "
            f"minimum_position_error_m={self.minimum_position_error_m:.6f}, "
            f"minimum_orientation_error_rad="
            f"{self.minimum_orientation_error_rad:.6f}, "
            f"minimum_inactive_arm_max_delta_rad="
            f"{self.minimum_inactive_arm_max_delta_rad:.6f}, "
            f"ik_solve_time_sec={self.ik_solve_time_sec:.6f}, "
            f"ik_total_time_sec={self.ik_total_time_sec:.6f}, selected={selected}"
        )


def _indices(joint_names: Sequence[str], required: Sequence[str], label: str) -> tuple[int, ...]:
    missing = [name for name in required if name not in joint_names]
    if missing:
        raise ValueError(f"{label} joints are missing from the planner: {missing}")
    return tuple(joint_names.index(name) for name in required)


def joint_groups_for_active_tool(
    joint_names: Sequence[str], active_tool: str
) -> JointGroups:
    """Return validated Gento Luna joint groups for one active Finger TCP."""
    if active_tool == LEFT_TCP:
        active_suffix, inactive_suffix, inactive_tool = "L", "R", RIGHT_TCP
    elif active_tool == RIGHT_TCP:
        active_suffix, inactive_suffix, inactive_tool = "R", "L", LEFT_TCP
    else:
        raise ValueError(f"unsupported active tool for single-arm planning: {active_tool}")

    active_arm_names = [f"Joint{index}_{active_suffix}" for index in range(1, 8)]
    inactive_arm_names = [f"Joint{index}_{inactive_suffix}" for index in range(1, 8)]
    body_names = [f"Gento_Luna_Leg_J{index}_Joint" for index in range(1, 7)]
    head_names = ["Head_J1_joint", "Head_J2_Joint"]
    names = list(joint_names)
    return JointGroups(
        active_arm=_indices(names, active_arm_names, "active arm"),
        inactive_arm=_indices(names, inactive_arm_names, "inactive arm"),
        body=_indices(names, body_names, "body"),
        head=_indices(names, head_names, "head"),
        inactive_tool=inactive_tool,
    )


def posture_distance_weights(
    base_weights: Sequence[float],
    groups: JointGroups,
    options: PostureAwareOptions,
) -> tuple[float, ...]:
    """Apply posture preferences to the robot configuration's base weights."""
    weights = [float(value) for value in base_weights]
    for index in groups.inactive_arm:
        weights[index] = options.inactive_arm_distance_weight
    for index in groups.body:
        weights[index] = options.body_distance_weight
    for index in groups.head:
        weights[index] = options.head_distance_weight
    return tuple(weights)
