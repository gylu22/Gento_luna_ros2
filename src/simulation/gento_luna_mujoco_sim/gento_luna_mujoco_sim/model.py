"""MuJoCo model bindings independent of ROS communication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class JointBinding:
    """Indices needed to read one scalar MuJoCo joint."""

    name: str
    joint_id: int
    qpos_address: int
    dof_address: int
    actuator_id: int | None


def resolve_joint_bindings(mujoco: Any, model: Any) -> tuple[JointBinding, ...]:
    """Resolve every named hinge/slide joint and its optional actuator."""
    actuators: dict[int, int] = {}
    for actuator_id in range(int(model.nu)):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if joint_id < 0:
            continue
        if joint_id in actuators:
            raise RuntimeError(f"MuJoCo joint {joint_id} has multiple actuators")
        actuators[joint_id] = actuator_id

    scalar_types = {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }
    result: list[JointBinding] = []
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) not in scalar_types:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if not name:
            raise RuntimeError(f"MuJoCo scalar joint {joint_id} is unnamed")
        result.append(
            JointBinding(
                name=str(name),
                joint_id=joint_id,
                qpos_address=int(model.jnt_qposadr[joint_id]),
                dof_address=int(model.jnt_dofadr[joint_id]),
                actuator_id=actuators.get(joint_id),
            )
        )
    if not result:
        raise RuntimeError("MuJoCo model contains no named scalar joints")
    return tuple(result)


def set_position_targets(
    model: Any,
    data: Any,
    bindings_by_name: dict[str, JointBinding],
    names: list[str],
    positions: list[float],
    velocities: list[float] | None = None,
) -> list[str]:
    """Set finite, range-clamped position targets and optional velocity PD targets.

    For MuJoCo ``<position>`` actuators (``mjBIAS_AFFINE`` with ``gainprm[0]=kp``,
    ``biasprm[1]=-kp``, ``biasprm[2]=-kv``), setting ``biasprm[0] = kv * qd_des``
    yields exact ``kp * (q_des - q) + kv * (qd_des - qd)`` PD torque while
    preserving ``implicitfast`` implicit damping stability and ``forcerange``.
    """
    if len(names) != len(positions):
        raise ValueError("joint command name and position lengths differ")
    if velocities is not None and len(velocities) != len(names):
        raise ValueError("joint command name and velocity lengths differ")
    if len(set(names)) != len(names):
        raise ValueError("joint command contains duplicate names")
    unknown: list[str] = []
    velocity_iter = (
        velocities if velocities is not None else [0.0] * len(names)
    )
    for name, raw_position, raw_velocity in zip(names, positions, velocity_iter):
        binding = bindings_by_name.get(name)
        if binding is None or binding.actuator_id is None:
            unknown.append(name)
            continue
        position = float(raw_position)
        if not np.isfinite(position):
            raise ValueError(f"joint command for {name!r} is not finite")
        velocity = float(raw_velocity)
        if not np.isfinite(velocity):
            raise ValueError(f"joint velocity command for {name!r} is not finite")
        actuator_id = binding.actuator_id
        if bool(model.actuator_ctrllimited[actuator_id]):
            lower, upper = model.actuator_ctrlrange[actuator_id]
            position = float(np.clip(position, lower, upper))
        data.ctrl[actuator_id] = position
        kv = max(0.0, float(-model.actuator_biasprm[actuator_id, 2]))
        model.actuator_biasprm[actuator_id, 0] = kv * velocity
    return unknown


def apply_initial_joint_positions(
    model: Any,
    data: Any,
    bindings_by_name: dict[str, JointBinding],
    names: list[str],
    positions: list[float],
) -> None:
    """Apply finite, range-checked initial joint positions to ``data.qpos``."""
    if len(names) != len(positions):
        raise ValueError("initial_joint_names and initial_joint_positions lengths differ")
    if len(set(names)) != len(names):
        raise ValueError("initial_joint_names contains duplicate names")
    for name, raw_position in zip(names, positions):
        binding = bindings_by_name.get(name)
        if binding is None:
            raise ValueError(f"unknown initial joint {name!r}")
        position = float(raw_position)
        if not np.isfinite(position):
            raise ValueError(f"initial position for {name!r} is not finite")
        if bool(model.jnt_limited[binding.joint_id]):
            lower, upper = model.jnt_range[binding.joint_id]
            if position < float(lower) - 1.0e-6 or position > float(upper) + 1.0e-6:
                raise ValueError(
                    f"initial position for {name!r}={position:.6f} outside "
                    f"[{float(lower):.6f}, {float(upper):.6f}]"
                )
            position = float(np.clip(position, lower, upper))
        data.qpos[binding.qpos_address] = position
        data.qvel[binding.dof_address] = 0.0
