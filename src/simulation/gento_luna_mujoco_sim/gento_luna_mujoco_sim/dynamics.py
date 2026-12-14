"""Pinocchio rigid-body dynamics helpers independent of ROS communication."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .model import JointBinding


class PinocchioDynamics:
    """Compute Coriolis, centrifugal, and gravity feedforward torques via Pinocchio."""

    def __init__(
        self,
        urdf_path: str | Path,
        bindings: Sequence[JointBinding],
        gravity: Sequence[float] | None = None,
    ) -> None:
        resolved = Path(urdf_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"URDF for Pinocchio dynamics does not exist: {resolved}")

        import pinocchio as pin

        self._pin = pin
        self._model = pin.buildModelFromUrdf(str(resolved))
        if gravity is not None:
            if len(gravity) != 3:
                raise ValueError("gravity must be a 3-element vector")
            self._model.gravity.linear = np.asarray(gravity, dtype=float)
        self._data = self._model.createData()
        self._q = pin.neutral(self._model)
        self._v = np.zeros(self._model.nv, dtype=float)

        mj_qpos_idx: list[int] = []
        mj_dof_idx: list[int] = []
        pin_q_idx: list[int] = []
        pin_v_idx: list[int] = []
        pin_v_by_name: dict[str, int] = {}

        for binding in bindings:
            joint_id = int(self._model.getJointId(binding.name))
            if joint_id <= 0 or joint_id >= int(self._model.njoints):
                raise ValueError(
                    f"MuJoCo joint {binding.name!r} not found in Pinocchio URDF {resolved}"
                )
            joint = self._model.joints[joint_id]
            if int(joint.nq) != 1 or int(joint.nv) != 1:
                raise ValueError(
                    f"Pinocchio joint {binding.name!r} is not 1-DOF "
                    f"(nq={joint.nq}, nv={joint.nv})"
                )
            mj_qpos_idx.append(binding.qpos_address)
            mj_dof_idx.append(binding.dof_address)
            pin_q_idx.append(int(joint.idx_q))
            pin_v_idx.append(int(joint.idx_v))
            pin_v_by_name[binding.name] = int(joint.idx_v)

        self._mj_qpos_idx = np.asarray(mj_qpos_idx, dtype=np.intp)
        self._mj_dof_idx = np.asarray(mj_dof_idx, dtype=np.intp)
        self._pin_q_idx = np.asarray(pin_q_idx, dtype=np.intp)
        self._pin_v_idx = np.asarray(pin_v_idx, dtype=np.intp)
        self._pin_v_by_name = pin_v_by_name

    def pinocchio_velocity_index(self, joint_name: str) -> int:
        """Return the Pinocchio velocity/torque vector index for a bound joint."""
        return self._pin_v_by_name[joint_name]

    def nonlinear_effects(
        self, mujoco_qpos: np.ndarray, mujoco_qvel: np.ndarray
    ) -> np.ndarray:
        """Return ``C(q, qd) * qd + g(q)`` in Pinocchio generalized-velocity order."""
        self._q[self._pin_q_idx] = mujoco_qpos[self._mj_qpos_idx]
        self._v[self._pin_v_idx] = mujoco_qvel[self._mj_dof_idx]
        return self._pin.nonLinearEffects(self._model, self._data, self._q, self._v)

    def center_of_mass(self, mujoco_qpos: np.ndarray) -> np.ndarray:
        """Return the whole-body 3D center of mass in ``base_Link`` coordinates.

        Pinocchio's ``centerOfMass`` on a fixed-base URDF excludes ``model.inertias[0]``
        (the root ``base_Link`` inertia fused into ``universe``). Combine it explicitly
        with the movable-body subtree so the returned CoM matches the full robot.
        """
        self._q[self._pin_q_idx] = mujoco_qpos[self._mj_qpos_idx]
        com_movable = np.asarray(
            self._pin.centerOfMass(self._model, self._data, self._q),
            dtype=float,
        )
        movable_mass = float(self._data.mass[0])
        base_inertia = self._model.inertias[0]
        base_mass = float(base_inertia.mass)
        total_mass = base_mass + movable_mass
        if total_mass <= 0.0:
            return com_movable
        base_com = np.asarray(base_inertia.lever, dtype=float)
        return (base_mass * base_com + movable_mass * com_movable) / total_mass
