"""Fixed-base Pinocchio dynamics and whole-body CoM wrapper for 22-DOF WBC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DynamicsSnapshot:
    """Instantaneous 22-DOF fixed-base dynamics and whole-body CoM state."""

    mass_matrix: np.ndarray  # (22, 22)
    nonlinear_effects: np.ndarray  # (22,)
    com_xy: np.ndarray  # (2,) in base_Link frame (includes base_Link mass)
    vcom_xy: np.ndarray  # (2,)
    j_com_xy: np.ndarray  # (2, 22)
    acom_drift_xy: np.ndarray  # (2,) = Jdot_com_xy @ v


class FixedBasePinocchioModel:
    """Compute M(q), h(q, qd), and whole-body CoM quantities for the 22 controlled joints."""

    def __init__(
        self,
        urdf_path: str | Path,
        controlled_joints: Sequence[str],
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
    ) -> None:
        resolved = Path(urdf_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"URDF for WBC does not exist: {resolved}")
        if not controlled_joints:
            raise ValueError("controlled_joints must not be empty")

        import pinocchio as pin

        self._pin = pin
        self._model = pin.buildModelFromUrdf(str(resolved))
        self._model.gravity.linear = np.asarray(gravity, dtype=float)
        self._data = self._model.createData()

        self.joint_names: tuple[str, ...] = tuple(str(name) for name in controlled_joints)
        self.dof: int = len(self.joint_names)

        q_idx: list[int] = []
        v_idx: list[int] = []
        q_min: list[float] = []
        q_max: list[float] = []
        v_max: list[float] = []
        tau_max: list[float] = []

        for name in self.joint_names:
            jid = int(self._model.getJointId(name))
            if jid <= 0 or jid >= int(self._model.njoints):
                raise ValueError(f"Controlled joint {name!r} not found in URDF {resolved}")
            joint = self._model.joints[jid]
            if int(joint.nq) != 1 or int(joint.nv) != 1:
                raise ValueError(
                    f"Controlled joint {name!r} is not 1-DOF (nq={joint.nq}, nv={joint.nv})"
                )
            iq = int(joint.idx_q)
            iv = int(joint.idx_v)
            q_idx.append(iq)
            v_idx.append(iv)
            q_min.append(float(self._model.lowerPositionLimit[iq]))
            q_max.append(float(self._model.upperPositionLimit[iq]))
            vel_lim = float(self._model.velocityLimit[iv])
            v_max.append(vel_lim if np.isfinite(vel_lim) and vel_lim > 0.0 else 3.14)
            eff_lim = float(self._model.effortLimit[iv])
            tau_max.append(eff_lim if np.isfinite(eff_lim) and eff_lim > 0.0 else 100.0)

        self._q_idx = np.asarray(q_idx, dtype=np.intp)
        self._v_idx = np.asarray(v_idx, dtype=np.intp)
        self.q_min = np.asarray(q_min, dtype=float)
        self.q_max = np.asarray(q_max, dtype=float)
        self.v_max = np.asarray(v_max, dtype=float)
        self.tau_max = np.asarray(tau_max, dtype=float)

        self._q_full = pin.neutral(self._model)
        self._v_full = np.zeros(self._model.nv, dtype=float)
        self._a_zero = np.zeros(self._model.nv, dtype=float)

        base_inertia = self._model.inertias[0]
        self._base_mass = float(base_inertia.mass)
        self._base_com = np.asarray(base_inertia.lever, dtype=float)

    def update(self, q_22: Sequence[float], v_22: Sequence[float]) -> DynamicsSnapshot:
        """Evaluate M(q), h(q, v), and whole-body CoM kinematics/drift at (q_22, v_22)."""
        self._q_full[self._q_idx] = np.asarray(q_22, dtype=float)
        self._v_full[self._v_idx] = np.asarray(v_22, dtype=float)

        # Mass matrix M(q) (symmetrized) and nonlinear effects h(q, v) = C(q, v)*v + g(q).
        m_full = self._pin.crba(self._model, self._data, self._q_full)
        m_full = np.triu(m_full) + np.triu(m_full, 1).T
        mass_22 = np.asarray(m_full[np.ix_(self._v_idx, self._v_idx)], dtype=float)

        h_full = self._pin.nonLinearEffects(
            self._model, self._data, self._q_full, self._v_full
        )
        h_22 = np.asarray(h_full[self._v_idx], dtype=float)

        # Whole-body CoM including fixed-root base_Link inertia (model.inertias[0]).
        self._pin.centerOfMass(
            self._model, self._data, self._q_full, self._v_full, self._a_zero
        )
        movable_mass = float(self._data.mass[0])
        total_mass = self._base_mass + movable_mass
        com_movable = np.asarray(self._data.com[0], dtype=float)
        vcom_movable = np.asarray(self._data.vcom[0], dtype=float)
        acom_drift_movable = np.asarray(self._data.acom[0], dtype=float)

        j_com_full = self._pin.jacobianCenterOfMass(
            self._model, self._data, self._q_full, False
        )
        j_com_movable_xy = np.asarray(j_com_full[:2, self._v_idx], dtype=float)

        if total_mass > 0.0:
            scale = movable_mass / total_mass
            com_total = (
                self._base_mass * self._base_com + movable_mass * com_movable
            ) / total_mass
            vcom_xy = scale * vcom_movable[:2]
            j_com_xy = scale * j_com_movable_xy
            acom_drift_xy = scale * acom_drift_movable[:2]
        else:
            com_total = com_movable
            vcom_xy = vcom_movable[:2]
            j_com_xy = j_com_movable_xy
            acom_drift_xy = acom_drift_movable[:2]

        return DynamicsSnapshot(
            mass_matrix=mass_22,
            nonlinear_effects=h_22,
            com_xy=np.asarray(com_total[:2], dtype=float),
            vcom_xy=np.asarray(vcom_xy, dtype=float),
            j_com_xy=j_com_xy,
            acom_drift_xy=np.asarray(acom_drift_xy, dtype=float),
        )
