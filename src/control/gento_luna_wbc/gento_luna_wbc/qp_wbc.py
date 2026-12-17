"""22-DOF fixed-base acceleration-level QP whole-body controller using OSQP."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
import osqp
from scipy import sparse

from .pinocchio_model import DynamicsSnapshot


@dataclass(frozen=True)
class WbcConfig:
    """Tunable parameters for the acceleration-level QP-WBC."""

    dt_sec: float = 0.01
    track_kp: float = 60.0
    track_kd: float = 16.0
    weight_track: float = 100.0
    weight_jerk: float = 2.0
    weight_body: float = 15.0
    weight_head: float = 20.0
    max_joint_acc_radps2: float = 12.0
    position_horizon_sec: float = 0.15
    torque_margin_ratio: float = 0.15
    enable_com_constraint: bool = True
    com_support_bounds_m: tuple[float, float, float, float] = (
        -0.23,
        0.23,
        -0.205,
        0.205,
    )
    com_margin_m: float = 0.015
    com_horizon_sec: float = 0.20
    com_slack_weight: float = 20000.0


@dataclass(frozen=True)
class WbcResult:
    """Output of one QP-WBC solve cycle."""

    qdd: np.ndarray  # (dof,)
    tau_ff: np.ndarray  # (dof,) = M(q) @ qdd + h(q, v)
    solved: bool
    status: str
    solve_time_ms: float
    com_xy: np.ndarray  # (2,)
    com_margin_m: float
    max_torque_ratio: float


class AccelerationQpWbc:
    """Solve 22-DOF acceleration-level inverse-dynamics QP with OSQP warm-start."""

    def __init__(
        self,
        joint_names: Sequence[str],
        q_min: Sequence[float],
        q_max: Sequence[float],
        v_max: Sequence[float],
        tau_max: Sequence[float],
        config: WbcConfig = WbcConfig(),
    ) -> None:
        self.joint_names = tuple(joint_names)
        self.dof = len(self.joint_names)
        self.config = config
        self._q_min = np.asarray(q_min, dtype=float)
        self._q_max = np.asarray(q_max, dtype=float)
        self._v_max = np.asarray(v_max, dtype=float)
        self._tau_max = np.asarray(tau_max, dtype=float)

        self._reg_weights = np.zeros(self.dof, dtype=float)
        for idx, name in enumerate(self.joint_names):
            if "Leg_" in name:
                self._reg_weights[idx] = float(config.weight_body)
            elif "Head_" in name:
                self._reg_weights[idx] = float(config.weight_head)

        self._qdd_prev = np.zeros(self.dof, dtype=float)
        self._last_primal: np.ndarray | None = None
        self._last_dual: np.ndarray | None = None
        self._solver: osqp.OSQP | None = None
        self._n_vars = self.dof + 2 if config.enable_com_constraint else self.dof
        self._p_diag = np.zeros(self._n_vars, dtype=float)
        self._p_diag[: self.dof] = 2.0 * (
            config.weight_track + config.weight_jerk + self._reg_weights
        )
        if config.enable_com_constraint:
            self._p_diag[self.dof :] = 2.0 * config.com_slack_weight
        self._a_indptr, self._a_indices, self._a_data, self._a_shape = (
            self._build_fixed_csc_template()
        )

    def _build_fixed_csc_template(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        """Precompute an invariant CSC sparsity pattern for OSQP in-place updates."""
        n = self.dof
        use_com = bool(self.config.enable_com_constraint)
        n_vars = self._n_vars
        n_rows = n_vars + n + (4 if use_com else 0)

        indptr = [0]
        indices: list[int] = []
        data: list[float] = []

        # Columns 0..n-1 (qdd)
        for col in range(n):
            # Block 1: I (row = col)
            indices.append(col)
            data.append(1.0)
            # Block 2: M[:, col] (rows n_vars .. n_vars + n - 1)
            for row in range(n):
                indices.append(n_vars + row)
                data.append(1.0 if row == col else 0.0)
            if use_com:
                # Block 3a (ub) & 3b (lb): j_scaled[:, col]
                for row in range(4):
                    indices.append(n_vars + n + row)
                    data.append(0.0)
            indptr.append(len(indices))

        # Columns n, n+1 (s_com) when CoM constraint is enabled
        if use_com:
            for k in range(2):
                indices.append(n + k)
                data.append(1.0)
                indices.append(n_vars + n + k)
                data.append(-1.0)
                indices.append(n_vars + n + 2 + k)
                data.append(1.0)
                indptr.append(len(indices))

        return (
            np.asarray(indptr, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(data, dtype=float),
            (n_rows, n_vars),
        )

    def _fill_a_data(
        self, mass_matrix: np.ndarray, j_scaled: np.ndarray | None
    ) -> np.ndarray:
        """Update preallocated CSC data buffer in-place without rebuilding sparse matrices."""
        n = self.dof
        use_com = bool(self.config.enable_com_constraint)
        stride = 1 + n + (4 if use_com else 0)
        buf = self._a_data
        for col in range(n):
            base = col * stride
            buf[base] = 1.0
            buf[base + 1 : base + 1 + n] = mass_matrix[:, col]
            if use_com and j_scaled is not None:
                buf[base + 1 + n : base + 3 + n] = j_scaled[:, col]
                buf[base + 3 + n : base + 5 + n] = j_scaled[:, col]
        return buf

    def reset(self) -> None:
        """Reset previous acceleration and OSQP warm-start buffers."""
        self._qdd_prev = np.zeros(self.dof, dtype=float)
        self._last_primal = None
        self._last_dual = None

    def _com_margin(self, com_xy: np.ndarray) -> float:
        xmin, xmax, ymin, ymax = self.config.com_support_bounds_m
        return float(
            min(
                com_xy[0] - xmin,
                xmax - com_xy[0],
                com_xy[1] - ymin,
                ymax - com_xy[1],
            )
        )

    def solve(
        self,
        q_meas: Sequence[float],
        v_meas: Sequence[float],
        q_ref: Sequence[float],
        v_ref: Sequence[float],
        a_ref: Sequence[float],
        dynamics: DynamicsSnapshot,
    ) -> WbcResult:
        """Compute optimal joint acceleration qdd* and feedforward torque tau_ff."""
        t0 = time.perf_counter()
        cfg = self.config
        n = self.dof
        q = np.asarray(q_meas, dtype=float)
        v = np.asarray(v_meas, dtype=float)
        qr = np.asarray(q_ref, dtype=float)
        vr = np.asarray(v_ref, dtype=float)
        ar = np.asarray(a_ref, dtype=float)

        # Desired joint acceleration combining CuRobo a_ref + virtual PD feedback.
        qdd_des = ar + cfg.track_kp * (qr - q) + cfg.track_kd * (vr - v)

        # Decision vector: [qdd (n), s_com (2)] when CoM constraint is enabled.
        use_com = bool(cfg.enable_com_constraint)
        n_vars = self._n_vars

        q_vec = np.zeros(n_vars, dtype=float)
        q_vec[:n] = -2.0 * (
            cfg.weight_track * qdd_des + cfg.weight_jerk * self._qdd_prev
        )

        # 1. Second-order joint position / velocity / acceleration box bounds.
        dt = max(1.0e-4, float(cfg.dt_sec))
        dt_pos = max(dt, float(cfg.position_horizon_sec))
        a_max = float(cfg.max_joint_acc_radps2)

        qdd_lb_vel = (-self._v_max - v) / dt
        qdd_ub_vel = (self._v_max - v) / dt
        qdd_lb_pos = 2.0 * (self._q_min - q - v * dt_pos) / (dt_pos * dt_pos)
        qdd_ub_pos = 2.0 * (self._q_max - q - v * dt_pos) / (dt_pos * dt_pos)

        qdd_lb = np.maximum(-a_max, np.maximum(qdd_lb_vel, qdd_lb_pos))
        qdd_ub = np.minimum(a_max, np.minimum(qdd_ub_vel, qdd_ub_pos))
        crossed = qdd_lb > qdd_ub
        if np.any(crossed):
            mid = 0.5 * (qdd_lb[crossed] + qdd_ub[crossed])
            qdd_lb[crossed] = np.clip(mid, -a_max, a_max)
            qdd_ub[crossed] = qdd_lb[crossed]

        # 2. Torque limits: tau_lb <= M @ qdd + h <= tau_ub.
        margin_scale = max(0.0, min(0.5, 1.0 - float(cfg.torque_margin_ratio)))
        tau_lim = self._tau_max * margin_scale
        h = dynamics.nonlinear_effects
        tau_rhs_lb = -tau_lim - h
        tau_rhs_ub = tau_lim - h
        too_high = tau_rhs_lb > 0.0
        if np.any(too_high):
            tau_rhs_lb[too_high] = np.minimum(0.0, -self._tau_max[too_high] - h[too_high])
        too_low = tau_rhs_ub < 0.0
        if np.any(too_low):
            tau_rhs_ub[too_low] = np.maximum(0.0, self._tau_max[too_low] - h[too_low])

        # 3. Assemble l, u and update fixed-pattern CSC matrix data in-place.
        j_scaled: np.ndarray | None = None
        if use_com:
            dt_c = max(dt, float(cfg.com_horizon_sec))
            half_dt2 = 0.5 * dt_c * dt_c
            c_pred = (
                dynamics.com_xy
                + dynamics.vcom_xy * dt_c
                + half_dt2 * dynamics.acom_drift_xy
            )
            xmin, xmax, ymin, ymax = cfg.com_support_bounds_m
            m_com = float(cfg.com_margin_m)
            c_min = np.array([xmin + m_com, ymin + m_com], dtype=float)
            c_max = np.array([xmax - m_com, ymax - m_com], dtype=float)
            j_scaled = half_dt2 * dynamics.j_com_xy
            l_vec = np.concatenate(
                [
                    qdd_lb,
                    np.zeros(2, dtype=float),
                    tau_rhs_lb,
                    np.full(2, -np.inf, dtype=float),
                    c_min - c_pred,
                ]
            )
            u_vec = np.concatenate(
                [
                    qdd_ub,
                    np.full(2, np.inf, dtype=float),
                    tau_rhs_ub,
                    c_max - c_pred,
                    np.full(2, np.inf, dtype=float),
                ]
            )
        else:
            l_vec = np.concatenate([qdd_lb, tau_rhs_lb])
            u_vec = np.concatenate([qdd_ub, tau_rhs_ub])

        a_data = self._fill_a_data(dynamics.mass_matrix, j_scaled)

        if self._solver is None:
            P = sparse.diags(self._p_diag, format="csc")
            A = sparse.csc_matrix(
                (a_data.copy(), self._a_indices, self._a_indptr),
                shape=self._a_shape,
            )
            solver = osqp.OSQP()
            solver.setup(
                P=P,
                q=q_vec,
                A=A,
                l=l_vec,
                u=u_vec,
                verbose=False,
                eps_abs=1.0e-4,
                eps_rel=1.0e-4,
                max_iter=250,
                polishing=False,
                warm_starting=True,
            )
            self._solver = solver
        else:
            self._solver.update(q=q_vec, Ax=a_data, l=l_vec, u=u_vec)
            if (
                self._last_primal is not None
                and self._last_primal.shape[0] == n_vars
                and self._last_dual is not None
                and self._last_dual.shape[0] == l_vec.shape[0]
            ):
                self._solver.warm_start(x=self._last_primal, y=self._last_dual)

        res = self._solver.solve(raise_error=False)
        status = str(res.info.status)
        solved = res.x is not None and res.info.status_val in (1, 2)

        if solved:
            qdd_opt = np.asarray(res.x[:n], dtype=float)
            self._last_primal = np.asarray(res.x, dtype=float)
            if res.y is not None:
                self._last_dual = np.asarray(res.y, dtype=float)
        else:
            qdd_opt = np.clip(qdd_des, qdd_lb, qdd_ub)
            self._last_primal = None
            self._last_dual = None

        self._qdd_prev = qdd_opt.copy()
        tau_ff = dynamics.mass_matrix @ qdd_opt + h
        tau_ff = np.clip(tau_ff, -self._tau_max, self._tau_max)
        max_ratio = float(np.max(np.abs(tau_ff) / np.maximum(self._tau_max, 1.0e-6)))
        solve_ms = (time.perf_counter() - t0) * 1000.0

        return WbcResult(
            qdd=qdd_opt,
            tau_ff=tau_ff,
            solved=solved,
            status=status,
            solve_time_ms=solve_ms,
            com_xy=dynamics.com_xy.copy(),
            com_margin_m=self._com_margin(dynamics.com_xy),
            max_torque_ratio=max_ratio,
        )
