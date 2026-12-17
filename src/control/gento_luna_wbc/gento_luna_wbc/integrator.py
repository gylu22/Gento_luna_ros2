"""Anti-windup second-order command integrator for MIT hybrid interfaces."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class AntiWindupIntegrator:
    """Integrate optimal joint accelerations into bounded (q_cmd, dq_cmd) targets."""

    def __init__(
        self,
        q_min: Sequence[float],
        q_max: Sequence[float],
        v_max: Sequence[float],
        *,
        max_pos_error_rad: float = 0.05,
        max_vel_error_radps: float = 0.50,
    ) -> None:
        self._q_min = np.asarray(q_min, dtype=float)
        self._q_max = np.asarray(q_max, dtype=float)
        self._v_max = np.asarray(v_max, dtype=float)
        self._max_pos_error = float(max_pos_error_rad)
        self._max_vel_error = float(max_vel_error_radps)
        self._q_cmd: np.ndarray | None = None
        self._v_cmd: np.ndarray | None = None

    def reset(
        self,
        q_meas: Sequence[float],
        v_meas: Sequence[float] | None = None,
    ) -> None:
        """Align the internal reference state to the measured robot state."""
        self._q_cmd = np.clip(
            np.asarray(q_meas, dtype=float), self._q_min, self._q_max
        )
        if v_meas is None:
            self._v_cmd = np.zeros_like(self._q_cmd)
        else:
            self._v_cmd = np.clip(
                np.asarray(v_meas, dtype=float), -self._v_max, self._v_max
            )

    def step(
        self,
        qdd: Sequence[float],
        dt: float,
        q_meas: Sequence[float],
        v_meas: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance (q_cmd, v_cmd) by dt and clamp relative to measured state."""
        q_m = np.asarray(q_meas, dtype=float)
        v_m = np.asarray(v_meas, dtype=float)
        if self._q_cmd is None or self._v_cmd is None:
            self.reset(q_m, v_m)
        assert self._q_cmd is not None and self._v_cmd is not None

        a = np.asarray(qdd, dtype=float)
        dt_f = max(1.0e-5, float(dt))

        q_next = self._q_cmd + self._v_cmd * dt_f + 0.5 * a * (dt_f * dt_f)
        v_next = self._v_cmd + a * dt_f

        # Anti-windup window around measured state + hard URDF joint limits.
        q_low = np.maximum(self._q_min, q_m - self._max_pos_error)
        q_high = np.minimum(self._q_max, q_m + self._max_pos_error)
        q_next = np.clip(q_next, q_low, q_high)

        v_low = np.maximum(-self._v_max, v_m - self._max_vel_error)
        v_high = np.minimum(self._v_max, v_m + self._max_vel_error)
        v_next = np.clip(v_next, v_low, v_high)

        self._q_cmd = q_next
        self._v_cmd = v_next
        return q_next.copy(), v_next.copy()
