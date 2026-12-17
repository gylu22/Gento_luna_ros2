"""Continuous (q, dq, ddq) trajectory interpolation for acceleration-level WBC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TrajectorySample:
    """One canonical joint-space trajectory waypoint."""

    time_sec: float
    positions: np.ndarray
    velocities: np.ndarray | None = None
    accelerations: np.ndarray | None = None


def interpolate_reference(
    samples: Sequence[TrajectorySample], elapsed_sec: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate (q_ref, dq_ref, ddq_ref) using cubic Hermite splines."""
    if not samples:
        raise ValueError("trajectory samples must not be empty")
    if elapsed_sec <= samples[0].time_sec or len(samples) == 1:
        p0 = samples[0].positions.copy()
        zeros = np.zeros_like(p0)
        return p0, zeros, zeros.copy()
    if elapsed_sec >= samples[-1].time_sec:
        pf = samples[-1].positions.copy()
        zeros = np.zeros_like(pf)
        return pf, zeros, zeros.copy()

    # Locate active segment [prev, nxt].
    lo = 0
    hi = len(samples) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if samples[mid].time_sec <= elapsed_sec:
            lo = mid
        else:
            hi = mid
    prev = samples[lo]
    nxt = samples[hi]
    dt = nxt.time_sec - prev.time_sec
    if dt <= 1.0e-9:
        p = nxt.positions.copy()
        v = nxt.velocities.copy() if nxt.velocities is not None else np.zeros_like(p)
        a = (
            nxt.accelerations.copy()
            if nxt.accelerations is not None
            else np.zeros_like(p)
        )
        return p, v, a

    s = float(np.clip((elapsed_sec - prev.time_sec) / dt, 0.0, 1.0))
    p0 = prev.positions
    p1 = nxt.positions

    if prev.velocities is not None and nxt.velocities is not None:
        v0 = prev.velocities
        v1 = nxt.velocities
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        q_ref = h00 * p0 + h10 * dt * v0 + h01 * p1 + h11 * dt * v1

        dh00 = 6.0 * s2 - 6.0 * s
        dh10 = 3.0 * s2 - 4.0 * s + 1.0
        dh01 = -6.0 * s2 + 6.0 * s
        dh11 = 3.0 * s2 - 2.0 * s
        dq_ref = (dh00 * p0 + dh01 * p1) / dt + dh10 * v0 + dh11 * v1

        if prev.accelerations is not None and nxt.accelerations is not None:
            ddq_ref = (1.0 - s) * prev.accelerations + s * nxt.accelerations
        else:
            ddh00 = 12.0 * s - 6.0
            ddh10 = 6.0 * s - 4.0
            ddh01 = -12.0 * s + 6.0
            ddh11 = 6.0 * s - 2.0
            ddq_ref = (
                (ddh00 * p0 + ddh01 * p1) / (dt * dt)
                + (ddh10 * v0 + ddh11 * v1) / dt
            )
        return q_ref, dq_ref, ddq_ref

    q_ref = (1.0 - s) * p0 + s * p1
    dq_ref = (p1 - p0) / dt
    ddq_ref = np.zeros_like(q_ref)
    return q_ref, dq_ref, ddq_ref
