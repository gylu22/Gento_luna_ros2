"""Small ROS-message-independent manipulation geometry helpers."""

from __future__ import annotations

import math
from typing import Sequence


def offset_pose(
    pose_wxyz: Sequence[float], offset_xyz: Sequence[float]
) -> list[float]:
    """Translate an xyz+wxyz pose by a base-frame offset."""
    if len(pose_wxyz) != 7 or len(offset_xyz) != 3:
        raise ValueError("pose and offset must contain seven and three values")
    values = [float(value) for value in pose_wxyz]
    offset = [float(value) for value in offset_xyz]
    if not all(math.isfinite(value) for value in values + offset):
        raise ValueError("pose and offset must be finite")
    return [
        values[0] + offset[0],
        values[1] + offset[1],
        values[2] + offset[2],
        *values[3:],
    ]
