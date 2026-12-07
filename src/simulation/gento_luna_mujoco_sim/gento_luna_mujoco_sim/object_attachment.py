"""Rigid-pose helpers for simulated object attachment."""

from __future__ import annotations

import math
from typing import Sequence


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> list[float]:
    """Multiply two wxyz quaternions."""
    w1, x1, y1, z1 = (float(value) for value in left)
    w2, x2, y2, z2 = (float(value) for value in right)
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quaternion_conjugate(value: Sequence[float]) -> list[float]:
    w, x, y, z = (float(item) for item in value)
    return [w, -x, -y, -z]


def rotate_vector(quaternion: Sequence[float], vector: Sequence[float]) -> list[float]:
    rotated = quaternion_multiply(
        quaternion_multiply(quaternion, [0.0, *map(float, vector)]),
        quaternion_conjugate(quaternion),
    )
    return rotated[1:]


def relative_pose(
    parent_position: Sequence[float],
    parent_quaternion: Sequence[float],
    child_position: Sequence[float],
    child_quaternion: Sequence[float],
) -> tuple[list[float], list[float]]:
    inverse = quaternion_conjugate(parent_quaternion)
    delta = [float(c) - float(p) for p, c in zip(parent_position, child_position)]
    return rotate_vector(inverse, delta), quaternion_multiply(inverse, child_quaternion)


def compose_pose(
    parent_position: Sequence[float],
    parent_quaternion: Sequence[float],
    child_position: Sequence[float],
    child_quaternion: Sequence[float],
) -> tuple[list[float], list[float]]:
    offset = rotate_vector(parent_quaternion, child_position)
    position = [float(parent_position[i]) + offset[i] for i in range(3)]
    quaternion = quaternion_multiply(parent_quaternion, child_quaternion)
    norm = math.sqrt(sum(value * value for value in quaternion))
    return position, [value / norm for value in quaternion]
