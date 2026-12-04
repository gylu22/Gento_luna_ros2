"""Trajectory sampling helpers independent of ROS communication."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    time_sec: float
    positions: list[float]
    velocities: list[float] | None


def segment_velocity(first: Sample, second: Sample) -> list[float]:
    """Return the constant velocity of a position-linear segment."""
    duration = second.time_sec - first.time_sec
    return [
        (second_value - first_value) / duration
        for first_value, second_value in zip(first.positions, second.positions)
    ]


def hermite_sample(
    first: Sample, second: Sample, ratio: float
) -> tuple[list[float], list[float]]:
    """Sample a position/velocity-consistent cubic segment."""
    if first.velocities is None or second.velocities is None:
        raise ValueError("Hermite sampling requires velocities at both endpoints")
    duration = second.time_sec - first.time_sec
    ratio_squared = ratio * ratio
    ratio_cubed = ratio_squared * ratio
    h00 = 2.0 * ratio_cubed - 3.0 * ratio_squared + 1.0
    h10 = ratio_cubed - 2.0 * ratio_squared + ratio
    h01 = -2.0 * ratio_cubed + 3.0 * ratio_squared
    h11 = ratio_cubed - ratio_squared
    dh00 = (6.0 * ratio_squared - 6.0 * ratio) / duration
    dh10 = 3.0 * ratio_squared - 4.0 * ratio + 1.0
    dh01 = (-6.0 * ratio_squared + 6.0 * ratio) / duration
    dh11 = 3.0 * ratio_squared - 2.0 * ratio
    positions = [
        h00 * first_position
        + h10 * duration * first_velocity
        + h01 * second_position
        + h11 * duration * second_velocity
        for first_position, first_velocity, second_position, second_velocity in zip(
            first.positions,
            first.velocities,
            second.positions,
            second.velocities,
        )
    ]
    velocities = [
        dh00 * first_position
        + dh10 * first_velocity
        + dh01 * second_position
        + dh11 * second_velocity
        for first_position, first_velocity, second_position, second_velocity in zip(
            first.positions,
            first.velocities,
            second.positions,
            second.velocities,
        )
    ]
    return positions, velocities


def interpolate(samples: list[Sample], elapsed_sec: float) -> tuple[list[float], list[float]]:
    """Interpolate samples with cubic or position-linear segments."""
    if not samples:
        raise ValueError("trajectory contains no samples")
    zeros = [0.0] * len(samples[0].positions)
    if elapsed_sec <= samples[0].time_sec:
        if samples[0].velocities is not None:
            return samples[0].positions.copy(), samples[0].velocities.copy()
        if len(samples) == 1:
            return samples[0].positions.copy(), zeros
        return samples[0].positions.copy(), segment_velocity(samples[0], samples[1])
    if elapsed_sec >= samples[-1].time_sec:
        return samples[-1].positions.copy(), zeros
    for first, second in zip(samples, samples[1:]):
        if elapsed_sec <= second.time_sec:
            ratio = (elapsed_sec - first.time_sec) / (
                second.time_sec - first.time_sec
            )
            if first.velocities is not None and second.velocities is not None:
                return hermite_sample(first, second, ratio)
            positions = [
                first_value + ratio * (second_value - first_value)
                for first_value, second_value in zip(
                    first.positions, second.positions
                )
            ]
            return positions, segment_velocity(first, second)
    return samples[-1].positions.copy(), zeros
