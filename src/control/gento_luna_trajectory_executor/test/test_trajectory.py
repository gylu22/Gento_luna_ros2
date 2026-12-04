import pytest

from gento_luna_trajectory_executor.trajectory import Sample, interpolate


def test_linear_interpolation_and_final_hold() -> None:
    samples = [
        Sample(0.0, [0.0, 1.0], None),
        Sample(2.0, [2.0, 3.0], None),
    ]
    positions, velocities = interpolate(samples, 1.0)
    assert positions == pytest.approx([1.0, 2.0])
    assert velocities == pytest.approx([1.0, 1.0])
    positions, velocities = interpolate(samples, 3.0)
    assert positions == pytest.approx([2.0, 3.0])
    assert velocities == [0.0, 0.0]


def test_hermite_interpolation_respects_endpoint_velocities() -> None:
    samples = [
        Sample(0.0, [0.0], [0.0]),
        Sample(1.0, [1.0], [0.0]),
    ]
    positions, velocities = interpolate(samples, 0.5)
    assert positions == pytest.approx([0.5])
    assert velocities == pytest.approx([1.5])
