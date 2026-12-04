import math

import pytest

from gento_luna_curobo.planner_node import CuroboPlannerNode


def test_quaternion_error_handles_equivalent_signs() -> None:
    assert CuroboPlannerNode._quaternion_error_rad(
        (1.0, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0),
    ) == pytest.approx(0.0)
    assert CuroboPlannerNode._quaternion_error_rad(
        (1.0, 0.0, 0.0, 0.0),
        (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
    ) == pytest.approx(math.pi / 2.0)
