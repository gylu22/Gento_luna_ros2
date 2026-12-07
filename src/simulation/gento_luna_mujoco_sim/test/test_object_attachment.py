import math

import pytest

from gento_luna_mujoco_sim.object_attachment import compose_pose, relative_pose


def test_relative_and_compose_pose_round_trip():
    parent_position = [0.4, -0.2, 1.1]
    parent_quaternion = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    child_position = [0.5, 0.1, 1.2]
    child_quaternion = [1.0, 0.0, 0.0, 0.0]

    relative_position, relative_quaternion = relative_pose(
        parent_position,
        parent_quaternion,
        child_position,
        child_quaternion,
    )
    position, quaternion = compose_pose(
        parent_position,
        parent_quaternion,
        relative_position,
        relative_quaternion,
    )

    assert position == pytest.approx(child_position)
    assert quaternion == pytest.approx(child_quaternion)
