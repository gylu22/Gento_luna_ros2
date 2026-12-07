import math

import pytest

from gento_luna_curobo.backend import (
    grasp_candidate_rows,
    waypoint_target_rows,
)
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


def test_waypoint_rows_track_active_tool_and_hold_inactive_tool() -> None:
    frames = ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP")
    starts = {
        frames[0]: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        frames[1]: [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    }
    positions, quaternions = waypoint_target_rows(
        frames,
        starts,
        frames[0],
        [
            [0.1, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0],
            [0.2, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ],
    )

    assert [row[0][0] for row in positions] == [
        [0.1, 0.0, 1.0],
        [0.2, 0.0, 1.0],
    ]
    assert [row[1][0] for row in positions] == [
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    assert quaternions[0][0][0] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert quaternions[1][1][0] == pytest.approx([1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "waypoints, message",
    [
        ([], "at least one"),
        ([[0.0] * 7], "zero norm"),
        ([[0.0] * 6], "seven finite"),
    ],
)
def test_waypoint_rows_reject_invalid_input(waypoints, message) -> None:
    frames = ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP")
    starts = {
        frame: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        for frame in frames
    }
    with pytest.raises(ValueError, match=message):
        waypoint_target_rows(frames, starts, frames[0], waypoints)


def test_grasp_candidate_rows_form_goalset_and_hold_inactive_tool() -> None:
    frames = ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP")
    starts = {
        frames[0]: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        frames[1]: [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    }
    positions, quaternions = grasp_candidate_rows(
        frames,
        starts,
        frames[1],
        [
            [0.1, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.2, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0],
        ],
    )

    assert positions[0] == [
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ]
    assert positions[1] == [
        [0.1, 1.0, 1.0],
        [0.2, 1.0, 1.0],
    ]
    assert quaternions[1][1] == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_grasp_candidate_rows_reject_more_than_configured_goalset() -> None:
    frames = ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP")
    starts = {
        frame: [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        for frame in frames
    }
    candidate = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="between 1 and 16"):
        grasp_candidate_rows(frames, starts, frames[0], [candidate] * 17)
