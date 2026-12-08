import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gento_luna_curobo.backend import (
    CuroboBackend,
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


def test_waypoint_rows_track_active_tool_and_pad_inactive_tool() -> None:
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


def test_grasp_candidate_rows_pad_inactive_tool_at_start_pose() -> None:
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


@pytest.mark.parametrize("hold", [False, True])
def test_grasp_temporarily_configures_inactive_tool(hold) -> None:
    backend = CuroboBackend.__new__(CuroboBackend)
    joint_names = (
        [f"Gento_Luna_Leg_J{index}_Joint" for index in range(1, 7)]
        + [f"Joint{index}_L" for index in range(1, 8)]
        + [f"Joint{index}_R" for index in range(1, 8)]
        + ["Head_J1_joint", "Head_J2_Joint"]
    )
    approach_failed = SimpleNamespace(
        approach_success=SimpleNamespace(
            any=lambda: SimpleNamespace(item=lambda: False)
        )
    )
    grasp_kwargs = {}

    def plan_grasp(*args, **kwargs):
        grasp_kwargs.update(kwargs)
        return approach_failed

    backend._planner = SimpleNamespace(
        joint_names=joint_names,
        plan_grasp=plan_grasp,
    )
    backend._make_grasp_goal = lambda *args: "goal"
    backend.make_joint_state = lambda positions: positions
    tracking = []
    backend._set_tool_pose_tracking = (
        lambda tool, *, enabled: tracking.append((tool, enabled))
    )

    result = backend.plan_grasp(
        [0.0] * len(joint_names),
        "Arm_L_Finger_TCP",
        [[0.8, 0.2, 0.73, 0.0, 1.0, 0.0, 0.0]],
        approach_axis="z",
        approach_offset_m=-0.15,
        approach_in_tool_frame=True,
        path_tolerance=(0.02, 0.1),
        disable_collision_links=(),
        hold_inactive_arm=hold,
    )

    assert result is approach_failed
    assert grasp_kwargs["plan_approach_to_grasp"] is False
    assert tracking == [
        ("Arm_R_Finger_TCP", hold),
        ("Arm_R_Finger_TCP", True),
    ]


@pytest.mark.parametrize("hold", [False, True])
def test_cartesian_path_forwards_hold_policy(hold) -> None:
    backend = CuroboBackend.__new__(CuroboBackend)
    joint_names = (
        [f"Gento_Luna_Leg_J{index}_Joint" for index in range(1, 7)]
        + [f"Joint{index}_L" for index in range(1, 8)]
        + [f"Joint{index}_R" for index in range(1, 8)]
        + ["Head_J1_joint", "Head_J2_Joint"]
    )
    backend._planner = SimpleNamespace(
        joint_names=joint_names,
        plan_pose_waypoints=lambda *args, **kwargs: "planned",
    )
    goal_options = {}

    def make_goal(*args, **kwargs):
        goal_options.update(kwargs)
        return "goal"

    backend._make_waypoint_goal = make_goal
    backend.make_joint_state = lambda positions: positions
    tracking = []
    backend._set_tool_pose_tracking = (
        lambda tool, *, enabled: tracking.append((tool, enabled))
    )

    result = backend.plan_pose_waypoints(
        [0.0] * len(joint_names),
        "Arm_L_Finger_TCP",
        [[0.8, 0.2, 0.83, 0.0, 1.0, 0.0, 0.0]],
        path_tolerance=(0.02, 0.1),
        final_tolerance=(0.005, 0.05),
        hold_inactive_arm=hold,
    )

    assert result == "planned"
    assert goal_options == {"hold_inactive_arm": hold}
    assert tracking == []


@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("active", ["Arm_L_Finger_TCP", "Arm_R_Finger_TCP"])
def test_waypoint_goal_selects_tracked_frames(monkeypatch, hold, active) -> None:
    import sys

    backend = CuroboBackend.__new__(CuroboBackend)
    frames = ["Arm_L_Finger_TCP", "Arm_R_Finger_TCP"]
    backend._planner = SimpleNamespace(
        tool_frames=frames,
        default_joint_state=SimpleNamespace(
            device_cfg=SimpleNamespace(to_device=lambda values: values)
        ),
    )
    starts = {frame: [0, 0, 1, 1, 0, 0, 0] for frame in frames}
    backend.compute_tool_poses = lambda positions: starts
    monkeypatch.setitem(sys.modules, "curobo.types", SimpleNamespace(
        GoalToolPose=lambda *args: args,
    ))
    goal_frames, positions, _ = backend._make_waypoint_goal(
        [], active, [[0.1, 0, 1, 1, 0, 0, 0]], hold_inactive_arm=hold,
    )
    assert goal_frames == (frames if hold else [active])
    assert len(positions[0][0]) == (2 if hold else 1)
    assert positions[0][0][goal_frames.index(active)][0] == [0.1, 0, 1]


@pytest.mark.parametrize("hold", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_grasp_insertion_policy_and_collision_restore(hold, raises) -> None:
    backend = CuroboBackend.__new__(CuroboBackend)
    planner = MagicMock()
    planner.joint_names = (
        [f"Gento_Luna_Leg_J{i}_Joint" for i in range(1, 7)]
        + [f"Joint{i}_L" for i in range(1, 8)]
        + [f"Joint{i}_R" for i in range(1, 8)]
        + ["Head_J1_joint", "Head_J2_Joint"]
    )
    backend._planner = planner
    backend._position_tolerance = 0.005
    backend._orientation_tolerance = 0.05
    backend._make_grasp_goal = lambda *args: "goal"
    backend.make_joint_state = lambda positions: positions
    backend._set_tool_pose_tracking = MagicMock()
    backend._approach_end_positions = lambda result: [0.1] * len(planner.joint_names)
    result = planner.plan_grasp.return_value
    result.approach_success.any.return_value.item.return_value = True
    result.goalset_index.reshape.return_value.__getitem__.return_value.item.return_value = 0
    insertion = MagicMock()
    insertion.success.any.return_value.item.return_value = False
    backend.plan_pose_waypoints = MagicMock(return_value=insertion)
    if raises:
        backend.plan_pose_waypoints.side_effect = RuntimeError("insertion error")

    def run():
        return backend.plan_grasp(
            [0.0] * len(planner.joint_names), "Arm_L_Finger_TCP",
            [[0.8, 0.2, 0.73, 1, 0, 0, 0]],
            approach_axis="y", approach_offset_m=0.15,
            approach_in_tool_frame=True, path_tolerance=(0.02, 0.1),
            disable_collision_links=["finger"], hold_inactive_arm=hold,
        )

    if raises:
        with pytest.raises(RuntimeError, match="insertion error"):
            run()
    else:
        assert run() is result
    call = backend.plan_pose_waypoints.call_args
    assert call.kwargs["hold_inactive_arm"] is hold
    assert call.args[0] == [0.1] * len(planner.joint_names)
    planner.enable_link_collision.assert_called_once_with(["finger"])
    assert backend._set_tool_pose_tracking.call_args.kwargs == {"enabled": True}
