import pytest

from gento_luna_curobo.posture_aware_ik import (
    LEFT_TCP,
    RIGHT_TCP,
    PostureAwareOptions,
    joint_groups_for_active_tool,
    posture_distance_weights,
)


JOINT_NAMES = tuple(
    [f"Gento_Luna_Leg_J{index}_Joint" for index in range(1, 7)]
    + [f"Joint{index}_L" for index in range(1, 8)]
    + [f"Joint{index}_R" for index in range(1, 8)]
    + ["Head_J1_joint", "Head_J2_Joint"]
)


def test_left_tool_groups_right_arm_as_inactive() -> None:
    groups = joint_groups_for_active_tool(JOINT_NAMES, LEFT_TCP)

    assert groups.active_arm == tuple(range(6, 13))
    assert groups.inactive_arm == tuple(range(13, 20))
    assert groups.body == tuple(range(6))
    assert groups.head == (20, 21)
    assert groups.inactive_tool == RIGHT_TCP


def test_posture_weights_preserve_active_arm_base_weights() -> None:
    groups = joint_groups_for_active_tool(JOINT_NAMES, RIGHT_TCP)
    options = PostureAwareOptions(
        inactive_arm_distance_weight=11.0,
        body_distance_weight=6.0,
        head_distance_weight=12.0,
    )

    weights = posture_distance_weights([1.0] * len(JOINT_NAMES), groups, options)

    assert weights[groups.active_arm[0]] == pytest.approx(1.0)
    assert all(weights[index] == pytest.approx(11.0) for index in groups.inactive_arm)
    assert all(weights[index] == pytest.approx(6.0) for index in groups.body)
    assert all(weights[index] == pytest.approx(12.0) for index in groups.head)


def test_unknown_tool_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported active tool"):
        joint_groups_for_active_tool(JOINT_NAMES, "TCP_Link_L")
