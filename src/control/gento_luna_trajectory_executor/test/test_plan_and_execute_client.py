import pytest
from builtin_interfaces.msg import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from gento_luna_trajectory_executor.plan_and_execute_client import (
    duration_seconds,
    maximum_joint_travel,
    scale_trajectory_time,
    tool_pose_goal,
)


def test_tool_pose_goal_uses_xyz_wxyz_order() -> None:
    goal = tool_pose_goal(
        "Arm_L_Finger_TCP",
        (0.4, 0.2, 1.1, 1.0, 0.0, 0.0, 0.0),
        "base_Link",
        0.005,
        0.05,
    )

    assert goal.link_name == "Arm_L_Finger_TCP"
    assert goal.pose.header.frame_id == "base_Link"
    assert goal.pose.pose.position.x == pytest.approx(0.4)
    assert goal.pose.pose.position.y == pytest.approx(0.2)
    assert goal.pose.pose.position.z == pytest.approx(1.1)
    assert goal.pose.pose.orientation.w == pytest.approx(1.0)
    assert goal.position_tolerance == pytest.approx(0.005)
    assert goal.orientation_tolerance == pytest.approx(0.05)


def test_scale_trajectory_time_preserves_positions_and_scales_derivatives() -> None:
    trajectory = JointTrajectory(
        joint_names=["joint_a"],
        points=[
            JointTrajectoryPoint(
                positions=[0.0],
                velocities=[1.0],
                accelerations=[2.0],
                time_from_start=Duration(sec=0, nanosec=0),
            ),
            JointTrajectoryPoint(
                positions=[0.5],
                velocities=[2.0],
                accelerations=[4.0],
                time_from_start=Duration(sec=0, nanosec=250_000_000),
            ),
        ],
    )

    scaled = scale_trajectory_time(trajectory, 4.0)

    assert duration_seconds(scaled.points[-1].time_from_start) == pytest.approx(1.0)
    assert scaled.points[-1].positions == pytest.approx([0.5])
    assert scaled.points[-1].velocities == pytest.approx([0.5])
    assert scaled.points[-1].accelerations == pytest.approx([0.25])
    assert maximum_joint_travel(scaled) == pytest.approx(0.5)
    assert duration_seconds(trajectory.points[-1].time_from_start) == pytest.approx(
        0.25
    )
