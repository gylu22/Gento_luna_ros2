"""Unit tests for the place_object task coordinator flow."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from gento_luna_interfaces.action import PlaceObject
from gento_luna_interfaces.srv import UpdateObjectAttachment
from geometry_msgs.msg import PoseStamped, Vector3

from gento_luna_manipulation.grasp_task_coordinator_node import (
    GraspTaskCoordinatorNode,
)
from gento_luna_manipulation.pick_and_place_client import (
    load_standby_joint_state,
)


def _place_request() -> PlaceObject.Goal:
    request = PlaceObject.Goal()
    request.object_name = "target_cube"
    request.tool_frame = "Arm_L_Finger_TCP"
    request.hold_inactive_arm = False
    request.place_pose = PoseStamped()
    request.place_pose.header.frame_id = "base_Link"
    request.place_pose.pose.position.x = 0.20
    request.place_pose.pose.position.y = 0.80
    request.place_pose.pose.position.z = 1.04
    request.place_pose.pose.orientation.w = 0.7071068
    request.place_pose.pose.orientation.x = 0.7071068
    request.pre_place_offset = Vector3(x=0.0, y=0.0, z=0.12)
    request.retreat_offset = Vector3(x=0.0, y=0.0, z=0.12)
    request.place_path_position_tolerance = 0.02
    request.place_path_orientation_tolerance = 0.17
    request.retreat_path_position_tolerance = 0.02
    request.retreat_path_orientation_tolerance = 0.17
    request.request_id = "unit_test"
    return request


def _mock_coordinator() -> MagicMock:
    node = MagicMock()
    params = dict(
        transport_goal_tolerance_rad=0.02,
        place_final_position_tolerance_m=0.008,
        place_final_orientation_tolerance_rad=0.05,
        object_state_timeout_sec=1.0,
    )
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=params[key])
    node._goal_lock = threading.Lock()
    node._goal_reserved = True
    node._object_states_lock = threading.Lock()
    measured = PoseStamped()
    measured.header.frame_id = "base_Link"
    measured.pose.position.x = 0.20
    measured.pose.position.y = 0.80
    measured.pose.position.z = 1.03
    measured.pose.orientation.w = 1.0
    node._object_states = {"target_cube": (measured, time.monotonic())}
    node._planner_attachment = "planner_att"
    node._simulated_attachment = "sim_att"
    node._pose_values = GraspTaskCoordinatorNode._pose_values
    node._pose_message = GraspTaskCoordinatorNode._pose_message
    node._place_feedback = GraspTaskCoordinatorNode._place_feedback
    node._place_result = (
        lambda gh, code, msg, att: GraspTaskCoordinatorNode._place_result(
            node, gh, code, msg, att
        )
    )
    node._latest_object_pose = (
        lambda name: GraspTaskCoordinatorNode._latest_object_pose(node, name)
    )
    node._recover_lost_place_payload = (
        lambda req, att: GraspTaskCoordinatorNode._recover_lost_place_payload(
            node, req, att
        )
    )
    return node


def test_place_sequence_ordering_and_measured_detach() -> None:
    node = _mock_coordinator()
    events: list[str] = []

    def fake_call_attachment(client, op, obj, link, label, object_pose=None):
        events.append(f"attach:{client}:{op}:pose={object_pose is not None}")

    node._call_attachment.side_effect = fake_call_attachment
    node._transport_plan.side_effect = lambda *a, **kw: (
        events.append("plan_transport") or SimpleNamespace(trajectory="traj_t")
    )
    node._place_cartesian_plan.side_effect = lambda *a, **kw: (
        events.append(f"plan_cart:{kw['phase_name']}")
        or SimpleNamespace(trajectory=f"traj_{kw['phase_name']}")
    )
    node._execute_trajectory.side_effect = lambda traj, gh, label, **kw: (
        events.append(f"exec:{label}:guard={node._guard_request is not None}")
    )
    node._command_gripper.side_effect = lambda req, gh, **kw: (
        events.append(
            f"gripper:open={kw['opening']}:settle={kw['settle']}:"
            f"guard={node._guard_request is not None}"
        )
    )

    handle = MagicMock()
    handle.request = _place_request()
    result = GraspTaskCoordinatorNode._execute_place(node, handle)

    assert result.success
    assert result.error_code == PlaceObject.Result.SUCCESS
    assert not result.object_attached
    assert not node._goal_reserved
    handle.succeed.assert_called_once()
    assert events == [
        f"attach:sim_att:{UpdateObjectAttachment.Request.CHECK_GRASP}:pose=False",
        "plan_transport",
        "exec:payload transport trajectory:guard=True",
        "plan_cart:payload_place_descent",
        "exec:place descent trajectory:guard=True",
        "gripper:open=True:settle=True:guard=False",
        f"attach:planner_att:{UpdateObjectAttachment.Request.DETACH}:pose=True",
        f"attach:sim_att:{UpdateObjectAttachment.Request.DETACH}:pose=False",
        f"attach:planner_att:{UpdateObjectAttachment.Request.PREPARE_GRASP}:pose=False",
        "plan_cart:post_place_retreat",
        "exec:post-place retreat trajectory:guard=False",
        f"attach:planner_att:{UpdateObjectAttachment.Request.RESTORE}:pose=False",
    ]


def test_place_rejects_unconfirmed_grasp() -> None:
    node = _mock_coordinator()
    node._call_attachment.side_effect = RuntimeError("not held")
    handle = MagicMock()
    handle.request = _place_request()
    result = GraspTaskCoordinatorNode._execute_place(node, handle)

    assert not result.success
    assert result.error_code == PlaceObject.Result.GRASP_NOT_CONFIRMED
    assert not result.object_attached
    assert not node._goal_reserved
    handle.abort.assert_called_once()
    node._transport_plan.assert_not_called()


def test_load_standby_joint_state_matches_curobo_config() -> None:
    state = load_standby_joint_state(
        "/home/kk/code/ros2/gento_luna_ros2/src/planning/"
        "gento_luna_curobo/config/gento_luna.yml"
    )
    assert len(state.name) == 22
    assert len(state.position) == 22
    assert state.name[0] == "Gento_Luna_Leg_J1_Joint"
