from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gento_luna_manipulation.grasp_task_coordinator_node import (
    GraspTaskCoordinatorNode, TaskFailure,
)


@pytest.mark.parametrize('opening,reached,stalled,accepted', [
    (True, True, False, True), (True, False, True, False),
    (False, False, True, True), (False, True, False, True),
    (False, False, False, False),
])
def test_gripper_phase_result_policy(opening, reached, stalled, accepted):
    node = MagicMock()
    params = dict(dependency_timeout_sec=1, gripper_open_width_m=0.08,
                  gripper_closed_width_m=0.0, gripper_max_effort_n=15,
                  gripper_timeout_sec=8, gripper_settle_sec=0)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=params[key])
    node._send_action.return_value = SimpleNamespace(
        position=0.04, effort=15, reached_goal=reached, stalled=stalled,
    )
    request = SimpleNamespace(tool_frame='Arm_L_Finger_TCP')
    handle = SimpleNamespace(is_cancel_requested=False)
    if accepted:
        GraspTaskCoordinatorNode._command_gripper(node, request, handle, opening=opening)
    else:
        with pytest.raises(TaskFailure):
            GraspTaskCoordinatorNode._command_gripper(node, request, handle, opening=opening)
    goal = node._send_action.call_args.args[1]
    assert goal.command.position == (0.08 if opening else 0)
    assert goal.command.max_effort == 15
    node._call_attachment.assert_not_called()


def test_lost_contact_sets_failure_and_requests_scene_cleanup():
    from gento_luna_manipulation.task_state import GraspAttachmentState
    node = MagicMock()
    request = SimpleNamespace(object_name='cube', tool_frame='Arm_L_Finger_TCP')
    node._guard_request = request
    node._grasp_lost = False
    node._call_attachment.side_effect = RuntimeError('contact lost')
    with pytest.raises(TaskFailure, match='physical grasp lost'):
        GraspTaskCoordinatorNode._check_payload(node)
    assert node._grasp_lost
    node._call_attachment.side_effect = None
    node._call_attachment.reset_mock()
    state = GraspAttachmentState(simulation_attached=True, planner_attached=True)
    GraspTaskCoordinatorNode._recover_partial_state(node, request, state)
    assert not state.object_attached
    assert node._guard_request is None
    assert node._call_attachment.call_count == 2
