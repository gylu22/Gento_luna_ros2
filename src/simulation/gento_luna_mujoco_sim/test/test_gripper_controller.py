from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gento_luna_mujoco_sim.gripper_controller import GripperController, width_to_joint


def test_width_mapping():
    assert width_to_joint(0.08, 0.08, 0.04) == 0
    assert width_to_joint(0, 0.08, 0.04) == 0.04
    assert width_to_joint(0.04, 0.08, 0.04) == 0.02
    for width in (-0.01, 0.09, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            width_to_joint(width, 0.08, 0.04)


@pytest.mark.parametrize('cancelled,reached,stalled', [
    (True, False, False), (False, True, False),
    (False, False, True), (False, False, False),
])
def test_completion_and_hold(cancelled, reached, stalled):
    controller = GripperController.__new__(GripperController)
    controller.node = SimpleNamespace(_data=SimpleNamespace(
        qpos=[0.01], actuator_force=[3.0], ctrl=[0.04],
    ))
    controller.binding = SimpleNamespace(qpos_address=0)
    controller.actuator = 0
    controller.open_width_m = 0.08
    controller.target = 0.04
    controller.busy = True
    handle, future = MagicMock(), MagicMock()
    controller.pending = (handle, future)
    controller.finish(cancelled=cancelled, reached=reached, stalled=stalled)
    assert controller.pending is None
    assert not controller.busy
    result = future.set_result.call_args.args[0]
    assert result.position == pytest.approx(0.06)
    assert result.stalled == stalled
    if cancelled:
        handle.canceled.assert_called_once()
    elif reached or stalled:
        handle.succeed.assert_called_once()
    else:
        handle.abort.assert_called_once()
    assert controller.target == (0.04 if reached or stalled else 0.01)
    if cancelled or not (reached or stalled):
        assert controller.node._data.ctrl[0] == 0.01
