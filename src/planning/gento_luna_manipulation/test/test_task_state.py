import pytest

from gento_luna_manipulation.geometry import offset_pose
from gento_luna_manipulation.task_state import GraspAttachmentState


def test_attachment_transaction_commits_in_order() -> None:
    state = GraspAttachmentState()
    assert not state.object_attached
    assert not state.committed

    state.mark_planner_prepared()
    assert state.needs_planner_restore
    state.mark_simulation_attached()
    assert state.object_attached
    assert state.needs_simulation_rollback

    state.mark_planner_attached()
    assert state.committed
    assert not state.needs_simulation_rollback
    assert not state.needs_planner_restore


def test_partial_simulation_attachment_can_be_rolled_back() -> None:
    state = GraspAttachmentState()
    state.mark_simulation_attached()
    state.mark_simulation_detached()
    assert not state.object_attached


def test_planner_attachment_requires_simulation_attachment() -> None:
    state = GraspAttachmentState()
    state.mark_planner_prepared()
    with pytest.raises(RuntimeError, match="requires simulation"):
        state.mark_planner_attached()


def test_prepared_scene_can_be_restored() -> None:
    state = GraspAttachmentState()
    state.mark_planner_prepared()
    state.mark_planner_restored()
    assert not state.needs_planner_restore


def test_committed_attachment_cannot_drop_simulation_side() -> None:
    state = GraspAttachmentState(
        simulation_attached=True,
        planner_attached=True,
    )
    with pytest.raises(RuntimeError, match="planner commit"):
        state.mark_simulation_detached()


def test_offset_pose_translates_in_base_frame() -> None:
    result = offset_pose(
        [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
        [0.1, -0.2, 0.3],
    )
    assert result == pytest.approx(
        [1.1, 1.8, 3.3, 1.0, 0.0, 0.0, 0.0]
    )
