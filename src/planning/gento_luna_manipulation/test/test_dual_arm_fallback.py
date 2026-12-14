"""Unit tests for dual-arm coordinator and 3-level fallback behavior."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from gento_luna_interfaces.action import DualArmPickPlace
from geometry_msgs.msg import PoseStamped, Vector3

from gento_luna_manipulation.dual_arm_coordinator_node import (
    DualArmCoordinatorNode,
    check_dual_pair_geometry,
)
from gento_luna_manipulation.grasp_candidate_generator import (
    GraspCandidateGenerator,
)

TEMPLATES_YAML = (
    Path(__file__).resolve().parents[1] / "config" / "grasp_templates.yaml"
)


def _dual_request(*, allow_fallback: bool = True) -> DualArmPickPlace.Goal:
    req = DualArmPickPlace.Goal()
    req.left_object_name = "target_cube"
    req.right_object_name = "target_cube_01"
    req.left_place_pose = PoseStamped()
    req.left_place_pose.header.frame_id = "base_Link"
    req.left_place_pose.pose.position.x = 0.16
    req.left_place_pose.pose.position.y = 0.84
    req.left_place_pose.pose.position.z = 1.05
    req.left_place_pose.pose.orientation.w = 0.7071068
    req.left_place_pose.pose.orientation.x = 0.7071068
    req.right_place_pose = PoseStamped()
    req.right_place_pose.header.frame_id = "base_Link"
    req.right_place_pose.pose.position.x = 0.16
    req.right_place_pose.pose.position.y = -0.84
    req.right_place_pose.pose.position.z = 1.05
    req.right_place_pose.pose.orientation.w = 0.7071068
    req.right_place_pose.pose.orientation.x = 0.7071068
    req.approach_offset_m = 0.15
    req.lift_offset = Vector3(x=0.0, y=0.0, z=0.26)
    req.pre_place_offset = Vector3(x=0.0, y=0.0, z=0.12)
    req.retreat_offset = Vector3(x=0.0, y=0.0, z=0.12)
    req.match_grasp_orientation = True
    req.allow_sequential_fallback = allow_fallback
    req.request_id = "unit_dual"
    return req


def _mock_dual_node(
    left_xy: tuple[float, float] = (1.0, 0.2),
    right_xy: tuple[float, float] = (0.95, -0.2),
) -> MagicMock:
    node = MagicMock()
    params = dict(
        min_dual_object_separation_m=0.25,
        object_state_timeout_sec=1.0,
        approach_goal_tolerance_rad=0.02,
        transport_goal_tolerance_rad=0.02,
        insertion_final_position_tolerance_m=0.005,
        insertion_final_orientation_tolerance_rad=0.05,
        place_final_position_tolerance_m=0.008,
        place_final_orientation_tolerance_rad=0.05,
    )
    node.get_parameter.side_effect = lambda k: SimpleNamespace(value=params[k])
    node._candidate_generator = GraspCandidateGenerator.from_yaml(TEMPLATES_YAML)
    node._goal_lock = threading.Lock()
    node._goal_reserved = True
    node._active_guards = {}
    node._object_states_lock = threading.Lock()

    def _stamped(x: float, y: float, z: float = 0.73) -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = "base_Link"
        p.pose.position.x = x
        p.pose.position.y = y
        p.pose.position.z = z
        p.pose.orientation.w = 1.0
        return p

    now = time.monotonic()
    node._object_states = {
        "target_cube": (_stamped(*left_xy), now),
        "target_cube_01": (_stamped(*right_xy), now),
    }
    node._pose_values = DualArmCoordinatorNode._pose_values
    node._pose_message = DualArmCoordinatorNode._pose_message
    node._feedback = DualArmCoordinatorNode._feedback
    node._result = DualArmCoordinatorNode._result
    node._latest_object_pose = (
        lambda name: DualArmCoordinatorNode._latest_object_pose(node, name)
    )
    node._restore_prepared = (
        lambda prep: DualArmCoordinatorNode._restore_prepared(node, prep)
    )
    node._run_sequential_fallback = (
        lambda req, gh, reason: DualArmCoordinatorNode._run_sequential_fallback(
            node, req, gh, reason
        )
    )
    return node


def test_check_dual_pair_geometry() -> None:
    ok, _ = check_dual_pair_geometry(
        [1.0, 0.2, 0.73, 1, 0, 0, 0], [0.95, -0.2, 0.73, 1, 0, 0, 0], 0.25
    )
    assert ok

    too_close, _ = check_dual_pair_geometry(
        [1.0, 0.05, 0.73, 1, 0, 0, 0], [1.0, -0.05, 0.73, 1, 0, 0, 0], 0.25
    )
    assert not too_close

    crossed, _ = check_dual_pair_geometry(
        [1.0, -0.2, 0.73, 1, 0, 0, 0], [1.0, 0.2, 0.73, 1, 0, 0, 0], 0.25
    )
    assert not crossed


def test_level1_approach_failure_falls_back_to_sequential() -> None:
    node = _mock_dual_node()
    node._plan_dual_pose.return_value = None
    handle = MagicMock()
    handle.request = _dual_request(allow_fallback=True)

    result = DualArmCoordinatorNode._execute(node, handle)

    assert result.success
    assert result.execution_mode == DualArmPickPlace.Result.MODE_FALLBACK_SEQUENTIAL
    assert result.left_placed and result.right_placed
    assert node._run_single_arm_pick_place.call_count == 2
    assert not node._goal_reserved


def test_level2_transport_failure_falls_back_to_staggered_place() -> None:
    node = _mock_dual_node()
    # Dual approach + dual lift succeed, dual transport returns None -> staggered place fallback!
    node._plan_dual_pose.side_effect = [
        SimpleNamespace(success=True, trajectory="dual_approach_traj"),
        SimpleNamespace(success=True, trajectory="dual_lift_traj"),
        None,
    ]
    handle = MagicMock()
    handle.request = _dual_request(allow_fallback=True)

    result = DualArmCoordinatorNode._execute(node, handle)

    assert result.success
    assert (
        result.execution_mode
        == DualArmPickPlace.Result.MODE_FALLBACK_STAGGERED_PLACE
    )
    assert result.left_placed and result.right_placed
    assert node._run_single_arm_place_only.call_count == 2
    assert not node._goal_reserved


def test_dual_sync_happy_path() -> None:
    node = _mock_dual_node()
    node._plan_dual_pose.side_effect = [
        SimpleNamespace(success=True, trajectory="dual_approach_traj"),
        SimpleNamespace(success=True, trajectory="dual_lift_traj"),
        SimpleNamespace(success=True, trajectory="dual_transport_traj"),
    ]
    handle = MagicMock()
    handle.request = _dual_request(allow_fallback=True)

    result = DualArmCoordinatorNode._execute(node, handle)

    assert result.success
    assert result.execution_mode == DualArmPickPlace.Result.MODE_DUAL_SYNC
    assert result.left_placed and result.right_placed
    assert node._place_one_arm_from_pre_place.call_count == 2
    assert node._plan_and_execute_cartesian.call_count == 2
    assert not node._goal_reserved


def test_dual_lift_failure_falls_back_to_staggered_cartesian_lift() -> None:
    node = _mock_dual_node()
    # Dual approach succeeds, dual lift returns None -> falls back to 2 Cartesian lifts.
    node._plan_dual_pose.side_effect = [
        SimpleNamespace(success=True, trajectory="dual_approach_traj"),
        None,
        SimpleNamespace(success=True, trajectory="dual_transport_traj"),
    ]
    handle = MagicMock()
    handle.request = _dual_request(allow_fallback=True)

    result = DualArmCoordinatorNode._execute(node, handle)

    assert result.success
    assert result.execution_mode == DualArmPickPlace.Result.MODE_DUAL_SYNC
    assert result.left_placed and result.right_placed
    assert node._plan_and_execute_cartesian.call_count == 4
    assert not node._goal_reserved
