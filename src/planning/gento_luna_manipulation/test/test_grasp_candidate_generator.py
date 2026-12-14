"""Unit tests for config-driven grasp candidate generation and coordinator flag."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from gento_luna_interfaces.action import GraspObject
from geometry_msgs.msg import PoseStamped
from rclpy.action import GoalResponse

from gento_luna_manipulation.grasp_candidate_generator import (
    GraspCandidateGenerator,
    _rotate_vector,
)
from gento_luna_manipulation.grasp_task_coordinator_node import (
    GraspTaskCoordinatorNode,
)

TEMPLATES_YAML = (
    Path(__file__).resolve().parents[1] / "config" / "grasp_templates.yaml"
)


def test_generate_target_cube_candidates_and_world_z_alignment() -> None:
    generator = GraspCandidateGenerator.from_yaml(TEMPLATES_YAML)
    # Give a slightly pitched/rolled object; align_to_world_z=true must keep
    # top-down grasps aligned with world vertical +Z.
    tilted_obj = [1.0, 0.2, 0.73, 0.98, 0.15, -0.10, 0.0]
    candidates = generator.generate("target_cube", tilted_obj, max_candidates=16)

    assert len(candidates) == 2  # 2 symmetric yaws x 1 vertical tilt
    for cand in candidates:
        assert len(cand) == 7
        assert math.isclose(cand[0], 1.0, abs_tol=1e-6)
        assert math.isclose(cand[1], 0.2, abs_tol=1e-6)
        assert math.isclose(cand[2], 0.74, abs_tol=1e-6)
        q_norm = math.sqrt(sum(v * v for v in cand[3:]))
        assert math.isclose(q_norm, 1.0, abs_tol=1e-6)

    # All candidates must be zero-tilt: local +y (TCP->flange) strictly
    # aligned with world +Z regardless of object roll/pitch.
    for cand in candidates:
        approach_axis_world = _rotate_vector(cand[3:], (0.0, 1.0, 0.0))
        assert math.isclose(approach_axis_world[0], 0.0, abs_tol=1e-6)
        assert math.isclose(approach_axis_world[1], 0.0, abs_tol=1e-6)
        assert math.isclose(approach_axis_world[2], 1.0, abs_tol=1e-6)


def test_generate_truncates_to_max_candidates_and_filters_low_z() -> None:
    generator = GraspCandidateGenerator.from_yaml(TEMPLATES_YAML)
    capped = generator.generate(
        "target_cube", [1.0, 0.2, 0.73, 1.0, 0.0, 0.0, 0.0], max_candidates=1
    )
    assert len(capped) == 1

    too_low = generator.generate(
        "target_cube", [1.0, 0.2, 0.50, 1.0, 0.0, 0.0, 0.0], max_candidates=16
    )
    assert too_low == []


def test_tilt_expansion_orders_zero_tilt_first() -> None:
    from gento_luna_manipulation.grasp_candidate_generator import GraspTemplate

    tmpl = GraspTemplate.from_mapping(
        {
            "base_grasp_in_object": [0.0, 0.0, 0.01, 0.7071068, 0.7071068, 0.0, 0.0],
            "yaw_angles_deg": [0.0, 90.0],
            "tilt_angles_deg": [15.0, 0.0, -15.0],
            "align_to_world_z": True,
            "min_tcp_z_m": 0.71,
        }
    )
    gen = GraspCandidateGenerator(tmpl, {})
    cands = gen.generate("any", [1.0, 0.2, 0.73, 1.0, 0.0, 0.0, 0.0], max_candidates=16)
    assert len(cands) == 6
    # First two must be zero-tilt (vertical +Z approach axis)
    for cand in cands[:2]:
        axis = _rotate_vector(cand[3:], (0.0, 1.0, 0.0))
        assert math.isclose(axis[2], 1.0, abs_tol=1e-6)


def test_unknown_object_falls_back_to_default_template() -> None:
    generator = GraspCandidateGenerator.from_yaml(TEMPLATES_YAML)
    candidates = generator.generate(
        "unregistered_box", [0.9, 0.1, 0.73, 1.0, 0.0, 0.0, 0.0], max_candidates=16
    )
    assert len(candidates) == 2  # default has 2 symmetric yaws x 1 tilt


def test_coordinator_goal_callback_respects_auto_candidates_flag() -> None:
    req = GraspObject.Goal()
    req.object_name = "target_cube"
    req.tool_frame = "Arm_L_Finger_TCP"
    req.grasp_candidates = []

    node_off = MagicMock()
    node_off._enable_auto_grasp_candidates = False
    node_off._goal_lock = threading.Lock()
    node_off._goal_reserved = False
    assert (
        GraspTaskCoordinatorNode._goal_callback(node_off, req)
        == GoalResponse.REJECT
    )

    node_on = MagicMock()
    node_on._enable_auto_grasp_candidates = True
    node_on._goal_lock = threading.Lock()
    node_on._goal_reserved = False
    assert (
        GraspTaskCoordinatorNode._goal_callback(node_on, req)
        == GoalResponse.ACCEPT
    )
    assert node_on._goal_reserved


def test_coordinator_resolve_candidates_fixed_vs_auto() -> None:
    node = MagicMock()
    node._enable_auto_grasp_candidates = True
    node._candidate_generator = GraspCandidateGenerator.from_yaml(TEMPLATES_YAML)
    node._pose_values = GraspTaskCoordinatorNode._pose_values
    node._pose_message = GraspTaskCoordinatorNode._pose_message
    node._object_states_lock = threading.Lock()
    measured = PoseStamped()
    measured.header.frame_id = "base_Link"
    measured.pose.position.x = 1.0
    measured.pose.position.y = 0.2
    measured.pose.position.z = 0.73
    measured.pose.orientation.w = 1.0
    node._object_states = {"target_cube": (measured, time.monotonic())}
    params = dict(object_state_timeout_sec=1.0, max_grasp_candidates=16)
    node.get_parameter.side_effect = lambda k: SimpleNamespace(value=params[k])
    node._latest_object_pose = (
        lambda name: GraspTaskCoordinatorNode._latest_object_pose(node, name)
    )

    # Auto mode (empty grasp_candidates)
    auto_req = GraspObject.Goal()
    auto_req.object_name = "target_cube"
    auto_req.grasp_candidates = []
    auto_resolved = GraspTaskCoordinatorNode._resolve_grasp_candidates(
        node, auto_req
    )
    assert len(auto_resolved) == 2

    # Fixed mode (explicit grasp_candidates preserved verbatim)
    fixed_pose = PoseStamped()
    fixed_pose.header.frame_id = "base_Link"
    fixed_pose.pose.position.x = 0.85
    fixed_req = GraspObject.Goal()
    fixed_req.object_name = "target_cube"
    fixed_req.grasp_candidates = [fixed_pose]
    fixed_resolved = GraspTaskCoordinatorNode._resolve_grasp_candidates(
        node, fixed_req
    )
    assert fixed_resolved == [fixed_pose]
