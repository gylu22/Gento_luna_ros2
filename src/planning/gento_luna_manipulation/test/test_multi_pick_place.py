"""Unit tests for the sequential multi-cube pick-and-place demo client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from gento_luna_manipulation.multi_pick_and_place_client import (
    MultiPickPlaceConfig,
    PickPlaceTaskSpec,
    load_demo_config,
    run_sequence,
)

DEMO_YAML = (
    Path(__file__).resolve().parents[1] / "config" / "multi_pick_place_demo.yaml"
)


def test_load_demo_config_plan_a() -> None:
    cfg = load_demo_config(DEMO_YAML)
    assert len(cfg.tasks) == 3
    assert [t.object_name for t in cfg.tasks] == [
        "target_cube",
        "target_cube_02",
        "target_cube_03",
    ]
    assert not cfg.return_home_between_tasks
    assert cfg.return_home_at_end
    for task in cfg.tasks:
        assert task.tool_frame == "Arm_L_Finger_TCP"
        assert task.candidates == ()


def test_run_sequence_returns_home_only_on_last_cube() -> None:
    cfg = load_demo_config(DEMO_YAML)
    client = MagicMock()
    calls: list[tuple[str, bool]] = []

    def fake_run(
        grasp_goal,
        place_goal,
        *,
        return_home,
        standby_config,
        match_grasp_orientation=True,
    ):
        calls.append((grasp_goal.object_name, return_home))
        assert grasp_goal.grasp_candidates == []
        assert match_grasp_orientation
        return True

    client.run_pick_and_place.side_effect = fake_run
    fallback_home = MagicMock(return_value=True)

    succeeded, total = run_sequence(
        client, cfg, return_home_fn=fallback_home
    )
    assert (succeeded, total) == (3, 3)
    assert calls == [
        ("target_cube", False),
        ("target_cube_02", False),
        ("target_cube_03", True),
    ]
    fallback_home.assert_not_called()


def test_run_sequence_stop_vs_continue_on_failure() -> None:
    specs = (
        PickPlaceTaskSpec(
            object_name="cube_a",
            tool_frame="Arm_L_Finger_TCP",
            frame_id="base_Link",
            place_pose=(0.2, 0.85, 1.05, 0.7071068, 0.7071068, 0.0, 0.0),
        ),
        PickPlaceTaskSpec(
            object_name="cube_b",
            tool_frame="Arm_L_Finger_TCP",
            frame_id="base_Link",
            place_pose=(0.0, 0.85, 1.05, 0.7071068, 0.7071068, 0.0, 0.0),
        ),
    )

    # stop_on_failure=True stops after cube_a fails
    client_stop = MagicMock()
    client_stop.run_pick_and_place.return_value = False
    cfg_stop = MultiPickPlaceConfig(
        tasks=specs, return_home_at_end=True, stop_on_failure=True
    )
    assert run_sequence(client_stop, cfg_stop) == (0, 2)
    assert client_stop.run_pick_and_place.call_count == 1

    # stop_on_failure=False continues to cube_b and returns home if cube_a succeeded
    client_cont = MagicMock()
    client_cont.run_pick_and_place.side_effect = [True, False]
    fallback_home = MagicMock(return_value=True)
    cfg_cont = MultiPickPlaceConfig(
        tasks=specs, return_home_at_end=True, stop_on_failure=False
    )
    assert (
        run_sequence(client_cont, cfg_cont, return_home_fn=fallback_home)
        == (1, 2)
    )
    assert client_cont.run_pick_and_place.call_count == 2
    fallback_home.assert_called_once()


def test_place_orientation_matches_selected_grasp_when_enabled() -> None:
    from types import SimpleNamespace
    from gento_luna_interfaces.action import GraspObject, PlaceObject
    from geometry_msgs.msg import PoseStamped
    from gento_luna_manipulation.pick_and_place_client import PickAndPlaceClient

    selected = PoseStamped()
    selected.header.frame_id = "base_Link"
    selected.pose.position.x = 1.0
    selected.pose.position.y = 0.2
    selected.pose.orientation.w = 0.0
    selected.pose.orientation.x = 0.0
    selected.pose.orientation.y = -0.7071068
    selected.pose.orientation.z = -0.7071068

    def _run_case(match: bool) -> PlaceObject.Goal:
        client = MagicMock()
        client._grasp_client = "grasp"
        client._place_client = "place"
        client._call_action.side_effect = [
            SimpleNamespace(success=True, selected_grasp_pose=selected, message="ok"),
            SimpleNamespace(success=True, message="ok"),
        ]
        place_goal = PlaceObject.Goal()
        place_goal.place_pose.pose.position.x = 0.16
        place_goal.place_pose.pose.position.y = 0.84
        place_goal.place_pose.pose.orientation.w = 0.7071068
        place_goal.place_pose.pose.orientation.x = 0.7071068
        ok = PickAndPlaceClient.run_pick_and_place(
            client,
            GraspObject.Goal(),
            place_goal,
            return_home=False,
            standby_config="",
            match_grasp_orientation=match,
        )
        assert ok
        return place_goal

    # +x bin (az~11 deg) -> +y left table (az~79 deg) snaps delta_az to +90 deg:
    # Rz(+90 deg) * [0, 0, -0.7071, -0.7071] = [0.5, 0.5, -0.5, -0.5]
    matched = _run_case(True)
    assert abs(matched.place_pose.pose.orientation.w - 0.5) < 1e-4
    assert abs(matched.place_pose.pose.orientation.x - 0.5) < 1e-4
    assert abs(matched.place_pose.pose.orientation.y - (-0.5)) < 1e-4
    assert abs(matched.place_pose.pose.orientation.z - (-0.5)) < 1e-4
    assert abs(matched.place_pose.pose.position.x - 0.16) < 1e-6

    kept = _run_case(False)
    assert abs(kept.place_pose.pose.orientation.w - 0.7071068) < 1e-6
    assert abs(kept.place_pose.pose.orientation.x - 0.7071068) < 1e-6
