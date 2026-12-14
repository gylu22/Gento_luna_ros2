import math
from pathlib import Path

import pytest

from gento_luna_mujoco_sim.scene import load_model_with_scene
from gento_luna_mujoco_sim.stability import (
    TippingMonitor,
    quaternion_roll_pitch_rad,
    support_rectangle_margin_m,
)


DESCRIPTION_DIR = (
    Path(__file__).resolve().parents[3]
    / "description"
    / "gento_luna_description"
)
MODEL_PATH = DESCRIPTION_DIR / "MJCF" / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
SCENE_PATH = DESCRIPTION_DIR / "config" / "world_scene.yml"


def test_quaternion_roll_pitch_and_support_margin() -> None:
    roll, pitch = quaternion_roll_pitch_rad([1.0, 0.0, 0.0, 0.0])
    assert roll == pytest.approx(0.0)
    assert pitch == pytest.approx(0.0)

    # +10 deg pitch around Y
    half = math.radians(10.0) * 0.5
    roll, pitch = quaternion_roll_pitch_rad([math.cos(half), 0.0, math.sin(half), 0.0])
    assert roll == pytest.approx(0.0, abs=1.0e-6)
    assert pitch == pytest.approx(math.radians(10.0), abs=1.0e-6)

    assert support_rectangle_margin_m([0.0, 0.0], (-0.23, 0.23), (-0.205, 0.205)) == pytest.approx(0.205)
    assert support_rectangle_margin_m([0.25, 0.0], (-0.23, 0.23), (-0.205, 0.205)) == pytest.approx(-0.02)


def test_tipping_monitor_detects_wheel_liftoff_and_tilt() -> None:
    monitor = TippingMonitor(
        tilt_warning_rad=0.05,
        tilt_tipping_rad=0.20,
        wheel_contact_min_force_n=5.0,
        wheel_liftoff_duration_sec=0.1,
        com_margin_warning_m=0.03,
    )
    all_loaded = {
        "front_left": 250.0,
        "front_right": 250.0,
        "rear_left": 250.0,
        "rear_right": 250.0,
    }
    snap = monitor.update(0.0, [1.0, 0.0, 0.0, 0.0], all_loaded, [0.0, 0.0])
    assert not snap.warning
    assert not snap.tipped

    # Two rear wheels unload for >= 0.1 s -> tipped
    rear_lifted = {
        "front_left": 500.0,
        "front_right": 500.0,
        "rear_left": 0.0,
        "rear_right": 0.0,
    }
    monitor.update(0.10, [1.0, 0.0, 0.0, 0.0], rear_lifted, [0.21, 0.0])
    snap2 = monitor.update(0.21, [1.0, 0.0, 0.0, 0.0], rear_lifted, [0.21, 0.0])
    assert snap2.warning
    assert snap2.tipped
    assert snap2.lifted_wheels == ("rear_left", "rear_right")


def test_tipping_monitor_aborts_when_com_leaves_support_rectangle() -> None:
    monitor = TippingMonitor(
        com_margin_warning_m=0.03,
        com_margin_abort_m=0.0,
        support_x_bounds_m=(-0.23, 0.23),
        support_y_bounds_m=(-0.205, 0.205),
    )
    all_loaded = {
        "front_left": 300.0,
        "front_right": 300.0,
        "rear_left": 300.0,
        "rear_right": 300.0,
    }
    # Inside warning band (margin = 0.02m) -> warning only, not tipped
    warn_snap = monitor.update(0.0, [1.0, 0.0, 0.0, 0.0], all_loaded, [0.21, 0.0])
    assert warn_snap.warning
    assert not warn_snap.tipped

    # Outside support rectangle (margin = -0.01m < 0.0m) -> tipped=True
    abort_snap = monitor.update(0.1, [1.0, 0.0, 0.0, 0.0], all_loaded, [0.24, 0.0])
    assert abort_snap.warning
    assert abort_snap.tipped
    assert "CoM margin=-0.010m < 0.000m" in abort_snap.reason


def test_floating_base_scene_stands_stably_on_four_wheels() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = load_model_with_scene(mujoco, MODEL_PATH, SCENE_PATH, floating_base=True)
    data = mujoco.MjData(model)
    free_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_free_joint")
    assert free_id >= 0
    for _ in range(500):
        mujoco.mj_step(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_Link")
    roll, pitch = quaternion_roll_pitch_rad(data.xquat[base_id])
    assert abs(roll) < 0.05
    assert abs(pitch) < 0.05
