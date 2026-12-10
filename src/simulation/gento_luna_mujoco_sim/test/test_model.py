from pathlib import Path

import numpy as np
import pytest

from gento_luna_mujoco_sim.model import (
    apply_initial_joint_positions,
    resolve_joint_bindings,
    set_position_targets,
)
from gento_luna_mujoco_sim.scene import load_model_with_scene, load_world_scene


MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "description"
    / "gento_luna_description"
    / "MJCF"
    / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
)
SCENE_PATH = MODEL_PATH.parents[1] / "config" / "world_scene.yml"


def test_mjcf_joint_and_control_ranges_match_urdf():
    import xml.etree.ElementTree as ET
    urdf = ET.parse(MODEL_PATH.parents[1] / 'urdf/gento_luna.urdf').getroot()
    xml = ET.parse(MODEL_PATH).getroot()
    joints = {j.get('name'): j for j in xml.findall('.//worldbody//joint')}
    actuators = {a.get('joint'): a for a in xml.findall('./actuator/position')}
    for joint in urdf.findall('joint'):
        name, limit = joint.get('name'), joint.find('limit')
        if limit is None or name not in joints or joints[name].get('range') is None:
            continue
        expected = [float(limit.get('lower')), float(limit.get('upper'))]
        assert list(map(float, joints[name].get('range').split())) == pytest.approx(expected, abs=1e-5), name
        if name in actuators:
            assert list(map(float, actuators[name].get('ctrlrange').split())) == pytest.approx(expected, abs=1e-5), name


def load_model():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    return mujoco, model, mujoco.MjData(model)


def test_official_model_contract() -> None:
    mujoco, model, _ = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    actuated = [binding for binding in bindings if binding.actuator_id is not None]
    assert model.njnt == 34
    assert model.nu == 32
    assert len(bindings) == 34
    assert len(actuated) == 32
    names = {binding.name for binding in actuated}
    assert "Arm_L_Finger_TCP" not in names
    assert "Arm_R_Finger_TCP" not in names
    assert {f"Joint{index}_{side}" for index in range(1, 8) for side in "LR"} <= names


def test_position_targets_are_clamped_and_unknown_joints_are_reported() -> None:
    mujoco, model, data = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    unknown = set_position_targets(
        model,
        data,
        by_name,
        ["Joint1_L", "not_a_joint"],
        [100.0, 0.0],
    )
    binding = by_name["Joint1_L"]
    assert unknown == ["not_a_joint"]
    assert data.ctrl[binding.actuator_id] == pytest.approx(
        model.actuator_ctrlrange[binding.actuator_id, 1]
    )
    assert np.isfinite(data.ctrl).all()


def test_shared_world_scene_matches_robot_frame_and_support_surfaces() -> None:
    scene = load_world_scene(SCENE_PATH)
    by_name = {entry["name"]: entry for entry in scene["cuboid"]}
    assert scene["frame_id"] == "base_Link"
    assert {"bin_bottom", "target_cube", "target_cube_01"} <= set(by_name)
    for table_name in ("left_table_top", "right_table_top"):
        table = by_name[table_name]
        table_top = table["pose"][2] + table["dims"][2] * 0.5
        assert table_top == pytest.approx(1.0)
    for cube_name in ("target_cube", "target_cube_01"):
        cube = by_name[cube_name]
        bin_bottom = by_name["bin_bottom"]
        cube_bottom = cube["pose"][2] - cube["dims"][2] * 0.5
        bin_floor_top = (
            bin_bottom["pose"][2] + bin_bottom["dims"][2] * 0.5
        )
        assert cube_bottom == pytest.approx(bin_floor_top)


def test_scene_is_composed_into_mujoco_model() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = load_model_with_scene(mujoco, MODEL_PATH, SCENE_PATH)
    assert model.opt.timestep == pytest.approx(0.002)
    for name in ("left_table_top", "right_table_top", "bin_bottom"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0
    for name in ("target_cube", "target_cube_01"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0


def test_apply_initial_joint_positions_sets_qpos_and_validates() -> None:
    mujoco, model, data = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    names = [
        "Joint1_L", "Joint2_L", "Joint3_L", "Joint4_L",
        "Joint1_R", "Joint2_R", "Joint3_R", "Joint4_R",
    ]
    positions = [-0.963, 1.546, 1.616, -2.047, -2.105, -1.443, 1.551, -2.064]
    apply_initial_joint_positions(model, data, by_name, names, positions)
    mujoco.mj_forward(model, data)
    for name, expected in zip(names, positions):
        assert data.qpos[by_name[name].qpos_address] == pytest.approx(expected)
        assert data.qvel[by_name[name].dof_address] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="unknown initial joint"):
        apply_initial_joint_positions(model, data, by_name, ["bad_joint"], [0.0])
    with pytest.raises(ValueError, match="outside"):
        apply_initial_joint_positions(model, data, by_name, ["Joint1_L"], [100.0])


def test_position_and_velocity_pd_torque_law() -> None:
    mujoco, model, data = load_model()
    bindings = resolve_joint_bindings(mujoco, model)
    by_name = {binding.name: binding for binding in bindings}
    binding = by_name["Joint7_L"]
    aid = binding.actuator_id
    kp = float(model.actuator_gainprm[aid, 0])
    kv = float(-model.actuator_biasprm[aid, 2])
    data.qpos[binding.qpos_address] = 0.10
    data.qvel[binding.dof_address] = 0.50

    # Unsaturated position + velocity error PD torque.
    unknown = set_position_targets(
        model, data, by_name, ["Joint7_L"], [0.11], velocities=[0.80]
    )
    assert unknown == []
    mujoco.mj_forward(model, data)
    expected = kp * (0.11 - 0.10) + kv * (0.80 - 0.50)
    assert data.actuator_force[aid] == pytest.approx(expected, abs=1.0e-5)

    # Omitting velocities resets desired velocity feedforward to zero.
    set_position_targets(model, data, by_name, ["Joint7_L"], [0.11])
    mujoco.mj_forward(model, data)
    assert model.actuator_biasprm[aid, 0] == pytest.approx(0.0)
    assert data.actuator_force[aid] == pytest.approx(
        kp * (0.11 - 0.10) - kv * 0.50, abs=1.0e-5
    )
