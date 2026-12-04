from pathlib import Path

from gento_luna_curobo.config import (
    load_joint_name_map,
    load_robot_contract,
    scene_config_or_none,
)


PACKAGE = Path(__file__).resolve().parents[1]


def test_robot_contract_matches_validated_configuration():
    contract = load_robot_contract(PACKAGE / "config" / "gento_luna.yml")
    assert contract.base_link == "base_Link"
    assert len(contract.joint_names) == 22
    assert contract.tool_frames == (
        "Arm_L_Finger_TCP",
        "Arm_R_Finger_TCP",
    )
    assert contract.urdf_path.name == "gento_luna.urdf"
    assert contract.urdf_path.parent.name == "urdf"
    assert contract.asset_root_path.name == "share"
    assert contract.robot_data["kinematics"]["urdf_path"] == str(
        contract.urdf_path
    )
    assert len(contract.default_joint_position) == len(contract.joint_names)


def test_joint_name_map_is_bidirectional_and_unique():
    contract = load_robot_contract(PACKAGE / "config" / "gento_luna.yml")
    mapping = load_joint_name_map(PACKAGE / "config" / "joint_name_map.yml", contract)
    ros_names = mapping.to_ros(contract.joint_names)
    assert "Gento_Luna_Leg_J1_Joint" in ros_names
    assert mapping.to_curobo(ros_names) == list(contract.joint_names)
    assert ros_names == list(contract.joint_names)


def test_empty_world_scene_disables_world_model():
    assert scene_config_or_none(PACKAGE / "config" / "world_scene.yml") is None
