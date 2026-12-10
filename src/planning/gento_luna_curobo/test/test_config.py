from pathlib import Path

import yaml

from gento_luna_curobo.config import (
    ConfigurationError,
    load_curobo_scene,
    load_joint_name_map,
    load_robot_contract,
)
import pytest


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


def test_robot_contract_rejects_collision_links_without_spheres(tmp_path):
    source = PACKAGE / "config" / "gento_luna.yml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["kinematics"]["collision_spheres"].pop("base_Link")
    invalid = tmp_path / "missing_collision_spheres.yml"
    invalid.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="missing spheres=.*base_Link"):
        load_robot_contract(invalid)


def test_joint_name_map_is_bidirectional_and_unique():
    contract = load_robot_contract(PACKAGE / "config" / "gento_luna.yml")
    mapping = load_joint_name_map(PACKAGE / "config" / "joint_name_map.yml", contract)
    ros_names = mapping.to_ros(contract.joint_names)
    assert "Gento_Luna_Leg_J1_Joint" in ros_names
    assert mapping.to_curobo(ros_names) == list(contract.joint_names)
    assert ros_names == list(contract.joint_names)


WORLD_SCENE = (
    PACKAGE.parents[1]
    / "description"
    / "gento_luna_description"
    / "config"
    / "world_scene.yml"
)


def test_world_scene_is_converted_to_curobo_schema():
    scene = load_curobo_scene(WORLD_SCENE, "base_Link")
    assert set(scene) == {"cuboid"}
    source = yaml.safe_load(WORLD_SCENE.read_text())
    assert set(scene["cuboid"]) == {item["name"] for item in source["cuboid"]}
    assert scene["cuboid"]["target_cube"]["dims"] == [0.06, 0.06, 0.06]
    assert scene["cuboid"]["target_cube"]["pose"][:3] == [0.80, 0.20, 0.73]
    assert set(scene["cuboid"]["left_table_top"]) == {"dims", "pose"}
    assert scene["cuboid"]["bin_bottom"]["pose"][3:] == [1.0, 0.0, 0.0, 0.0]


def test_world_scene_rejects_the_removed_base_footprint_frame():
    with pytest.raises(ConfigurationError, match="base_link"):
        load_curobo_scene(WORLD_SCENE, "base_footprint")
