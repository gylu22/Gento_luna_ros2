"""Launch the minimal Gento Luna MuJoCo simulation bridge."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start a namespace- and remapping-friendly MuJoCo node."""
    simulation_share = Path(
        get_package_share_directory("gento_luna_mujoco_sim")
    )
    description_share = Path(
        get_package_share_directory("gento_luna_description")
    )
    default_model = (
        description_share
        / "MJCF"
        / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
    )
    default_world = description_share / "config" / "world_scene.yml"

    namespace = LaunchConfiguration("namespace")
    params_file = LaunchConfiguration("params_file")
    model_path = LaunchConfiguration("model_path")
    world_config = LaunchConfiguration("world_config")
    enable_viewer = LaunchConfiguration("enable_viewer")
    joint_states_topic = LaunchConfiguration("joint_states_topic")
    joint_commands_topic = LaunchConfiguration("joint_commands_topic")
    clock_topic = LaunchConfiguration("clock_topic")
    reset_service = LaunchConfiguration("reset_service")
    object_states_topic = LaunchConfiguration("object_states_topic")
    tipping_topic = LaunchConfiguration("tipping_topic")
    simulated_attachment_service = LaunchConfiguration(
        "simulated_attachment_service"
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "namespace",
                default_value="",
                description="ROS namespace for this robot instance.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=str(
                    simulation_share / "config" / "mujoco_sim_params.yaml"
                ),
                description="MuJoCo simulation parameter YAML file.",
            ),
            DeclareLaunchArgument(
                "model_path",
                default_value=str(default_model),
                description="Absolute path to the Gento Luna MJCF model.",
            ),
            DeclareLaunchArgument(
                "world_config",
                default_value=str(default_world),
                description="Shared collision and MuJoCo world YAML file.",
            ),
            DeclareLaunchArgument(
                "enable_viewer",
                default_value="false",
                description="Open the passive MuJoCo viewer.",
            ),
            DeclareLaunchArgument(
                "joint_states_topic", default_value="joint_states"
            ),
            DeclareLaunchArgument(
                "joint_commands_topic", default_value="joint_commands"
            ),
            DeclareLaunchArgument("clock_topic", default_value="/clock"),
            DeclareLaunchArgument(
                "reset_service", default_value="reset_simulation"
            ),
            DeclareLaunchArgument(
                "object_states_topic", default_value="scene/object_states"
            ),
            DeclareLaunchArgument(
                "tipping_topic", default_value="base/tipping_detected"
            ),
            DeclareLaunchArgument(
                "simulated_attachment_service",
                default_value="set_simulated_attachment",
            ),
            Node(
                package="gento_luna_mujoco_sim",
                executable="mujoco_sim_node",
                name="mujoco_sim_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "model_path": model_path,
                        "world_config": world_config,
                        "enable_viewer": ParameterValue(
                            enable_viewer, value_type=bool
                        ),
                    },
                ],
                remappings=[
                    ("joint_states", joint_states_topic),
                    ("joint_commands", joint_commands_topic),
                    ("clock", clock_topic),
                    ("reset_simulation", reset_service),
                    ("scene/object_states", object_states_topic),
                    ("base/tipping_detected", tipping_topic),
                    (
                        "set_simulated_attachment",
                        simulated_attachment_service,
                    ),
                ],
            ),
        ]
    )
