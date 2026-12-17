"""Launch the Gento Luna acceleration-level QP-WBC controller."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start a namespace- and remapping-friendly QP-WBC controller node."""
    share = Path(get_package_share_directory("gento_luna_wbc"))
    namespace = LaunchConfiguration("namespace")
    params_file = LaunchConfiguration("params_file")
    joint_states_topic = LaunchConfiguration("joint_states_topic")
    joint_commands_topic = LaunchConfiguration("joint_commands_topic")
    tipping_topic = LaunchConfiguration("tipping_topic")
    action_name = LaunchConfiguration("action_name")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument(
                "params_file",
                default_value=str(share / "config" / "wbc_params.yaml"),
            ),
            DeclareLaunchArgument("joint_states_topic", default_value="joint_states"),
            DeclareLaunchArgument(
                "joint_commands_topic", default_value="joint_commands"
            ),
            DeclareLaunchArgument(
                "tipping_topic", default_value="base/tipping_detected"
            ),
            DeclareLaunchArgument(
                "action_name", default_value="follow_joint_trajectory"
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            Node(
                package="gento_luna_wbc",
                executable="wbc_controller_node",
                name="wbc_controller_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                    },
                ],
                remappings=[
                    ("joint_states", joint_states_topic),
                    ("joint_commands", joint_commands_topic),
                    ("base/tipping_detected", tipping_topic),
                    ("follow_joint_trajectory", action_name),
                ],
            ),
        ]
    )
