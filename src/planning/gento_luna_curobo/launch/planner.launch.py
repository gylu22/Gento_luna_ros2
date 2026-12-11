"""Launch the Gento Luna CuRobo planning action server."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start a namespace- and remapping-friendly planner node."""
    package_share = Path(get_package_share_directory("gento_luna_curobo"))
    description_share = Path(
        get_package_share_directory("gento_luna_description")
    )
    namespace = LaunchConfiguration("namespace")
    params_file = LaunchConfiguration("params_file")
    world_config = LaunchConfiguration("world_config")
    joint_states_topic = LaunchConfiguration("joint_states_topic")
    planning_action = LaunchConfiguration("planning_action")
    cartesian_planning_action = LaunchConfiguration("cartesian_planning_action")
    grasp_planning_action = LaunchConfiguration("grasp_planning_action")
    object_states_topic = LaunchConfiguration("object_states_topic")
    attachment_service = LaunchConfiguration("attachment_service")
    use_sim_time = LaunchConfiguration("use_sim_time")
    enable_com_support = LaunchConfiguration("enable_com_support")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "namespace",
                default_value="",
                description="ROS namespace for this robot instance.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=str(package_share / "config" / "planner_params.yaml"),
                description="Planner parameter YAML file.",
            ),
            DeclareLaunchArgument(
                "world_config",
                default_value=str(description_share / "config" / "world_scene.yml"),
                description="Shared collision-world YAML file.",
            ),
            DeclareLaunchArgument(
                "joint_states_topic",
                default_value="joint_states",
                description="Joint-state input topic, relative names are recommended.",
            ),
            DeclareLaunchArgument(
                "planning_action",
                default_value="plan_whole_body",
                description="Whole-body planning action name.",
            ),
            DeclareLaunchArgument(
                "cartesian_planning_action",
                default_value="plan_cartesian_path",
                description="Cartesian waypoint planning action name.",
            ),
            DeclareLaunchArgument(
                "grasp_planning_action",
                default_value="plan_grasp_motion",
                description="Grasp approach and insertion planning action name.",
            ),
            DeclareLaunchArgument(
                "object_states_topic", default_value="scene/object_states"
            ),
            DeclareLaunchArgument(
                "attachment_service", default_value="update_object_attachment"
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use the clock topic as the ROS time source.",
            ),
            DeclareLaunchArgument(
                "enable_com_support",
                default_value="true",
                description="Enable CuRobo 2D center-of-mass support-region constraint.",
            ),
            Node(
                package="gento_luna_curobo",
                executable="curobo_planner_node",
                name="curobo_planner_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                        "world_config": world_config,
                        "enable_com_support": ParameterValue(
                            enable_com_support, value_type=bool
                        ),
                    },
                ],
                remappings=[
                    ("joint_states", joint_states_topic),
                    ("plan_whole_body", planning_action),
                    ("plan_cartesian_path", cartesian_planning_action),
                    ("plan_grasp_motion", grasp_planning_action),
                    ("scene/object_states", object_states_topic),
                    ("update_object_attachment", attachment_service),
                ],
            )
        ]
    )
