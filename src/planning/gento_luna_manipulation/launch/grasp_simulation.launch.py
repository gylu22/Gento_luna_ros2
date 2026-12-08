"""Launch the MuJoCo-only grasp task coordinator."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start the grasp coordinator with remappable relative interfaces."""
    share = Path(get_package_share_directory("gento_luna_manipulation"))
    namespace = LaunchConfiguration("namespace")
    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    grasp_action = LaunchConfiguration("grasp_action")
    grasp_planning_action = LaunchConfiguration("grasp_planning_action")
    cartesian_planning_action = LaunchConfiguration(
        "cartesian_planning_action"
    )
    trajectory_action = LaunchConfiguration("trajectory_action")
    planner_attachment_service = LaunchConfiguration(
        "planner_attachment_service"
    )
    simulated_attachment_service = LaunchConfiguration(
        "simulated_attachment_service"
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument(
                "params_file",
                default_value=str(share / "config" / "manipulation_sim.yaml"),
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "grasp_action", default_value="grasp_object"
            ),
            DeclareLaunchArgument(
                "grasp_planning_action", default_value="plan_grasp_motion"
            ),
            DeclareLaunchArgument(
                "cartesian_planning_action",
                default_value="plan_cartesian_path",
            ),
            DeclareLaunchArgument(
                "trajectory_action", default_value="follow_joint_trajectory"
            ),
            DeclareLaunchArgument(
                "planner_attachment_service",
                default_value="update_object_attachment",
            ),
            DeclareLaunchArgument(
                "simulated_attachment_service",
                default_value="set_simulated_attachment",
            ),
            Node(
                package="gento_luna_manipulation",
                executable="grasp_task_coordinator_node",
                name="grasp_task_coordinator_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "use_sim_time": ParameterValue(
                            use_sim_time, value_type=bool
                        )
                    },
                ],
                remappings=[
                    ("grasp_object", grasp_action),
                    ("plan_grasp_motion", grasp_planning_action),
                    ("plan_cartesian_path", cartesian_planning_action),
                    ("follow_joint_trajectory", trajectory_action),
                    ("update_object_attachment", planner_attachment_service),
                    ("set_simulated_attachment", simulated_attachment_service),
                ],
            ),
        ]
    )
