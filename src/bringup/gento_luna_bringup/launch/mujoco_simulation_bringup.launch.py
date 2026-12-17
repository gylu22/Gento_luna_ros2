"""Bring up the complete Gento Luna MuJoCo planning and execution stack."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Start simulation, TF, CuRobo planning, and trajectory execution."""
    description_share = Path(
        get_package_share_directory("gento_luna_description")
    )
    simulation_share = Path(
        get_package_share_directory("gento_luna_mujoco_sim")
    )
    planner_share = Path(get_package_share_directory("gento_luna_curobo"))
    executor_share = Path(
        get_package_share_directory("gento_luna_trajectory_executor")
    )
    wbc_share = Path(get_package_share_directory("gento_luna_wbc"))
    manipulation_share = Path(
        get_package_share_directory("gento_luna_manipulation")
    )

    default_model = (
        description_share
        / "MJCF"
        / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
    )
    default_world = description_share / "config" / "world_scene.yml"
    robot_description = (
        description_share / "urdf" / "gento_luna.urdf"
    ).read_text(encoding="utf-8")

    namespace = LaunchConfiguration("namespace")
    use_sim_time = LaunchConfiguration("use_sim_time")
    enable_viewer = LaunchConfiguration("enable_viewer")
    use_rviz = LaunchConfiguration("use_rviz")
    model_path = LaunchConfiguration("model_path")
    world_config = LaunchConfiguration("world_config")
    mujoco_params_file = LaunchConfiguration("mujoco_params_file")
    planner_params_file = LaunchConfiguration("planner_params_file")
    executor_params_file = LaunchConfiguration("executor_params_file")
    use_wbc = LaunchConfiguration("use_wbc")
    wbc_params_file = LaunchConfiguration("wbc_params_file")
    joint_states_topic = LaunchConfiguration("joint_states_topic")
    joint_commands_topic = LaunchConfiguration("joint_commands_topic")
    planning_action = LaunchConfiguration("planning_action")
    cartesian_planning_action = LaunchConfiguration("cartesian_planning_action")
    grasp_planning_action = LaunchConfiguration("grasp_planning_action")
    trajectory_action = LaunchConfiguration("trajectory_action")
    grasp_action = LaunchConfiguration("grasp_action")
    place_action = LaunchConfiguration("place_action")
    dual_arm_action = LaunchConfiguration("dual_arm_action")
    reset_service = LaunchConfiguration("reset_service")
    object_states_topic = LaunchConfiguration("object_states_topic")
    tipping_topic = LaunchConfiguration("tipping_topic")
    attachment_service = LaunchConfiguration("attachment_service")
    simulated_attachment_service = LaunchConfiguration(
        "simulated_attachment_service"
    )
    enable_com_support = LaunchConfiguration("enable_com_support")
    enable_auto_grasp_candidates = LaunchConfiguration(
        "enable_auto_grasp_candidates"
    )
    grasp_templates_file = LaunchConfiguration("grasp_templates_file")

    mujoco_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(simulation_share / "launch" / "mujoco_sim.launch.py")
        ),
        launch_arguments={
            "namespace": namespace,
            "params_file": mujoco_params_file,
            "model_path": model_path,
            "world_config": world_config,
            "enable_viewer": enable_viewer,
            "joint_states_topic": joint_states_topic,
            "joint_commands_topic": joint_commands_topic,
            "clock_topic": "/clock",
            "reset_service": reset_service,
            "object_states_topic": object_states_topic,
            "tipping_topic": tipping_topic,
            "simulated_attachment_service": simulated_attachment_service,
        }.items(),
    )
    planner_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(planner_share / "launch" / "planner.launch.py")
        ),
        launch_arguments={
            "namespace": namespace,
            "params_file": planner_params_file,
            "world_config": world_config,
            "joint_states_topic": joint_states_topic,
            "planning_action": planning_action,
            "cartesian_planning_action": cartesian_planning_action,
            "grasp_planning_action": grasp_planning_action,
            "object_states_topic": object_states_topic,
            "attachment_service": attachment_service,
            "use_sim_time": use_sim_time,
            "enable_com_support": enable_com_support,
        }.items(),
    )
    executor_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(executor_share / "launch" / "trajectory_executor.launch.py")
        ),
        condition=UnlessCondition(use_wbc),
        launch_arguments={
            "namespace": namespace,
            "params_file": executor_params_file,
            "joint_states_topic": joint_states_topic,
            "joint_commands_topic": joint_commands_topic,
            "tipping_topic": tipping_topic,
            "action_name": trajectory_action,
            "use_sim_time": use_sim_time,
        }.items(),
    )
    wbc_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(wbc_share / "launch" / "wbc_controller.launch.py")
        ),
        condition=IfCondition(use_wbc),
        launch_arguments={
            "namespace": namespace,
            "params_file": wbc_params_file,
            "joint_states_topic": joint_states_topic,
            "joint_commands_topic": joint_commands_topic,
            "tipping_topic": tipping_topic,
            "action_name": trajectory_action,
            "use_sim_time": use_sim_time,
        }.items(),
    )
    manipulation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(manipulation_share / "launch" / "grasp_simulation.launch.py")
        ),
        launch_arguments={
            "namespace": namespace,
            "use_sim_time": use_sim_time,
            "enable_auto_grasp_candidates": enable_auto_grasp_candidates,
            "grasp_templates_file": grasp_templates_file,
            "grasp_action": grasp_action,
            "place_action": place_action,
            "dual_arm_action": dual_arm_action,
            "planning_action": planning_action,
            "grasp_planning_action": grasp_planning_action,
            "cartesian_planning_action": cartesian_planning_action,
            "trajectory_action": trajectory_action,
            "object_states_topic": object_states_topic,
            "planner_attachment_service": attachment_service,
            "simulated_attachment_service": simulated_attachment_service,
        }.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "namespace",
                default_value="",
                description="ROS namespace shared by the simulation stack.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                description="Use MuJoCo's /clock as the ROS time source.",
            ),
            DeclareLaunchArgument(
                "enable_viewer",
                default_value="false",
                description="Open the passive MuJoCo viewer.",
            ),
            DeclareLaunchArgument(
                "enable_com_support",
                default_value="true",
                description="Enable CuRobo 2D center-of-mass support-region constraint.",
            ),
            DeclareLaunchArgument(
                "enable_auto_grasp_candidates",
                default_value="true",
                description="Enable automatic multi-candidate grasp generation from scene/object_states.",
            ),
            DeclareLaunchArgument(
                "grasp_templates_file",
                default_value=str(
                    manipulation_share / "config" / "grasp_templates.yaml"
                ),
                description="YAML file defining per-object grasp templates for auto-generation.",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="false",
                description="Start RViz with the description configuration.",
            ),
            DeclareLaunchArgument(
                "use_wbc",
                default_value="false",
                description="Use acceleration-level QP-WBC instead of open-loop trajectory executor.",
            ),
            DeclareLaunchArgument(
                "wbc_params_file",
                default_value=str(wbc_share / "config" / "wbc_params.yaml"),
                description="Parameter YAML file for wbc_controller_node.",
            ),
            DeclareLaunchArgument("model_path", default_value=str(default_model)),
            DeclareLaunchArgument("world_config", default_value=str(default_world)),
            DeclareLaunchArgument(
                "mujoco_params_file",
                default_value=str(
                    simulation_share / "config" / "mujoco_sim_params.yaml"
                ),
            ),
            DeclareLaunchArgument(
                "planner_params_file",
                default_value=str(planner_share / "config" / "planner_params.yaml"),
            ),
            DeclareLaunchArgument(
                "executor_params_file",
                default_value=str(executor_share / "config" / "executor_params.yaml"),
            ),
            DeclareLaunchArgument("joint_states_topic", default_value="joint_states"),
            DeclareLaunchArgument(
                "joint_commands_topic", default_value="joint_commands"
            ),
            DeclareLaunchArgument("planning_action", default_value="plan_whole_body"),
            DeclareLaunchArgument(
                "cartesian_planning_action", default_value="plan_cartesian_path"
            ),
            DeclareLaunchArgument(
                "grasp_planning_action", default_value="plan_grasp_motion"
            ),
            DeclareLaunchArgument(
                "trajectory_action", default_value="follow_joint_trajectory"
            ),
            DeclareLaunchArgument("grasp_action", default_value="grasp_object"),
            DeclareLaunchArgument("place_action", default_value="place_object"),
            DeclareLaunchArgument(
                "dual_arm_action", default_value="dual_arm_pick_place"
            ),
            DeclareLaunchArgument("reset_service", default_value="reset_simulation"),
            DeclareLaunchArgument(
                "object_states_topic", default_value="scene/object_states"
            ),
            DeclareLaunchArgument(
                "tipping_topic", default_value="base/tipping_detected"
            ),
            DeclareLaunchArgument(
                "attachment_service", default_value="update_object_attachment"
            ),
            DeclareLaunchArgument(
                "simulated_attachment_service",
                default_value="set_simulated_attachment",
            ),
            mujoco_launch,
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                namespace=namespace,
                output="screen",
                parameters=[
                    {
                        "robot_description": robot_description,
                        "use_sim_time": ParameterValue(
                            use_sim_time, value_type=bool
                        ),
                    }
                ],
                remappings=[("joint_states", joint_states_topic)],
            ),
            planner_launch,
            executor_launch,
            wbc_launch,
            manipulation_launch,
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                namespace=namespace,
                output="screen",
                arguments=[
                    "-d",
                    str(description_share / "rviz" / "gento_luna.rviz"),
                ],
                parameters=[
                    {
                        "use_sim_time": ParameterValue(
                            use_sim_time, value_type=bool
                        )
                    }
                ],
                condition=IfCondition(use_rviz),
            ),
        ]
    )
