# gento_luna_bringup

This package contains system-level launch composition for Gento Luna. It does
not own planning, control, simulation, or robot-description logic.

## MuJoCo simulation stack

`mujoco_simulation_bringup.launch.py` starts:

- `mujoco_sim_node` as the only `joint_states` source;
- `robot_state_publisher` for the URDF TF tree;
- `curobo_planner_node` for collision-checked planning;
- `trajectory_executor_node` for simulation trajectory execution;
- `grasp_task_coordinator_node` for the simulation grasp transaction;
- optional RViz and the optional passive MuJoCo viewer.

Activate `pt210` before sourcing ROS so the Python nodes can import CuRobo and
MuJoCo:

```bash
conda activate pt210
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch gento_luna_bringup mujoco_simulation_bringup.launch.py \
  enable_viewer:=true
```

The launch defaults to `use_sim_time:=true`. All robot-specific topics,
actions, and services are relative and share the optional `namespace`; only
`/clock` remains global. `world_config` is passed to both MuJoCo and CuRobo so
they start from the same scene geometry.

MuJoCo publishes dynamic object poses on `scene/object_states`. Planning-side
collision attachment uses `update_object_attachment`, while MuJoCo physical
attachment uses `set_simulated_attachment`; a task coordinator must call both
services around a grasp. The included coordinator exposes the relative
`grasp_object` action and owns preparation, recovery, attachment, and lift.
All interface names are launch arguments and remain relative for namespace
support.

Do not include `gento_luna_description/display.launch.py` in this stack: that
display launch also creates a joint-state publisher, which would conflict with
MuJoCo.
