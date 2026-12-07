# gento_luna_mujoco_sim

This package is the minimal MuJoCo boundary for the official
`Gento Luna_V3.0_M6SLite_750_D405GA_Gripper` MJCF model. It deliberately does
not contain trajectory execution, WBC, force control, or task logic.

## ROS interface

| Kind | Relative name | Type | QoS / purpose |
| --- | --- | --- | --- |
| Publisher | `joint_states` | `sensor_msgs/msg/JointState` | Reliable, depth 10; all 34 scalar joints |
| Publisher | `clock` | `rosgraph_msgs/msg/Clock` | Best effort, depth 1; normally remapped to `/clock` |
| Subscription | `joint_commands` | `sensor_msgs/msg/JointState` | Reliable, depth 1; position targets for actuated joints |
| Service | `reset_simulation` | `std_srvs/srv/Trigger` | Reset model state and hold its reset pose |

The command input has a wall-time timeout. When it expires, the node replaces
the old targets with the current positions instead of continuing stale motion.
Unknown or passive joints are ignored with a warning, and actuator limits are
enforced.

## Runtime

MuJoCo must be installed in the active Python environment. The executable uses
`#!/usr/bin/env python3`, so activate `pt210` before launching:

```bash
conda activate pt210
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch gento_luna_mujoco_sim mujoco_sim.launch.py
```

Set `enable_viewer:=true` to open the MuJoCo viewer. The node composes
`gento_luna_description/config/world_scene.yml` with the checked-in robot MJCF
at startup. Static cuboids become fixed box geoms, dynamic cuboids become
free-joint bodies, and the YAML physics/ground settings override the MJCF
defaults. The source MJCF is not rewritten.

Launch arguments also include `namespace`, `params_file`, `model_path`,
`world_config`, the three topic names, and `reset_service`.
