# gento_luna_mujoco_sim

This package is the minimal MuJoCo boundary for the official
`Gento Luna_V3.0_M6SLite_750_D405GA_Gripper` MJCF model. It deliberately does
not contain trajectory execution, WBC, force control, or task logic.

## ROS interface

| Kind | Relative name | Type | QoS / purpose |
| --- | --- | --- | --- |
| Publisher | `joint_states` | `sensor_msgs/msg/JointState` | Reliable, depth 10; all 34 scalar joints |
| Publisher | `clock` | `rosgraph_msgs/msg/Clock` | Best effort, depth 1; normally remapped to `/clock` |
| Publisher | `scene/object_states` | `gento_luna_interfaces/msg/SceneObjectStateArray` | Reliable, depth 10; dynamic cuboid poses in `base_Link` |
| Subscription | `joint_commands` | `sensor_msgs/msg/JointState` | Reliable, depth 1; position targets for actuated joints |
| Service | `reset_simulation` | `std_srvs/srv/Trigger` | Reset model state and hold its reset pose |
| Service | `set_simulated_attachment` | `gento_luna_interfaces/srv/UpdateObjectAttachment` | Attach/detach a cuboid at a Finger TCP |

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

The simulated attachment service accepts only the two Finger TCP body names.
It preserves the object's current relative transform at attach time, updates
the free joint after every physics step, and releases it back to MuJoCo physics
on detach. Resetting the simulation also clears every simulated attachment.
The planner uses a separate `update_object_attachment` service because its
collision-model update and MuJoCo's physical relationship must both succeed.

Launch arguments also include `namespace`, `params_file`, `model_path`,
`world_config`, the topic names, `reset_service`, `object_states_topic`, and
`simulated_attachment_service`.
