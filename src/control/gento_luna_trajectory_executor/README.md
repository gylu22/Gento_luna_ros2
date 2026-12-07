# gento_luna_trajectory_executor

This package is the simulation-only trajectory execution boundary between
CuRobo plans and the MuJoCo position-command bridge. It does not implement WBC,
force control, admittance, hardware drivers, or gripper task logic.

## ROS interface

| Kind | Relative name | Type | Purpose |
| --- | --- | --- | --- |
| Subscription | `joint_states` | `sensor_msgs/msg/JointState` | MuJoCo state feedback |
| Publisher | `joint_commands` | `sensor_msgs/msg/JointState` | 22-joint position targets |
| Action | `follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` | Validated trajectory execution |

The executor requires exactly the 22 CuRobo active joints in every trajectory.
It checks URDF limits, start error, path and goal tolerances, state freshness,
cancellation, and simulation-clock progress. Wheels and gripper actuators are
not commanded by this package.

## Runtime

```bash
conda activate pt210
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch gento_luna_mujoco_sim mujoco_sim.launch.py
ros2 launch gento_luna_trajectory_executor trajectory_executor.launch.py
ros2 run gento_luna_trajectory_executor executor_smoke_test \
  --joint Joint1_L --delta 0.05 --duration 1.0

ros2 run gento_luna_trajectory_executor plan_and_execute_client \
  --left-pose \
  0.257000480 1.135048107 1.316496003 \
  0.000051837 0.999999999 0.000007347 -0.000009183 \
  --time-scale 10.0
```

`--left-pose` and `--right-pose` are absolute Finger-TCP poses in `base_Link`,
ordered as `x y z qw qx qy qz`. Supply either side or both sides. When only one
side is supplied, the omitted side selects the inactive arm. With the planner's
default posture-aware policy, its joints are biased toward the current posture
and bounded by `inactive_arm_max_delta_rad` rather than enforcing an exact TCP
hold.
The example targets a point 0.15 m forward from the zero-configuration left TCP
pose. Reset or restart MuJoCo before using the example. For an arbitrary robot
state, first obtain its current FK pose and choose a nearby reachable target.
`--time-scale` slows the time-optimal CuRobo trajectory while scaling velocity
and acceleration consistently; it defaults to `10.0` for visible simulation.

The launch file supports `namespace`, `params_file`, `joint_states_topic`,
`joint_commands_topic`, `action_name`, and `use_sim_time`.
