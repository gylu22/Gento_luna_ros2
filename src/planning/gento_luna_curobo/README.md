# gento_luna_curobo

This package is the boundary between ROS 2 and the installed CuRobo v2
development package. The validated `config/gento_luna.yml` remains the source
of truth for CuRobo joint order and tool frames.

The first migration stage provides:

- configuration validation without CUDA initialization;
- an explicit CuRobo-to-ROS joint-name map;
- a persistent `MotionPlanner` backend using the public CuRobo v2 API;
- joint-space and dual finger-TCP pose planning entry points;
- a command-line smoke test.

Only `Arm_L_Finger_TCP` and `Arm_R_Finger_TCP` are planning targets.
`TCP_Link_L` and `TCP_Link_R` remain ordinary robot links and are not tool
frames.

It deliberately excludes WBC, force control, admittance, wrist F/T sensing,
grasp task state machines, and partial/single-tool tracking policy.

The ROS Action server accepts joint-space plans and Finger-TCP plans. A
single-arm request must target one Finger TCP and list the other one in
`hold_links`. A dual-arm request supplies both Finger TCP targets. This keeps
single-arm behavior explicit without reaching into CuRobo's internal solvers.

## ROS interface

The `curobo_planner_node` subscribes to the relative `joint_states` topic with
the sensor-data QoS profile and serves the relative `plan_whole_body` action.
Both names can be remapped by the launch file, and the node can be placed in a
robot namespace.

| Kind | Name | Type | Purpose |
| --- | --- | --- | --- |
| Subscription | `joint_states` | `sensor_msgs/msg/JointState` | Current complete planning state |
| Action | `plan_whole_body` | `gento_luna_interfaces/action/PlanWholeBody` | Collision-checked planning only |

Runtime parameters are defined in `config/planner_params.yaml`. Parameters with
physical units use the `_m`, `_rad`, and `_sec` suffixes. The robot, world, and
joint-name-map file paths can still be overridden as ROS parameters.

The current single-problem configuration explicitly uses 32 IK seeds and 4
TrajOpt seeds with `random_seed: 123`. CuRobo v2 ranks IK candidates against
the current state, uses the selected IK solutions as `seed_config`, and builds
linear or graph-based `seed_traj` trajectories before TrajOpt. The node logs
the effective seed counts at startup and validates the final trajectory with
Finger-TCP forward kinematics before reporting success.

The robot YAML uses `package://gento_luna_description/...` resource URIs. The
adapter resolves them through the ament index and passes absolute installed
paths to CuRobo; ordinary relative paths would instead resolve against CuRobo's
built-in asset directory.

After building and sourcing the workspace in the `pt210` environment:

```bash
ros2 run gento_luna_curobo curobo_smoke_test --validate-only
ros2 run gento_luna_curobo curobo_smoke_test --joint Joint1_L --delta 0.05
ros2 run gento_luna_curobo curobo_smoke_test --mode single-left --delta 0.01
ros2 run gento_luna_curobo curobo_smoke_test --mode dual --delta 0.01
ros2 launch gento_luna_curobo planner.launch.py
ros2 run gento_luna_curobo plan_joint_client --joint Joint1_L --delta 0.05
ros2 run gento_luna_curobo plan_pose_client \
  --left-pose X Y Z QW QX QY QZ
```

`plan_pose_client` accepts `--left-pose`, `--right-pose`, or both. An omitted
Finger TCP is added to `hold_links` and keeps its start-state pose.

Launch arguments include `namespace`, `params_file`, `joint_states_topic`,
`planning_action`, and `use_sim_time`.

Pass `--warmup` only when CUDA graph warmup is desired. An empty
`world_scene.yml` intentionally starts the planner without world obstacles.
