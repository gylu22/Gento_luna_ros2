# gento_luna_curobo

## Grasp planning corrections (no-wall validation)

The ROS `plan_grasp_motion` interface is retained. Its backend explicitly calls
public goalset IK and pose planning rather than the library `plan_grasp`: only
the active TCP receives the approach offset, while a held TCP keeps its measured
target. Cartesian insertion uses the full robot collision model, including both
fingers. Legacy `*_grasp_contact_links` parameters no longer disable whole-link
collision; target-object preparation remains the existing world-obstacle exclusion.
This exclusion is not pair-specific: other links versus that target still need
physical validation. Environment obstacles, especially bin_bottom, remain enabled.

Free-arm requests soft-rank up to `free_arm_plan_trials` successful plans by
mean squared joint excursion from the stage start. Inactive-arm contributions
use `free_arm_motion_weight`; no travel bound or workspace restriction is added.
This is best-of-N selection, NOT a new optimizer penalty, and does not guarantee
the arm stays in front of the body. Each selected result is cloned before solver
buffers are reused. Set trials=1 for the original single-result selection.

The returned insertion is a feasibility preview. The manipulation coordinator
replans insertion from measured state after successful approach execution.
Run `test/no_wall_grasp_smoke.py` with pt210 after sourcing the workspace; it
refuses scenes with bin walls, tests hold/free modes on the actual GPU, checks
MuJoCo bin penetration along sampled trajectories, and performs headless PD replay.
PD replay is diagnostic, not the ROS action execution/complete grasp acceptance test.

This package is the boundary between ROS 2 and the installed CuRobo v2
development package. The validated `config/gento_luna.yml` remains the source
of truth for CuRobo joint order and tool frames. The shared collision world is
installed by `gento_luna_description` as `config/world_scene.yml`.

The first migration stage provides:

- configuration validation without CUDA initialization;
- an explicit CuRobo-to-ROS joint-name map;
- a persistent `MotionPlanner` backend using the public CuRobo v2 API;
- joint-space, Finger-TCP pose, and ordered Cartesian planning entry points;
- a command-line smoke test.

Only `Arm_L_Finger_TCP` and `Arm_R_Finger_TCP` are planning targets.
`TCP_Link_L` and `TCP_Link_R` remain ordinary robot links and are not tool
frames.

It deliberately excludes WBC, force control, admittance, wrist F/T sensing,
and grasp task state machines.

The ROS Action server accepts joint-space plans and Finger-TCP plans. A
single-arm request targets one Finger TCP and lists the other in `hold_links`.
With `single_arm_posture_aware: true`, that sole hold entry selects the
inactive side but does not impose an exact Cartesian constraint. The planner
instead pins that arm in the explicit IK seeds, rejects candidates exceeding
`inactive_arm_max_delta_rad`, and ranks the remaining candidates using
inactive-arm, body, and head posture weights. A dual-arm request still supplies
both Finger TCP targets and uses ordinary multi-tool pose planning.

## ROS interface

The `curobo_planner_node` subscribes to the relative `joint_states` topic with
the sensor-data QoS profile and serves the relative `plan_whole_body` action.
Both names can be remapped by the launch file, and the node can be placed in a
robot namespace.

| Kind | Name | Type | Purpose |
| --- | --- | --- | --- |
| Subscription | `joint_states` | `sensor_msgs/msg/JointState` | Current complete planning state |
| Subscription | `scene/object_states` | `gento_luna_interfaces/msg/SceneObjectStateArray` | Dynamic obstacle poses in `base_Link` |
| Action | `plan_whole_body` | `gento_luna_interfaces/action/PlanWholeBody` | Collision-checked planning only |
| Action | `plan_cartesian_path` | `gento_luna_interfaces/action/PlanCartesianPath` | Ordered Cartesian path for one Finger TCP |
| Action | `plan_grasp_motion` | `gento_luna_interfaces/action/PlanGraspMotion` | Grasp selection, approach, and Cartesian insertion |
| Service | `update_object_attachment` | `gento_luna_interfaces/srv/UpdateObjectAttachment` | Finger-TCP payload lifecycle |

Runtime parameters are defined in `config/planner_params.yaml`. Parameters with
physical units use the `_m`, `_rad`, and `_sec` suffixes. The robot, world, and
joint-name-map file paths can still be overridden as ROS parameters.

Dynamic scene updates are deduplicated with
`scene_update_position_epsilon_m` and
`scene_update_orientation_epsilon_rad` before touching the GPU collision
checker. `attachment_lock_timeout_sec` lets an attachment service wait through
one short scene update while still returning `planner is busy` during a real
planning request.

The current single-problem configuration explicitly uses 32 IK seeds and 4
TrajOpt seeds with `random_seed: 123`. CuRobo v2 ranks IK candidates against
the current state, uses the selected IK solutions as `seed_config`, and builds
linear or graph-based `seed_traj` trajectories before TrajOpt. The node logs
the effective seed counts at startup and validates the final trajectory with
Finger-TCP forward kinematics before reporting success.

`plan_cartesian_path` excludes the measured start pose from its waypoint list.
It tracks the requested Finger TCP through one to
`maximum_cartesian_waypoints` poses. The other Finger TCP is untracked, so its
arm may move for collision avoidance while still participating in whole-robot
collision checking. `cartesian_outer_iterations` limits the initial
solve/check passes, and path and final tolerances are separate.

`PlanCartesianPath` and `PlanGraspMotion` accept `hold_inactive_arm` (default
false). True tracks the other TCP at the start of each phase; false leaves it
free while keeping all robot collision geometry and output joints. Waypoint
requests use the updated CuRobo `GoalToolPose.tool_frames` subset API in free
mode, and both TCPs in hold mode. With `track_orientation=false`, Cartesian
hold constrains position only. This option does not alter `PlanWholeBody`.

`plan_grasp_motion` accepts up to `maximum_grasp_candidates` poses for one
Finger TCP. CuRobo ranks reachable IK candidates against the measured start,
plans a collision-checked approach, and then plans the constrained insertion.
Only the selected side's configured finger links are allowed to contact during
selection and insertion. The other Finger TCP is likewise untracked rather
than fixed at its start pose. The result intentionally has no lift trajectory: the
caller must execute both phases, close/attach the object in MuJoCo and CuRobo,
then request a payload-aware lift through `plan_cartesian_path`.

Each request now emits a reproducible planning baseline to the node log:

- request ID, goal type, start source, and configured attempt limit;
- for pose requests, start and target poses plus Cartesian deltas for both
  Finger TCPs;
- effective IK/TrajOpt seed counts in action feedback;
- CuRobo trajectory source, solver/total/timeopt times, and graph telemetry;
- trajectory point count, duration, and per-joint maximum/endpoint travel;
- trajectory start error and terminal joint/FK error.

`minimum_trajectory_motion_rad` rejects a near-stationary result only when the
requested joint or TCP target is outside its accepted tolerance. Set it to
zero to disable that guard. `trajectory_start_tolerance_rad` and
`joint_goal_tolerance_rad` control the corresponding boundary checks.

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
ros2 run gento_luna_curobo plan_cartesian_client \
  --tool-frame Arm_L_Finger_TCP \
  --waypoint X1 Y1 Z1 QW1 QX1 QY1 QZ1 \
  --waypoint X2 Y2 Z2 QW2 QX2 QY2 QZ2
```

`plan_pose_client` accepts `--left-pose`, `--right-pose`, or both. An omitted
Finger TCP is added to `hold_links`. With the default posture-aware policy it
becomes the inactive arm posture preference; set `single_arm_posture_aware` to
false to restore exact Cartesian hold behavior.

The single-arm policy parameters are:

- `single_arm_ik_candidates`: explicit IK candidate count, no greater than
  `num_ik_seeds`;
- `inactive_arm_max_delta_rad`: candidate and complete-trajectory safety bound;
- `inactive_arm_distance_weight`, `body_distance_weight`, and
  `head_distance_weight`: weighted joint-distance ranking terms;
- `posture_aware_pose_fallback`: use active-tool pose planning if the selected
  IK endpoint cannot be connected by `plan_cspace`.

Launch arguments include `namespace`, `params_file`, `world_config`,
`joint_states_topic`, `object_states_topic`, `planning_action`,
`cartesian_planning_action`, `grasp_planning_action`, `attachment_service`,
and `use_sim_time`. The adapter
validates `frame_id: base_Link`
and converts neutral list-form cuboids to CuRobo v2's name-keyed scene schema;
MuJoCo-only physics fields are intentionally omitted from that projection.

Pass `--warmup` only when CUDA graph warmup is desired. To start without a
world, construct `CuroboBackend` with `world_config=None`; the ROS node defaults
to the shared collision scene.

The attachment service accepts only `Arm_L_Finger_TCP` and
`Arm_R_Finger_TCP`. Attached cuboids are replaced by eight conservative
payload spheres on a fixed extra link under the selected TCP, and the original
world obstacle is disabled until detach/restore. Gripper closure and force
control are intentionally outside this stage.
