# gento_luna_manipulation

Approach execution must satisfy `approach_goal_tolerance_rad` (default 0.02).
The preview insertion returned by grasp planning is not executed blindly:
after approach succeeds, `plan_cartesian_path` is called with `use_current_state`
and the selected grasp pose. A failed replan stops before closing the gripper.
Final insertion tolerances are configurable separately from path tolerances.

## Gripper execution and contact-gated attachment

The task opens the selected gripper before preparing/planning the grasp, executes
approach and insertion, closes the gripper, then attempts simulation attachment.
Opening must reach its target; closing may reach or stall, but neither outcome
alone confirms a grasp. MuJoCo independently requires sustained contact of both
fingers with the named object before accepting attachment. Rejection stops the
task before planner attachment and lift. Failure/cancellation does not
automatically reopen the gripper, to avoid dropping a potentially held object.

Configure `left_gripper_action`, `right_gripper_action`,
`gripper_open_width_m`, `gripper_closed_width_m`, `gripper_max_effort_n`,
`gripper_timeout_sec`, and `gripper_settle_sec` in `manipulation_sim.yaml`.
The settle interval is wall time; the simulation contact duration is simulation
time. If slowing the simulation, allow sufficient settling time. The service
always fails closed when sustained contact has not been established.
Feedback phase names include `opening_gripper` and `closing_gripper` and logs
show measured opening, effort, reached/stalled state. Gripper execution errors
use the existing `TRAJECTORY_EXECUTION_FAILED` code with a gripper-specific
message; contact rejection uses `SIMULATION_ATTACHMENT_FAILED`. No Action schema
changes are required.

Simulation-only grasp task coordination for Gento Luna. The package contains
no CuRobo, MuJoCo, or actuator implementation; it coordinates their existing
ROS interfaces.

The `grasp_object` action performs:

1. target collision-scene preparation, grasp candidate selection, approach
   planning, and Cartesian insertion;
2. approach and insertion trajectory execution;
3. physical grasp confirmation/monitor registration, then CuRobo collision-payload attachment;
4. payload-aware Cartesian lift planning and execution.

Before planning, the target world obstacle is temporarily disabled through
`PREPARE_GRASP`. Any failure before planner attachment restores it. If planner
attachment fails after MuJoCo attachment, the coordinator also rolls the
MuJoCo attachment back. Once both systems are attached, later planning,
execution, or cancellation failures leave the object attached and report that
state instead of opening the gripper automatically. This registration is not a
physical constraint: the object is always free to slip or fall in MuJoCo.

During payload planning/execution, `CHECK_GRASP` is polled at
`grasp_check_period_sec` (default 0.1 wall seconds). Lost contact, excessive slip,
or an unavailable check requests cancellation and fails the task. The coordinator
attempts to detach the obsolete CuRobo payload at the latest observed object pose
and clear simulation monitoring; cleanup failures are logged, not hidden.

Future transport/place tasks must check the same service before and during motion;
monitoring does not automatically cancel unrelated executors after this task ends.
For release, support the object, open the gripper, detach the planner collision
payload at the measured scene pose, then DETACH the monitoring record. Do not use
DETACH as an actuator command. Legacy `object_attached` fields report registration/
collision-model state, not guaranteed physical holding. No place task is added here.

This stage intentionally has no force control or real gripper command. Start
it independently with:

```bash
ros2 launch gento_luna_manipulation grasp_simulation.launch.py
```

After the complete simulation bringup is running, submit one or more grasp
candidates with:

```bash
ros2 run gento_luna_manipulation grasp_object_client \
  --object-name target_cube \
  --tool-frame Arm_L_Finger_TCP \
  --candidate 0.80 0.20 0.73 0.7071068 0.7071068 0.0 0.0 \
  --approach-axis y \
  --approach-offset 0.15 \
  --lift-offset 0 0 0.10
```

The candidate quaternion is a Finger-TCP grasp orientation in `wxyz` order;
it is intentionally different from the cube's identity orientation. In the
URDF, `Arm_L_Finger_TCP` and `Arm_R_Finger_TCP` have `-y` pointing along the
fingers and `+y` pointing back toward the wrist/palm, so
`[0.7071068, 0.7071068, 0.0, 0.0]` (+90° around X) points the fingers straight
down (`-Z_world`) with `--approach-axis y --approach-offset 0.15` approaching
from `+0.15 m` above the cube. By default the inactive Finger TCP is untracked
during approach, insertion and lift, allowing its arm to move for collision
avoidance. Add `--hold-inactive-arm` to track that TCP at each phase's start
pose instead (Cartesian hold within solver tolerances, not a joint lock).
This maps to `GraspObject.hold_inactive_arm` and is forwarded to both planning
Actions. Gripper control and attachment remain separate from motion planning.
After updating these Action definitions, rebuild interfaces and their consumers
and restart all participating nodes; old generated interfaces are incompatible.

The coordinator waits up to `dependency_timeout_sec` (60 s by default) because
the CuRobo node exposes its Action servers only after CUDA initialization and
warmup. `DEPENDENCY_UNAVAILABLE` means planning did not start. Once the child
Action is accepted, feedback and logs report goal-set IK, approach TrajOpt, and
insertion TrajOpt separately, including effective IK/TrajOpt seed counts.
