# gento_luna_manipulation

Simulation-only grasp task coordination for Gento Luna. The package contains
no CuRobo, MuJoCo, or actuator implementation; it coordinates their existing
ROS interfaces.

The `grasp_object` action performs:

1. target collision-scene preparation, grasp candidate selection, approach
   planning, and Cartesian insertion;
2. approach and insertion trajectory execution;
3. MuJoCo attachment followed by CuRobo collision-payload attachment;
4. payload-aware Cartesian lift planning and execution.

Before planning, the target world obstacle is temporarily disabled through
`PREPARE_GRASP`. Any failure before planner attachment restores it. If planner
attachment fails after MuJoCo attachment, the coordinator also rolls the
MuJoCo attachment back. Once both systems are attached, later planning,
execution, or cancellation failures leave the object attached and report that
state instead of dropping it automatically.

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
from `+0.15 m` above the cube. During approach planning the inactive Finger TCP
is untracked and may move for collision avoidance; during Cartesian insertion
and lift it is held at the start of that phase.

The coordinator waits up to `dependency_timeout_sec` (60 s by default) because
the CuRobo node exposes its Action servers only after CUDA initialization and
warmup. `DEPENDENCY_UNAVAILABLE` means planning did not start. Once the child
Action is accepted, feedback and logs report goal-set IK, approach TrajOpt, and
insertion TrajOpt separately, including effective IK/TrajOpt seed counts.
