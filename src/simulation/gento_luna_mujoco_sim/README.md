# gento_luna_mujoco_sim

The MJCF joint and actuator control ranges for leg J2/J3 and head J2 are aligned
with the existing URDF. Previously J3 commands above 0.1745 rad were silently
clamped although the planner allowed up to 1.0472 rad. Do not independently edit
these limits: `test_mjcf_joint_and_control_ranges_match_urdf` checks consistency.
No URDF or hardware limit was changed by this correction.

## Independent gripper execution (stage 1)

The simulation node provides `left_gripper/gripper_command` and
`right_gripper/gripper_command` using `control_msgs/action/GripperCommand`.
All actuator writes and feedback sampling run on the simulation executor thread.
Each side rejects concurrent goals; cancellation and timeout hold the measured
position. Reset aborts active goals. Successful completion or stall retains the
command and its force cap. `stalled=true` is NOT proof of a grasp.

```bash
ros2 action send_goal left_gripper/gripper_command control_msgs/action/GripperCommand \
  '{command: {position: 0.08, max_effort: 15.0}}' --feedback
ros2 action send_goal left_gripper/gripper_command control_msgs/action/GripperCommand \
  '{command: {position: 0.0, max_effort: 15.0}}' --feedback
```

`position` is nominal total opening in metres: `q=(open_width_m-position)/2`.
The current MJCF closes as its actuated finger joint increases from 0 to 0.04 m;
the second finger follows an equality constraint. The default 0.08 m open width
is a nominal travel calibration, NOT a verified distance between collision-pad
surfaces. Calibrate `<side>_gripper.open_width_m` before geometric grasp checks.
`max_effort` caps the single driven actuator force in N, not the measured total
pinch force; zero uses `default_max_effort_n`. Requests outside the model force
limit or opening range are rejected. Feedback effort is signed actuator force.

Finger joints 10/11 are excluded from `joint_commands` to prevent trajectory
playback from overriding gripper Actions. Joint-state publication is unchanged.
The grasp coordinator opens before planning/execution and closes after insertion.
The attachment service now rejects ATTACH unless both finger bodies have
force-bearing contact with the requested object continuously for
`grasp_contact_duration_sec` (default 0.1 simulation seconds), each contact above
`grasp_contact_min_force_n` (default 0.1 N). One-finger contact, contact with a
different object, and empty closure do not qualify. Reset clears contact history.
Already-attached objects cannot be attached again without detaching first.
This changes the former unconditional attachment behavior intentionally.
The check is a bilateral-contact gate, NOT a force-closure/stable-grasp proof;
no rigid attachment or object pose/velocity overwrite is performed. Collision-geometry calibration and
loaded lifting still require physical validation.

### Headless Action integration check

After sourcing ROS Humble and the built workspace, run in an unused ROS domain:

```bash
ROS_DOMAIN_ID=88 python src/simulation/gento_luna_mujoco_sim/test/gripper_action_smoke.py
```

Use the `pt210` environment. The script starts and stops its own headless simulation;
do not run it in the domain of an existing simulation or hardware deployment.
On 2026-12-08 it passed bilateral 40/80/0/80 mm nominal opening commands,
finger equality tracking, actuator effort bounds, invalid/busy rejection,
cancellation hold, direct joint-command isolation and reset-abort checks.
Final reported openings after closing were 1.23/1.10 mm (left/right); after
reopening they were 79.12/79.00 mm, within the 2 mm completion tolerance.
This is empty-space execution validation, not object-contact or grasp validation.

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
| Service | `set_simulated_attachment` | `gento_luna_interfaces/srv/UpdateObjectAttachment` | Confirm/check/stop monitoring a physical grasp (legacy service name) |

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
ATTACH records the current relative transform solely as a slip-monitoring baseline.
CHECK_GRASP checks sustained target contact and translation/rotation drift against
`grasp_slip_position_tolerance_m` (0.015 m) and
`grasp_slip_orientation_tolerance_rad` (0.2 rad). DETACH removes the record only;
release requires opening the gripper. No operation teleports or fixes the object,
zeros its velocity, or creates a weld. Reset clears monitoring records.
The planner uses a separate `update_object_attachment` service because its
attachment is collision geometry, not a physical constraint. Scene cuboid friction
is configured in world_scene.yml; existing MJCF finger contact parameters remain
unchanged. Sufficient grip/friction and stable contact geometry must be validated.

Launch arguments also include `namespace`, `params_file`, `model_path`,
`world_config`, the topic names, `reset_service`, `object_states_topic`, and
`simulated_attachment_service`.
