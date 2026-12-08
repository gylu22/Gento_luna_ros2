# gento_luna_interfaces

Project-owned ROS 2 interfaces. `PlanWholeBody` plans unconstrained endpoint
motions, while `PlanCartesianPath` follows ordered Cartesian waypoints for one
configured Finger TCP. `PlanGraspMotion` selects a grasp and returns separate
approach and insertion trajectories; it deliberately excludes lift. Planning
actions return trajectories and never execute them.

This package contains only the project-specific ROS 2 interfaces used by the
Gento Luna planning boundary. It has no dependency on planning, simulation, or
driver packages.

## Interfaces

- `ToolPoseGoal.msg`: a target pose and tolerances for one configured Finger TCP.
- `PlanWholeBody.action`: requests a joint-space or Finger-TCP plan and returns a
  `trajectory_msgs/JointTrajectory`; it does not execute the trajectory.
- `PlanCartesianPath.action`: plans ordered Cartesian waypoints for one Finger
  TCP without executing them.
- `PlanGraspMotion.action`: selects a grasp candidate and returns separate
  approach and insertion trajectories.
- `GraspObject.action`: coordinates the simulation grasp transaction, including
  planning, execution, attachment, and payload-aware lift.
- `SceneObjectStateArray.msg`: named dynamic-object poses shared by MuJoCo and
  the planner.
- `UpdateObjectAttachment.srv`: atomically prepares, attaches, detaches, or
  restores one world object at a Finger TCP.

The action uses standard `sensor_msgs`, `geometry_msgs`, `trajectory_msgs`, and
`builtin_interfaces` types wherever they are sufficient.

## Conda build boundary

ROS 2 Humble's interface generator requires the EmPy 3.x API shipped with the
system Python. The workspace-level `colcon.meta` therefore selects
`/usr/bin/python3` only while building this interface package. Python nodes keep
their `#!/usr/bin/env python3` entry points and run with the active `pt210`
interpreter after the workspace is sourced.
