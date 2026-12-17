# gento_luna_wbc

Fixed-base 22-DOF acceleration-level QP Whole-Body Controller (QP-WBC) for Gento Luna.

## Overview

`wbc_controller_node` is a drop-in `FollowJointTrajectory` Action server that can replace `trajectory_executor_node` via `use_wbc:=true` in `gento_luna_bringup`. At each control cycle (default `100 Hz`), it solves a 22-DOF OSQP inverse-dynamics QP for optimal joint accelerations $\ddot{q}^*$ subject to:

- Joint torque limits ($\tau_{\min} + \tau_{\text{margin}} \le M(q)\ddot{q} + h(q,\dot{q}) \le \tau_{\max} - \tau_{\text{margin}}$)
- Second-order joint position, velocity, and acceleration bounds
- Whole-body 2D CoM support rectangle bounds (including `base_Link` mass) with high-penalty slack

It integrates $\ddot{q}^*$ with an anti-windup second-order integrator to publish `(position, velocity, effort=tau_ff)` on `joint_commands` for MIT hybrid servo interfaces.

## Launch

```bash
ros2 launch gento_luna_bringup mujoco_simulation_bringup.launch.py \
  enable_viewer:=true \
  use_wbc:=true
```
