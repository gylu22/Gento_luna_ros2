"""Timer-driven gripper Actions; all MuJoCo access stays on the simulation thread."""

import math
import time

from control_msgs.action import GripperCommand
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.task import Future


def width_to_joint(width: float, open_width: float, travel: float) -> float:
    """Map calibrated total aperture to inward travel of one symmetric finger."""
    if not math.isfinite(width) or not open_width - 2 * travel <= width <= open_width:
        raise ValueError("opening width is outside calibrated travel")
    return (open_width - width) / 2


class GripperController:
    """Own one actuator, retaining its target and force cap after Action completion."""

    def __init__(self, node, side: str) -> None:
        self.node = node
        prefix = f"{side}_gripper"
        defaults = {
            "joint": f"Arm_{'L' if side == 'left' else 'R'}10_Joint",
            "open_width_m": 0.08,
            "position_tolerance_m": 0.002,
            "timeout_sec": 5.0,
            "stall_timeout_sec": 0.5,
            "motion_threshold_m": 0.0002,
            "default_max_effort_n": 15.0,
        }
        for key, value in defaults.items():
            node.declare_parameter(f"{prefix}.{key}", value)
        values = {k: node.get_parameter(f"{prefix}.{k}").value for k in defaults}
        self.binding = node._bindings_by_name[values.pop("joint")]
        self.actuator = self.binding.actuator_id
        if self.actuator is None:
            raise ValueError(f"{prefix} needs a position actuator")
        for key, value in values.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{prefix}.{key} must be finite and positive")
            setattr(self, key, float(value))
        lower, upper = node._model.actuator_ctrlrange[self.actuator]
        if lower != 0 or self.open_width_m < 2 * upper:
            raise ValueError(f"{prefix} calibration does not match actuator travel")
        self.travel = float(upper)
        self.force_limit = float(min(abs(node._model.actuator_forcerange[self.actuator])))
        if self.default_max_effort_n > self.force_limit:
            raise ValueError(f"{prefix} default effort exceeds model force limit")
        self.pending = None
        self.busy = False
        self.target = float(node._data.ctrl[self.actuator])
        self.effort = self.default_max_effort_n
        self.server = ActionServer(
            node, GripperCommand, f"{prefix}/gripper_command",
            execute_callback=self.execute, goal_callback=self.goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

    def goal(self, request):
        try:
            width_to_joint(request.command.position, self.open_width_m, self.travel)
        except ValueError:
            return GoalResponse.REJECT
        effort = request.command.max_effort
        if self.busy or not math.isfinite(effort) or effort < 0 or effort > self.force_limit:
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    async def execute(self, handle):
        future = Future()
        now = time.monotonic()
        self.target = width_to_joint(
            handle.request.command.position, self.open_width_m, self.travel
        )
        self.effort = handle.request.command.max_effort or self.default_max_effort_n
        self.pending = (handle, future, now, now, self.width())
        return await future

    def width(self) -> float:
        return self.open_width_m - 2 * float(
            self.node._data.qpos[self.binding.qpos_address]
        )

    def finish(self, *, reached=False, stalled=False, cancelled=False):
        handle, future, *_ = self.pending
        result = GripperCommand.Result()
        result.position = self.width()
        result.effort = float(self.node._data.actuator_force[self.actuator])
        result.reached_goal, result.stalled = reached, stalled
        if cancelled:
            handle.canceled()
        elif reached or stalled:
            handle.succeed()
        else:
            handle.abort()
        if cancelled or not (reached or stalled):
            self.target = float(self.node._data.qpos[self.binding.qpos_address])
            # update() runs before mj_step: stop the old command in this tick,
            # not only when update() next runs.
            self.node._data.ctrl[self.actuator] = self.target
        self.pending = None
        self.busy = False
        future.set_result(result)

    def update(self):
        model, data = self.node._model, self.node._data
        model.actuator_forcerange[self.actuator] = [-self.effort, self.effort]
        data.ctrl[self.actuator] = self.target
        if self.pending is None:
            return
        handle, future, started, moved, previous = self.pending
        now, width = time.monotonic(), self.width()
        if handle.is_cancel_requested:
            self.finish(cancelled=True)
            return
        reached = abs(width - handle.request.command.position) <= self.position_tolerance_m
        if abs(width - previous) > self.motion_threshold_m:
            previous, moved = width, now
        stalled = not reached and now - moved >= self.stall_timeout_sec
        feedback = GripperCommand.Feedback()
        feedback.position = width
        feedback.effort = float(data.actuator_force[self.actuator])
        feedback.reached_goal, feedback.stalled = reached, stalled
        handle.publish_feedback(feedback)
        self.pending = (handle, future, started, moved, previous)
        if reached or stalled or now - started >= self.timeout_sec:
            self.finish(reached=reached, stalled=stalled)

    def reset(self):
        if self.pending is not None:
            self.finish()
        self.target = float(self.node._data.qpos[self.binding.qpos_address])

