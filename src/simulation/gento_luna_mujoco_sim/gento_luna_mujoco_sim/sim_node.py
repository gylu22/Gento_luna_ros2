"""ROS 2 node that owns the Gento Luna MuJoCo simulation state."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Sequence

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from gento_luna_interfaces.msg import SceneObjectState, SceneObjectStateArray
from gento_luna_interfaces.srv import UpdateObjectAttachment
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from .model import resolve_joint_bindings, set_position_targets
from .object_attachment import compose_pose, relative_pose
from .scene import load_model_with_scene, load_world_scene


def time_message(seconds: float) -> Time:
    """Convert non-negative simulation seconds to a normalized ROS time."""
    value = max(0.0, float(seconds))
    sec = int(math.floor(value))
    nanosec = int(round((value - sec) * 1.0e9))
    if nanosec == 1_000_000_000:
        sec += 1
        nanosec = 0
    return Time(sec=sec, nanosec=nanosec)


class MujocoSimNode(Node):
    """Step the official MJCF and expose a small ROS simulation boundary."""

    def __init__(self) -> None:
        super().__init__("mujoco_sim_node")
        description_share = Path(
            get_package_share_directory("gento_luna_description")
        )
        default_model = (
            description_share
            / "MJCF"
            / "Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml"
        )
        default_scene = description_share / "config" / "world_scene.yml"
        self.declare_parameter("model_path", str(default_model))
        self.declare_parameter("world_config", str(default_scene))
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("realtime_factor", 1.0)
        self.declare_parameter("command_timeout_sec", 0.5)
        self.declare_parameter("enable_viewer", False)
        self._validate_parameters()

        import mujoco

        self._mujoco = mujoco
        model_path = Path(self.get_parameter("model_path").value).expanduser()
        world_config = Path(self.get_parameter("world_config").value).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"MuJoCo model does not exist: {model_path}")
        self._model = load_model_with_scene(mujoco, model_path, world_config)
        self._data = mujoco.MjData(self._model)
        scene = load_world_scene(world_config)
        self._dynamic_objects = {
            str(entry["name"]): mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, str(entry["name"])
            )
            for entry in scene["cuboid"]
            if entry.get("body_type", "static") == "dynamic"
        }
        missing_objects = [
            name for name, body_id in self._dynamic_objects.items() if body_id < 0
        ]
        if missing_objects:
            raise RuntimeError(
                f"dynamic scene bodies missing from MuJoCo model: {missing_objects}"
            )
        self._object_free_joints = {
            name: mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
            )
            for name in self._dynamic_objects
        }
        self._simulated_attachments: dict[
            str, tuple[int, list[float], list[float]]
        ] = {}
        self._bindings = resolve_joint_bindings(mujoco, self._model)
        self._bindings_by_name = {binding.name: binding for binding in self._bindings}
        self._actuated = tuple(
            binding for binding in self._bindings if binding.actuator_id is not None
        )
        self._hold_current_positions()
        mujoco.mj_forward(self._model, self._data)

        state_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        command_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        clock_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._joint_state_publisher = self.create_publisher(
            JointState, "joint_states", state_qos
        )
        self._clock_publisher = self.create_publisher(Clock, "clock", clock_qos)
        self._object_state_publisher = self.create_publisher(
            SceneObjectStateArray, "scene/object_states", state_qos
        )
        self._command_subscription = self.create_subscription(
            JointState, "joint_commands", self._command_callback, command_qos
        )
        self._reset_service = self.create_service(
            Trigger, "reset_simulation", self._reset_callback
        )
        self._attachment_service = self.create_service(
            UpdateObjectAttachment,
            "set_simulated_attachment",
            self._attachment_callback,
        )

        publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)
        realtime_factor = float(self.get_parameter("realtime_factor").value)
        self._steps_per_tick = realtime_factor / (
            publish_rate_hz * float(self._model.opt.timestep)
        )
        self._step_accumulator = 0.0
        self._command_timeout_sec = float(
            self.get_parameter("command_timeout_sec").value
        )
        self._last_command_time: float | None = None
        self._command_timed_out = False
        self._simulated_attachments.clear()
        self._viewer = self._create_viewer()
        self._timer = self.create_timer(1.0 / publish_rate_hz, self._update)
        self.get_logger().info(
            f"loaded {model_path}: joints={len(self._bindings)}, "
            f"actuators={len(self._actuated)}, step={self._model.opt.timestep}s, "
            f"world={world_config}"
        )

    def _validate_parameters(self) -> None:
        for name in ("publish_rate_hz", "realtime_factor", "command_timeout_sec"):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")

    def _create_viewer(self):
        if not bool(self.get_parameter("enable_viewer").value):
            return None
        from mujoco import viewer

        return viewer.launch_passive(self._model, self._data)

    def _hold_current_positions(self) -> None:
        for binding in getattr(self, "_actuated", ()):
            self._data.ctrl[binding.actuator_id] = self._data.qpos[
                binding.qpos_address
            ]

    def _command_callback(self, message: JointState) -> None:
        try:
            unknown = set_position_targets(
                self._model,
                self._data,
                self._bindings_by_name,
                list(message.name),
                list(message.position),
            )
        except ValueError as exc:
            self.get_logger().error(f"rejected joint command: {exc}")
            return
        if unknown:
            self.get_logger().warning(
                f"ignored joints without position actuators: {unknown}"
            )
        self._last_command_time = time.monotonic()
        self._command_timed_out = False

    def _reset_callback(self, _: Trigger.Request, response: Trigger.Response):
        self._mujoco.mj_resetData(self._model, self._data)
        self._hold_current_positions()
        self._mujoco.mj_forward(self._model, self._data)
        self._last_command_time = None
        self._command_timed_out = False
        self._simulated_attachments.clear()
        response.success = True
        response.message = "MuJoCo state reset"
        return response

    def _attachment_callback(self, request, response):
        object_name = request.object_name.strip()
        link_name = request.link_name.strip()
        if object_name not in self._dynamic_objects:
            response.success = False
            response.message = f"unknown dynamic object {object_name!r}"
            return response
        operation = int(request.operation)
        if operation == UpdateObjectAttachment.Request.ATTACH:
            body_id = self._mujoco.mj_name2id(
                self._model,
                self._mujoco.mjtObj.mjOBJ_BODY,
                link_name,
            )
            if body_id < 0 or link_name not in (
                "Arm_L_Finger_TCP",
                "Arm_R_Finger_TCP",
            ):
                response.success = False
                response.message = "link_name must be a Finger TCP"
                return response
            object_id = self._dynamic_objects[object_name]
            relative_position, relative_quaternion = relative_pose(
                self._data.xpos[body_id],
                self._data.xquat[body_id],
                self._data.xpos[object_id],
                self._data.xquat[object_id],
            )
            self._simulated_attachments[object_name] = (
                body_id,
                relative_position,
                relative_quaternion,
            )
            response.success = True
            response.message = f"attached {object_name!r} in MuJoCo"
        elif operation == UpdateObjectAttachment.Request.DETACH:
            if object_name not in self._simulated_attachments:
                response.success = False
                response.message = f"{object_name!r} is not attached"
                return response
            del self._simulated_attachments[object_name]
            response.success = True
            response.message = f"detached {object_name!r} in MuJoCo"
        elif operation in (
            UpdateObjectAttachment.Request.PREPARE_GRASP,
            UpdateObjectAttachment.Request.RESTORE,
        ):
            response.success = True
            response.message = "MuJoCo scene requires no prepare/restore operation"
        else:
            response.success = False
            response.message = f"unsupported operation {operation}"
        return response

    def _apply_simulated_attachments(self) -> None:
        for object_name, attachment in self._simulated_attachments.items():
            body_id, relative_position, relative_quaternion = attachment
            position, quaternion = compose_pose(
                self._data.xpos[body_id],
                self._data.xquat[body_id],
                relative_position,
                relative_quaternion,
            )
            joint_id = self._object_free_joints[object_name]
            qpos_address = int(self._model.jnt_qposadr[joint_id])
            dof_address = int(self._model.jnt_dofadr[joint_id])
            self._data.qpos[qpos_address:qpos_address + 3] = position
            self._data.qpos[qpos_address + 3:qpos_address + 7] = quaternion
            self._data.qvel[dof_address:dof_address + 6] = 0.0
        if self._simulated_attachments:
            self._mujoco.mj_forward(self._model, self._data)

    def _update(self) -> None:
        if (
            self._last_command_time is not None
            and not self._command_timed_out
            and time.monotonic() - self._last_command_time > self._command_timeout_sec
        ):
            self._hold_current_positions()
            self._command_timed_out = True
            self.get_logger().warning("joint command timed out; holding current state")
        self._step_accumulator += self._steps_per_tick
        step_count = int(self._step_accumulator)
        self._step_accumulator -= step_count
        for _ in range(step_count):
            self._mujoco.mj_step(self._model, self._data)
            self._apply_simulated_attachments()
        self._publish_state()
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.sync()
            else:
                self._viewer.close()
                self._viewer = None

    def _publish_state(self) -> None:
        stamp = time_message(float(self._data.time))
        state = JointState()
        state.header.stamp = stamp
        state.name = [binding.name for binding in self._bindings]
        state.position = [
            float(self._data.qpos[binding.qpos_address])
            for binding in self._bindings
        ]
        state.velocity = [
            float(self._data.qvel[binding.dof_address])
            for binding in self._bindings
        ]
        state.effort = [
            float(self._data.qfrc_actuator[binding.dof_address])
            for binding in self._bindings
        ]
        self._joint_state_publisher.publish(state)
        object_states = SceneObjectStateArray()
        object_states.header.stamp = stamp
        object_states.header.frame_id = "base_Link"
        for name, body_id in self._dynamic_objects.items():
            item = SceneObjectState(name=name, dynamic=True)
            item.pose.position.x = float(self._data.xpos[body_id, 0])
            item.pose.position.y = float(self._data.xpos[body_id, 1])
            item.pose.position.z = float(self._data.xpos[body_id, 2])
            item.pose.orientation.w = float(self._data.xquat[body_id, 0])
            item.pose.orientation.x = float(self._data.xquat[body_id, 1])
            item.pose.orientation.y = float(self._data.xquat[body_id, 2])
            item.pose.orientation.z = float(self._data.xquat[body_id, 3])
            object_states.objects.append(item)
        self._object_state_publisher.publish(object_states)
        self._clock_publisher.publish(Clock(clock=stamp))

    def destroy_node(self) -> bool:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        return super().destroy_node()


def main(args: Sequence[str] | None = None) -> None:
    """Run the MuJoCo simulation node."""
    rclpy.init(args=args)
    node = MujocoSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
