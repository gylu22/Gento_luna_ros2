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
import numpy as np
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from .dynamics import PinocchioDynamics
from .model import (
    apply_initial_joint_positions,
    resolve_joint_bindings,
    set_position_targets,
)
from .gripper_controller import GripperController
from .grasp_contact import GraspContactMonitor
from .object_attachment import relative_pose
from .scene import load_model_with_scene, load_world_scene
from .stability import TippingMonitor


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
        default_urdf = description_share / "urdf" / "gento_luna.urdf"
        self.declare_parameter("model_path", str(default_model))
        self.declare_parameter("urdf_path", str(default_urdf))
        self.declare_parameter("world_config", str(default_scene))
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("realtime_factor", 1.0)
        self.declare_parameter("command_timeout_sec", 0.5)
        self.declare_parameter("enable_viewer", False)
        self.declare_parameter("grasp_contact_duration_sec", 0.1)
        self.declare_parameter("grasp_contact_min_force_n", 0.1)
        self.declare_parameter("grasp_slip_position_tolerance_m", 0.015)
        self.declare_parameter("grasp_slip_orientation_tolerance_rad", 0.2)
        self.declare_parameter("enable_dynamics_feedforward", True)
        self.declare_parameter("floating_base", False)
        self.declare_parameter("wheel_brake_kp", 500.0)
        self.declare_parameter("wheel_brake_kv", 30.0)
        self.declare_parameter("tipping_warning_tilt_rad", 0.05)
        self.declare_parameter("tipping_abort_tilt_rad", 0.20)
        self.declare_parameter("wheel_contact_min_force_n", 5.0)
        self.declare_parameter("wheel_liftoff_duration_sec", 0.1)
        self.declare_parameter(
            "com_support_bounds_m", [-0.23, 0.23, -0.205, 0.205]
        )
        self.declare_parameter("com_margin_warning_m", 0.03)
        self.declare_parameter("com_margin_abort_m", 0.0)
        self.declare_parameter(
            "initial_joint_names",
            descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_STRING_ARRAY),
        )
        self.declare_parameter(
            "initial_joint_positions",
            descriptor=ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE_ARRAY),
        )
        self._validate_parameters()

        import mujoco

        self._mujoco = mujoco
        model_path = Path(self.get_parameter("model_path").value).expanduser()
        world_config = Path(self.get_parameter("world_config").value).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"MuJoCo model does not exist: {model_path}")
        self._floating_base = bool(self.get_parameter("floating_base").value)
        self._model = load_model_with_scene(
            mujoco,
            model_path,
            world_config,
            floating_base=self._floating_base,
            wheel_brake_kp=float(self.get_parameter("wheel_brake_kp").value),
            wheel_brake_kv=float(self.get_parameter("wheel_brake_kv").value),
        )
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
        self._initial_joint_names = list(
            self.get_parameter("initial_joint_names").value or ()
        )
        self._initial_joint_positions = [
            float(value)
            for value in (self.get_parameter("initial_joint_positions").value or ())
        ]
        apply_initial_joint_positions(
            self._model,
            self._data,
            self._bindings_by_name,
            self._initial_joint_names,
            self._initial_joint_positions,
        )
        self._hold_current_positions()
        mujoco.mj_forward(self._model, self._data)

        self._grippers = [GripperController(self, side) for side in ("left", "right")]
        self._gripper_joints = {
            f"Arm_{side}{index}_Joint" for side in ("L", "R") for index in (10, 11)
        }
        self._wheel_joints = {
            binding.name for binding in self._bindings if "wheel_joint" in binding.name
        }
        self._velocity_targets: dict[int, float] = {
            binding.actuator_id: 0.0
            for binding in self._actuated
            if binding.name not in self._gripper_joints
            and binding.name not in self._wheel_joints
        }
        self._external_effort_targets: dict[int, float] = {}
        self._dynamics: PinocchioDynamics | None = None
        self._ff_actuators: tuple[tuple[int, float, int], ...] = ()
        if bool(self.get_parameter("enable_dynamics_feedforward").value):
            urdf_path = Path(self.get_parameter("urdf_path").value).expanduser()
            self._dynamics = PinocchioDynamics(
                urdf_path,
                self._bindings,
                gravity=tuple(float(v) for v in self._model.opt.gravity),
            )
            self._ff_actuators = tuple(
                (
                    binding.actuator_id,
                    max(0.0, float(-self._model.actuator_biasprm[binding.actuator_id, 2])),
                    self._dynamics.pinocchio_velocity_index(binding.name),
                )
                for binding in self._actuated
                if binding.name not in self._gripper_joints
                and binding.name not in self._wheel_joints
            )
        self._base_body_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, "base_Link"
        )
        self._wheel_bodies = {
            label: mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_BODY, f"{label}_wheel_Link_2"
            )
            for label in ("front_left", "front_right", "rear_left", "rear_right")
        }
        self._wheel_body_to_label = {
            body_id: label
            for label, body_id in self._wheel_bodies.items()
            if body_id >= 0
        }
        self._latest_wheel_forces: dict[str, float] = {
            label: 0.0 for label in self._wheel_bodies
        }
        com_bounds = [
            float(v) for v in self.get_parameter("com_support_bounds_m").value
        ]
        self._tipping_monitor = TippingMonitor(
            tilt_warning_rad=float(self.get_parameter("tipping_warning_tilt_rad").value),
            tilt_tipping_rad=float(self.get_parameter("tipping_abort_tilt_rad").value),
            wheel_contact_min_force_n=float(
                self.get_parameter("wheel_contact_min_force_n").value
            ),
            wheel_liftoff_duration_sec=float(
                self.get_parameter("wheel_liftoff_duration_sec").value
            ),
            com_margin_warning_m=float(
                self.get_parameter("com_margin_warning_m").value
            ),
            com_margin_abort_m=float(
                self.get_parameter("com_margin_abort_m").value
            ),
            support_x_bounds_m=(com_bounds[0], com_bounds[1]),
            support_y_bounds_m=(com_bounds[2], com_bounds[3]),
        )
        self._apply_dynamics_feedforward()
        mujoco.mj_forward(self._model, self._data)
        self._finger_pairs = {
            f"Arm_{side}_Finger_TCP": tuple(
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"Arm_{side}{index}_Link") for index in (10, 11)
            ) for side in ("L", "R")
        }
        if any(body < 0 for pair in self._finger_pairs.values() for body in pair):
            raise ValueError("grasp contact monitor cannot resolve finger bodies")
        self._grasp_contacts = GraspContactMonitor(
            float(self.get_parameter("grasp_contact_duration_sec").value),
            float(self.get_parameter("grasp_contact_min_force_n").value),
        )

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
        tipping_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._tipping_publisher = self.create_publisher(
            Bool, "base/tipping_detected", tipping_qos
        )
        self._last_published_tipped: bool | None = None
        self._publish_tipping_state(False)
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
        for name in ("publish_rate_hz", "realtime_factor", "command_timeout_sec",
                     "grasp_contact_duration_sec", "grasp_contact_min_force_n",
                     "grasp_slip_position_tolerance_m", "grasp_slip_orientation_tolerance_rad"):
            value = float(self.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"parameter {name!r} must be finite and positive")
        com_bounds = [
            float(v) for v in self.get_parameter("com_support_bounds_m").value
        ]
        if len(com_bounds) != 4 or not all(math.isfinite(v) for v in com_bounds):
            raise ValueError(
                "parameter 'com_support_bounds_m' must be 4 finite floats [xmin, xmax, ymin, ymax]"
            )
        if com_bounds[0] >= com_bounds[1] or com_bounds[2] >= com_bounds[3]:
            raise ValueError(
                "parameter 'com_support_bounds_m' must satisfy xmin < xmax and ymin < ymax"
            )

    def _create_viewer(self):
        if not bool(self.get_parameter("enable_viewer").value):
            return None
        from mujoco import viewer

        return viewer.launch_passive(self._model, self._data)

    def _hold_current_positions(self) -> None:
        if hasattr(self, "_external_effort_targets"):
            self._external_effort_targets.clear()
        for binding in getattr(self, "_actuated", ()):
            self._data.ctrl[binding.actuator_id] = self._data.qpos[
                binding.qpos_address
            ]
            self._model.actuator_biasprm[binding.actuator_id, 0] = 0.0
            if hasattr(self, "_velocity_targets") and binding.actuator_id in self._velocity_targets:
                self._velocity_targets[binding.actuator_id] = 0.0
        self._apply_dynamics_feedforward()

    def _apply_dynamics_feedforward(self) -> None:
        """Apply external WBC effort feedforward (when provided) or Pinocchio nonlinear effects."""
        external = getattr(self, "_external_effort_targets", {})
        dynamics = getattr(self, "_dynamics", None)
        if not external and dynamics is None:
            return
        need_internal_nle = dynamics is not None and any(
            actuator_id not in external for actuator_id, _, _ in self._ff_actuators
        )
        nle = (
            dynamics.nonlinear_effects(self._data.qpos, self._data.qvel)
            if need_internal_nle
            else None
        )
        for actuator_id, kv, pin_v_idx in self._ff_actuators:
            if actuator_id in external:
                ff_torque = external[actuator_id]
            elif nle is not None:
                ff_torque = float(nle[pin_v_idx])
            else:
                ff_torque = 0.0
            self._model.actuator_biasprm[actuator_id, 0] = (
                kv * self._velocity_targets[actuator_id] + ff_torque
            )

    def _command_callback(self, message: JointState) -> None:
        if len(message.name) != len(message.position):
            self.get_logger().error("rejected joint command: name/position length mismatch")
            return
        has_velocity = len(message.velocity) > 0
        if has_velocity and len(message.velocity) != len(message.name):
            self.get_logger().error("rejected joint command: name/velocity length mismatch")
            return
        has_effort = len(message.effort) > 0
        if has_effort and len(message.effort) != len(message.name):
            self.get_logger().error("rejected joint command: name/effort length mismatch")
            return
        if has_effort and not all(math.isfinite(float(v)) for v in message.effort):
            self.get_logger().error("rejected joint command: non-finite effort")
            return
        if has_velocity:
            commands = [
                (n, p, v)
                for n, p, v in zip(message.name, message.position, message.velocity)
                if n not in self._gripper_joints
            ]
            names = [n for n, _, _ in commands]
            positions = [p for _, p, _ in commands]
            velocities: list[float] | None = [v for _, _, v in commands]
        else:
            commands_pos = [
                (n, p)
                for n, p in zip(message.name, message.position)
                if n not in self._gripper_joints
            ]
            names = [n for n, _ in commands_pos]
            positions = [p for _, p in commands_pos]
            velocities = None
        try:
            unknown = set_position_targets(
                self._model,
                self._data,
                self._bindings_by_name,
                names,
                positions,
                velocities=velocities,
            )
        except ValueError as exc:
            self.get_logger().error(f"rejected joint command: {exc}")
            return
        if unknown:
            self.get_logger().warning(
                f"ignored joints without position actuators: {unknown}"
            )
        velocity_iter = (
            velocities if velocities is not None else [0.0] * len(names)
        )
        for name, raw_vel in zip(names, velocity_iter):
            binding = self._bindings_by_name.get(name)
            if binding is not None and binding.actuator_id in self._velocity_targets:
                self._velocity_targets[binding.actuator_id] = float(raw_vel)
        if has_effort:
            self._external_effort_targets.clear()
            for name, raw_eff in zip(message.name, message.effort):
                if name in self._gripper_joints or name in self._wheel_joints:
                    continue
                binding = self._bindings_by_name.get(name)
                if binding is not None and binding.actuator_id in self._velocity_targets:
                    self._external_effort_targets[binding.actuator_id] = float(raw_eff)
        else:
            self._external_effort_targets.clear()
        self._apply_dynamics_feedforward()
        self._last_command_time = time.monotonic()
        self._command_timed_out = False

    def _reset_callback(self, _: Trigger.Request, response: Trigger.Response):
        self._grasp_contacts.clear()
        self._tipping_monitor.reset()
        self._publish_tipping_state(False)
        for gripper in self._grippers:
            gripper.reset()
        self._mujoco.mj_resetData(self._model, self._data)
        apply_initial_joint_positions(
            self._model,
            self._data,
            self._bindings_by_name,
            self._initial_joint_names,
            self._initial_joint_positions,
        )
        self._hold_current_positions()
        for gripper in self._grippers:
            gripper.reset()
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
            if object_name in self._simulated_attachments:
                response.success = False
                response.message = "object is already attached; detach before another attach"
                return response
            if not self._grasp_contacts.ready(link_name, object_name, self._data.time):
                response.success = False
                response.message = (
                    f"grasp unconfirmed: both fingers of {link_name!r} must maintain "
                    f"force-bearing contact with {object_name!r} for "
                    f"{self._grasp_contacts.duration_sec:.3f}s; attachment refused"
                )
                return response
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
            response.message = f"physical grasp of {object_name!r} confirmed; monitoring only"
        elif operation == UpdateObjectAttachment.Request.CHECK_GRASP:
            registration = self._simulated_attachments.get(object_name)
            if registration is None:
                response.success = False
                response.message = "physical grasp is not registered"
                return response
            body_id, initial_position, initial_quaternion = registration
            actual_link = self._mujoco.mj_id2name(
                self._model, self._mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            object_id = self._dynamic_objects[object_name]
            position, quaternion = relative_pose(
                self._data.xpos[body_id], self._data.xquat[body_id],
                self._data.xpos[object_id], self._data.xquat[object_id],
            )
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(position, initial_position)))
            dot = abs(sum(a * b for a, b in zip(quaternion, initial_quaternion)))
            angle = 2 * math.acos(min(1.0, dot))
            contact = self._grasp_contacts.ready(actual_link, object_name, self._data.time)
            response.success = bool(
                link_name == actual_link and contact
                and distance <= self.get_parameter("grasp_slip_position_tolerance_m").value
                and angle <= self.get_parameter("grasp_slip_orientation_tolerance_rad").value
            )
            response.message = (
                f"physical grasp: contact={contact}, translation_slip_m={distance:.5f}, "
                f"rotation_slip_rad={angle:.5f}"
            )
        elif operation == UpdateObjectAttachment.Request.DETACH:
            if object_name not in self._simulated_attachments:
                response.success = False
                response.message = f"{object_name!r} is not attached"
                return response
            del self._simulated_attachments[object_name]
            response.success = True
            response.message = f"stopped monitoring {object_name!r}; open gripper to release"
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
        for gripper in self._grippers:
            gripper.update()
        step_count = int(self._step_accumulator)
        self._step_accumulator -= step_count
        for _ in range(step_count):
            self._apply_dynamics_feedforward()
            self._mujoco.mj_step(self._model, self._data)
            self._update_grasp_contacts()
        self._update_stability_monitor()
        self._publish_state()
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.sync()
            else:
                self._viewer.close()
                self._viewer = None

    def _update_grasp_contacts(self) -> None:
        import numpy as np

        contacts = []
        wheel_forces = {label: 0.0 for label in self._wheel_bodies}
        force = np.zeros(6)
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            self._mujoco.mj_contactForce(self._model, self._data, index, force)
            body1 = int(self._model.geom_bodyid[contact.geom1])
            body2 = int(self._model.geom_bodyid[contact.geom2])
            normal_force = float(force[0])
            contacts.append((body1, body2, normal_force))
            if body1 == 0 and body2 in self._wheel_body_to_label:
                wheel_forces[self._wheel_body_to_label[body2]] += max(0.0, normal_force)
            elif body2 == 0 and body1 in self._wheel_body_to_label:
                wheel_forces[self._wheel_body_to_label[body1]] += max(0.0, normal_force)
        self._latest_wheel_forces = wheel_forces
        self._grasp_contacts.update(
            float(self._data.time), contacts, self._finger_pairs, self._dynamic_objects
        )

    def _publish_tipping_state(self, tipped: bool) -> None:
        state = bool(tipped)
        if self._last_published_tipped is state:
            return
        self._tipping_publisher.publish(Bool(data=state))
        self._last_published_tipped = state

    def _robot_com_in_base_frame(self) -> tuple[float, float] | None:
        if self._base_body_id < 0:
            return None
        com_world = np.asarray(
            self._data.subtree_com[self._base_body_id], dtype=float
        )
        base_pos = np.asarray(self._data.xpos[self._base_body_id], dtype=float)
        base_rot = np.asarray(
            self._data.xmat[self._base_body_id], dtype=float
        ).reshape(3, 3)
        com_local = base_rot.T @ (com_world - base_pos)
        return (float(com_local[0]), float(com_local[1]))

    def _update_stability_monitor(self) -> None:
        if not self._floating_base or self._base_body_id < 0:
            return
        com_xy = self._robot_com_in_base_frame()
        snapshot = self._tipping_monitor.update(
            float(self._data.time),
            self._data.xquat[self._base_body_id],
            self._latest_wheel_forces,
            com_xy,
        )
        self._publish_tipping_state(snapshot.tipped)
        if snapshot.tipped:
            self._hold_current_positions()
            self.get_logger().error(
                f"TIPPING DETECTED: {snapshot.reason}; "
                f"wheel_fz={snapshot.wheel_normal_forces_n}",
                throttle_duration_sec=1.0,
            )
        elif snapshot.warning:
            self.get_logger().warning(
                f"stability warning: {snapshot.reason}; "
                f"wheel_fz={snapshot.wheel_normal_forces_n}",
                throttle_duration_sec=1.0,
            )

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
        for gripper in self._grippers:
            gripper.reset()
            gripper.server.destroy()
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
