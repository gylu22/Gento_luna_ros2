"""Configuration validation that does not require CUDA or import CuRobo."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import yaml


class ConfigurationError(ValueError):
    """Raised when the robot contract cannot safely initialize a planner."""


def _load_yaml(path: Path, *, allow_empty: bool = False) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"configuration file does not exist: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value is None and allow_empty:
        return {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"configuration root must be a mapping: {path}")
    return value


def _finite_scene_vector(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{label} must be a sequence")
    if len(value) != length:
        raise ConfigurationError(f"{label} has {len(value)} values; expected {length}")
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{label} must contain only numbers") from exc
    if not all(math.isfinite(item) for item in result):
        raise ConfigurationError(f"{label} contains NaN or Inf")
    return result


def load_curobo_scene(path: str | Path, expected_frame: str) -> dict[str, Any]:
    """Validate the neutral world file and return CuRobo's native schema.

    The shared description file also contains MuJoCo-only physics and body
    fields. CuRobo v2 expects a mapping keyed by obstacle name, so passing the
    neutral YAML path directly would not create the intended collision world.
    """
    config_path = Path(path).expanduser().resolve()
    data = _load_yaml(config_path)
    if data.get("schema_version") != 2:
        raise ConfigurationError(
            f"unsupported world schema_version={data.get('schema_version')!r}: "
            f"{config_path}"
        )
    if data.get("frame_id") != expected_frame:
        raise ConfigurationError(
            f"world frame_id={data.get('frame_id')!r} does not match "
            f"robot base_link={expected_frame!r}"
        )
    expected_representation = "base_frame_axis_aligned_bounding_boxes"
    if data.get("representation") != expected_representation:
        raise ConfigurationError(
            f"world representation must be {expected_representation!r}"
        )
    revision = data.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise ConfigurationError("world revision must be an integer >= 1")

    entries = data.get("cuboid")
    if not isinstance(entries, list) or not entries:
        raise ConfigurationError("world cuboid must be a non-empty list")
    cuboids: dict[str, dict[str, list[float]]] = {}
    for index, entry in enumerate(entries):
        label = f"cuboid[{index}]"
        if not isinstance(entry, Mapping):
            raise ConfigurationError(f"{label} must be a mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(f"{label}.name must be a non-empty string")
        if name in cuboids:
            raise ConfigurationError(f"duplicate cuboid name {name!r}")
        dims = _finite_scene_vector(entry.get("dims"), 3, f"{label}.dims")
        if any(value <= 0.0 for value in dims):
            raise ConfigurationError(f"{label}.dims must be positive")
        pose = _finite_scene_vector(entry.get("pose"), 7, f"{label}.pose")
        quaternion_norm = math.sqrt(sum(value * value for value in pose[3:]))
        if abs(quaternion_norm - 1.0) > 1.0e-3:
            raise ConfigurationError(
                f"{label} quaternion norm is {quaternion_norm:.6f}; expected 1"
            )
        cuboids[name] = {"dims": dims, "pose": pose}
    return {"cuboid": cuboids}


@dataclass(frozen=True)
class RobotContract:
    config_path: Path
    urdf_path: Path
    asset_root_path: Path
    base_link: str
    joint_names: tuple[str, ...]
    default_joint_position: tuple[float, ...]
    tool_frames: tuple[str, ...]
    robot_data: dict[str, Any]


def _resolve_resource_path(value: str, config_path: Path) -> Path:
    """Resolve package URIs and filesystem paths used by a robot config."""
    prefix = "package://"
    if value.startswith(prefix):
        package_path = value[len(prefix):]
        package_name, separator, relative_path = package_path.partition("/")
        if not package_name or not separator:
            raise ConfigurationError(f"invalid package URI: {value}")
        from ament_index_python.packages import get_package_share_directory

        try:
            package_share = Path(get_package_share_directory(package_name))
        except Exception as exc:
            raise ConfigurationError(
                f"cannot resolve package URI {value!r}: {exc}"
            ) from exc
        return (package_share / relative_path).resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _float_vector(value: Any, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{label} must be a sequence")
    if len(value) != length:
        raise ConfigurationError(f"{label} has {len(value)} values; expected {length}")
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{label} must contain only numbers") from exc


def _validate_collision_model(kinematics: Mapping[str, Any]) -> None:
    """Validate collision-link and sphere consistency before CuRobo loads it."""
    link_names = kinematics.get("collision_link_names")
    if not isinstance(link_names, Sequence) or isinstance(
        link_names, (str, bytes)
    ):
        raise ConfigurationError("kinematics.collision_link_names must be a sequence")
    collision_links = tuple(str(value) for value in link_names)
    if not collision_links or any(not value for value in collision_links):
        raise ConfigurationError(
            "kinematics.collision_link_names must contain non-empty names"
        )
    if len(set(collision_links)) != len(collision_links):
        raise ConfigurationError("kinematics.collision_link_names contains duplicates")

    spheres_by_link = kinematics.get("collision_spheres")
    if not isinstance(spheres_by_link, Mapping):
        raise ConfigurationError("kinematics.collision_spheres must be a mapping")
    sphere_links = {str(value) for value in spheres_by_link}
    extra_spheres = kinematics.get("extra_collision_spheres") or {}
    if not isinstance(extra_spheres, Mapping):
        raise ConfigurationError(
            "kinematics.extra_collision_spheres must be a mapping or null"
        )
    sphere_links.update(str(value) for value in extra_spheres)
    missing = sorted(set(collision_links) - sphere_links)
    unused = sorted(sphere_links - set(collision_links))
    if missing or unused:
        raise ConfigurationError(
            "collision_link_names and collision_spheres must reference the same "
            f"links; missing spheres={missing}, unlisted sphere links={unused}"
        )

    for link_name in collision_links:
        if link_name in extra_spheres:
            count = extra_spheres[link_name]
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ConfigurationError(
                    f"extra collision sphere count for {link_name!r} must be positive"
                )
            continue
        spheres = spheres_by_link[link_name]
        if not isinstance(spheres, Sequence) or isinstance(spheres, (str, bytes)):
            raise ConfigurationError(
                f"kinematics.collision_spheres.{link_name} must be a sequence"
            )
        if not spheres:
            raise ConfigurationError(
                f"kinematics.collision_spheres.{link_name} must not be empty"
            )
        for index, sphere in enumerate(spheres):
            label = f"kinematics.collision_spheres.{link_name}[{index}]"
            if not isinstance(sphere, Mapping):
                raise ConfigurationError(f"{label} must be a mapping")
            _finite_scene_vector(sphere.get("center"), 3, f"{label}.center")
            try:
                radius = float(sphere.get("radius"))
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(f"{label}.radius must be a number") from exc
            if not math.isfinite(radius) or radius <= 0.0:
                raise ConfigurationError(f"{label}.radius must be finite and positive")


def _validate_urdf_names(
    urdf_path: Path,
    base_link: str,
    tool_frames: Sequence[str],
    joint_names: Sequence[str],
    kinematics: Mapping[str, Any],
) -> None:
    """Ensure the CuRobo contract names exist in the selected URDF."""
    try:
        root = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise ConfigurationError(f"invalid CuRobo URDF {urdf_path}: {exc}") from exc
    urdf_links = {str(link.get("name")) for link in root.findall("link")}
    urdf_joints = {str(joint.get("name")) for joint in root.findall("joint")}
    required_links = {base_link, *tool_frames}
    for key in ("collision_link_names", "mesh_link_names"):
        values = kinematics.get(key, ())
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            required_links.update(str(value) for value in values)
    collision_spheres = kinematics.get("collision_spheres", {})
    if isinstance(collision_spheres, Mapping):
        required_links.update(str(value) for value in collision_spheres)

    extra_links = kinematics.get("extra_links") or {}
    if not isinstance(extra_links, Mapping):
        raise ConfigurationError("kinematics.extra_links must be a mapping or null")
    missing_links = sorted(required_links - urdf_links - set(extra_links))
    missing_joints = sorted(set(joint_names) - urdf_joints)
    if missing_links:
        raise ConfigurationError(
            f"CuRobo config references links absent from URDF: {missing_links}"
        )
    if missing_joints:
        raise ConfigurationError(
            f"CuRobo config references joints absent from URDF: {missing_joints}"
        )


def load_robot_contract(path: str | Path) -> RobotContract:
    """Validate the stable fields used by the ROS/CuRobo boundary."""
    config_path = Path(path).expanduser().resolve()
    data = _load_yaml(config_path)
    kinematics = data.get("kinematics")
    if not isinstance(kinematics, Mapping):
        raise ConfigurationError("gento_luna.yml must contain a kinematics mapping")
    cspace = kinematics.get("cspace")
    if not isinstance(cspace, Mapping):
        raise ConfigurationError("kinematics.cspace must be a mapping")

    names_value = cspace.get("joint_names")
    if not isinstance(names_value, Sequence) or isinstance(names_value, (str, bytes)):
        raise ConfigurationError("kinematics.cspace.joint_names must be a sequence")
    joint_names = tuple(str(item) for item in names_value)
    if not joint_names or any(not item for item in joint_names):
        raise ConfigurationError("joint_names must contain non-empty names")
    if len(set(joint_names)) != len(joint_names):
        raise ConfigurationError("joint_names contains duplicates")

    defaults = _float_vector(
        cspace.get("default_joint_position"),
        len(joint_names),
        "kinematics.cspace.default_joint_position",
    )
    for key in (
        "acceleration_scale",
        "cspace_distance_weight",
        "jerk_scale",
        "max_acceleration",
        "max_jerk",
        "null_space_maximum_distance",
        "null_space_weight",
        "velocity_scale",
    ):
        if key in cspace:
            _float_vector(cspace[key], len(joint_names), f"kinematics.cspace.{key}")

    base_link = str(kinematics.get("base_link", ""))
    if not base_link:
        raise ConfigurationError("kinematics.base_link is required")
    tool_frames_value = kinematics.get("tool_frames", ())
    if not isinstance(tool_frames_value, Sequence) or isinstance(
        tool_frames_value, (str, bytes)
    ):
        raise ConfigurationError("kinematics.tool_frames must be a sequence")
    tool_frames = tuple(str(item) for item in tool_frames_value)
    if len(set(tool_frames)) != len(tool_frames):
        raise ConfigurationError("tool_frames contains duplicates")

    urdf_value = kinematics.get("urdf_path")
    if not isinstance(urdf_value, str) or not urdf_value:
        raise ConfigurationError("kinematics.urdf_path is required")
    urdf_path = _resolve_resource_path(urdf_value, config_path)
    if not urdf_path.is_file():
        raise ConfigurationError(f"CuRobo URDF does not exist: {urdf_path}")

    asset_root_value = kinematics.get("asset_root_path", "")
    if not isinstance(asset_root_value, str) or not asset_root_value:
        asset_root_path = urdf_path.parent
    else:
        asset_root_path = _resolve_resource_path(asset_root_value, config_path)
    if not asset_root_path.is_dir():
        raise ConfigurationError(
            f"CuRobo asset root does not exist: {asset_root_path}"
        )

    _validate_collision_model(kinematics)
    _validate_urdf_names(
        urdf_path,
        base_link,
        tool_frames,
        joint_names,
        kinematics,
    )

    kinematics["urdf_path"] = str(urdf_path)
    kinematics["asset_root_path"] = str(asset_root_path)

    return RobotContract(
        config_path=config_path,
        urdf_path=urdf_path,
        asset_root_path=asset_root_path,
        base_link=base_link,
        joint_names=joint_names,
        default_joint_position=defaults,
        tool_frames=tool_frames,
        robot_data=data,
    )


@dataclass(frozen=True)
class JointNameMap:
    """Bidirectional names at the CuRobo-to-ROS/MuJoCo boundary."""

    curobo_to_ros: Mapping[str, str]

    def __post_init__(self) -> None:
        values = list(self.curobo_to_ros.values())
        if len(values) != len(set(values)):
            raise ConfigurationError("joint name map is not one-to-one")

    @property
    def ros_to_curobo(self) -> dict[str, str]:
        return {target: source for source, target in self.curobo_to_ros.items()}

    def to_ros(self, names: Sequence[str]) -> list[str]:
        return [self.curobo_to_ros.get(name, name) for name in names]

    def to_curobo(self, names: Sequence[str]) -> list[str]:
        inverse = self.ros_to_curobo
        return [inverse.get(name, name) for name in names]


def load_joint_name_map(path: str | Path, contract: RobotContract) -> JointNameMap:
    data = _load_yaml(Path(path).expanduser().resolve())
    value = data.get("curobo_to_ros", {})
    if not isinstance(value, Mapping):
        raise ConfigurationError("curobo_to_ros must be a mapping")
    mapping = JointNameMap({str(source): str(target) for source, target in value.items()})
    unknown = sorted(set(mapping.curobo_to_ros) - set(contract.joint_names))
    if unknown:
        raise ConfigurationError(f"joint name map contains unknown CuRobo joints: {unknown}")
    mapped = mapping.to_ros(contract.joint_names)
    if len(set(mapped)) != len(mapped):
        raise ConfigurationError("mapped ROS joint names are not unique")
    return mapping
