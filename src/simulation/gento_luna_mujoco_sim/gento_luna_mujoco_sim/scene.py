"""Validate the shared world description and compose it with the robot MJCF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import yaml


def _vector(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence")
    if len(value) != length:
        raise ValueError(f"{label} has {len(value)} values; expected {length}")
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only numbers") from exc
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} contains NaN or Inf")
    return result


def _numbers(values: Sequence[float]) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def load_world_scene(path: str | Path, expected_frame: str = "base_Link") -> dict[str, Any]:
    """Load and validate the subset of the neutral scene used by MuJoCo."""
    scene_path = Path(path).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"world scene does not exist: {scene_path}")
    data = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        raise ValueError(f"expected world schema_version 2: {scene_path}")
    if data.get("frame_id") != expected_frame:
        raise ValueError(
            f"world frame_id={data.get('frame_id')!r} does not match "
            f"MuJoCo root frame {expected_frame!r}"
        )
    if data.get("representation") != "base_frame_axis_aligned_bounding_boxes":
        raise ValueError("unsupported world representation")
    entries = data.get("cuboid")
    if not isinstance(entries, list) or not entries:
        raise ValueError("world cuboid must be a non-empty list")

    names: set[str] = set()
    for index, entry in enumerate(entries):
        label = f"cuboid[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} must be a mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label}.name must be a non-empty string")
        if name in names:
            raise ValueError(f"duplicate cuboid name {name!r}")
        names.add(name)
        dims = _vector(entry.get("dims"), 3, f"{label}.dims")
        if any(value <= 0.0 for value in dims):
            raise ValueError(f"{label}.dims must be positive")
        pose = _vector(entry.get("pose"), 7, f"{label}.pose")
        if abs(math.sqrt(sum(value * value for value in pose[3:])) - 1.0) > 1.0e-3:
            raise ValueError(f"{label}.pose quaternion must be normalized")
        body_type = entry.get("body_type", "static")
        if body_type not in ("static", "dynamic"):
            raise ValueError(f"unsupported {label}.body_type={body_type!r}")
        if body_type == "dynamic":
            mass = entry.get("mass")
            if isinstance(mass, bool) or not isinstance(mass, (int, float)):
                raise ValueError(f"dynamic {label} requires a numeric mass")
            if not math.isfinite(float(mass)) or float(mass) <= 0.0:
                raise ValueError(f"dynamic {label}.mass must be finite and positive")
        friction = _vector(
            entry.get("friction", [0.9, 0.02, 0.002]), 3, f"{label}.friction"
        )
        if any(value < 0.0 for value in friction):
            raise ValueError(f"{label}.friction must be non-negative")
    return data


def _configure_model_paths(root: ET.Element, model_path: Path) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    meshdir = compiler.get("meshdir")
    if meshdir and not Path(meshdir).is_absolute():
        compiler.set("meshdir", str((model_path.parent / meshdir).resolve()))


def _apply_physics(root: ET.Element, scene: Mapping[str, Any]) -> None:
    physics = scene.get("physics", {})
    if not isinstance(physics, Mapping):
        raise ValueError("physics must be a mapping")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(float(physics.get("timestep", 0.002))))
    gravity = _vector(
        physics.get("gravity", [0, 0, -9.81]), 3, "physics.gravity"
    )
    option.set("gravity", _numbers(gravity))
    option.set("integrator", str(physics.get("integrator", "implicitfast")))
    solver = physics.get("solver", {})
    if not isinstance(solver, Mapping):
        raise ValueError("physics.solver must be a mapping")
    settings = {
        "solver": solver.get("algorithm", "Newton"),
        "cone": solver.get("cone", "elliptic"),
        "iterations": int(solver.get("iterations", 100)),
        "tolerance": float(solver.get("tolerance", 1.0e-10)),
        "impratio": float(solver.get("impratio", 10.0)),
        "noslip_iterations": int(solver.get("noslip_iterations", 0)),
    }
    for key, value in settings.items():
        option.set(key, str(value))


def _apply_environment(root: ET.Element, world: ET.Element, scene: Mapping[str, Any]) -> None:
    physics = scene.get("physics", {})
    visual = scene.get("visual", {})
    if not isinstance(visual, Mapping):
        raise ValueError("visual must be a mapping")
    ground_physics = physics.get("ground", {}) if isinstance(physics, Mapping) else {}
    ground_visual = visual.get("ground", {})
    if not isinstance(ground_physics, Mapping) or not isinstance(ground_visual, Mapping):
        raise ValueError("ground configuration must be a mapping")
    floor = world.find("geom[@name='floor']")
    if floor is None:
        floor = ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.001")
    floor_friction = _vector(
        ground_physics.get("friction", [0.9, 0.02, 0.002]),
        3,
        "physics.ground.friction",
    )
    floor_size = _vector(
        ground_visual.get("size", [5.0, 5.0, 0.1]),
        3,
        "visual.ground.size",
    )
    floor.set("friction", _numbers(floor_friction))
    floor.set("size", _numbers(floor_size))

    camera = visual.get("camera", {})
    if not isinstance(camera, Mapping):
        raise ValueError("visual.camera must be a mapping")
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    camera_center = _vector(
        camera.get("center", [0, 0, 0.9]), 3, "visual.camera.center"
    )
    statistic.set("center", _numbers(camera_center))
    statistic.set("extent", str(float(camera.get("extent", 3.0))))


_CUBE_PALETTE = (
    ("cube_tech_blue_mat", "0.26 0.52 0.78 1"),
    ("cube_slate_cyan_mat", "0.35 0.58 0.70 1"),
    ("cube_mist_blue_mat", "0.45 0.56 0.68 1"),
    ("cube_steel_accent_mat", "0.32 0.46 0.62 1"),
    ("cube_soft_teal_mat", "0.38 0.56 0.62 1"),
)

_PLACE_SLOT_MARKERS = (
    ("place_slot_marker_1", (0.32, 0.84, 1.0008)),
    ("place_slot_marker_2", (0.00, 0.84, 1.0008)),
    ("place_slot_marker_3", (0.16, 0.84, 1.0008)),
)


def _apply_visual_theme(root: ET.Element, world: ET.Element) -> None:
    """Apply studio lighting, skybox, floor grid, and surface materials (visual-only)."""
    visual_el = root.find("visual")
    if visual_el is None:
        visual_el = ET.SubElement(root, "visual")
    global_el = visual_el.find("global")
    if global_el is None:
        global_el = ET.SubElement(visual_el, "global")
    global_el.set("offwidth", "1920")
    global_el.set("offheight", "1080")
    global_el.set("azimuth", "138")
    global_el.set("elevation", "-24")

    quality_el = visual_el.find("quality")
    if quality_el is None:
        quality_el = ET.SubElement(visual_el, "quality")
    quality_el.set("shadowsize", "4096")
    quality_el.set("offsamples", "4")

    map_el = visual_el.find("map")
    if map_el is None:
        map_el = ET.SubElement(visual_el, "map")
    map_el.set("fogstart", "6.0")
    map_el.set("fogend", "16.0")
    map_el.set("znear", "0.02")
    map_el.set("zfar", "30.0")

    headlight_el = visual_el.find("headlight")
    if headlight_el is None:
        headlight_el = ET.SubElement(visual_el, "headlight")
    headlight_el.set("ambient", "0.18 0.18 0.18")
    headlight_el.set("diffuse", "0.22 0.22 0.22")
    headlight_el.set("specular", "0.05 0.05 0.05")

    rgba_el = visual_el.find("rgba")
    if rgba_el is None:
        rgba_el = ET.SubElement(visual_el, "rgba")
    rgba_el.set("haze", "0.890 0.906 0.925 1")
    rgba_el.set("fog", "0.890 0.906 0.925 1")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    existing_tex = {el.get("name") for el in asset.findall("texture")}
    existing_mat = {el.get("name") for el in asset.findall("material")}

    if "lab_skybox" not in existing_tex:
        ET.SubElement(
            asset,
            "texture",
            name="lab_skybox",
            type="skybox",
            builtin="gradient",
            rgb1="0.549 0.608 0.667",
            rgb2="0.890 0.906 0.925",
            width="512",
            height="512",
        )
    if "lab_floor_tex" not in existing_tex:
        ET.SubElement(
            asset,
            "texture",
            name="lab_floor_tex",
            type="2d",
            builtin="checker",
            rgb1="0.718 0.749 0.780",
            rgb2="0.694 0.725 0.757",
            mark="edge",
            markrgb="0.640 0.675 0.710",
            width="512",
            height="512",
        )

    materials = (
        (
            "lab_floor_mat",
            {
                "texture": "lab_floor_tex",
                "texrepeat": "24 24",
                "texuniform": "true",
                "reflectance": "0.02",
                "shininess": "0.10",
                "specular": "0.06",
            },
        ),
        (
            "fixture_light_mat",
            {
                "rgba": "0.80 0.84 0.88 1",
                "specular": "0.12",
                "shininess": "0.20",
                "reflectance": "0.0",
            },
        ),
        (
            "slot_pad_mat",
            {
                "rgba": "0.28 0.52 0.78 0.42",
                "specular": "0.06",
                "shininess": "0.10",
            },
        ),
        (
            "workcell_ring_mat",
            {
                "rgba": "0.28 0.52 0.78 0.22",
                "specular": "0.04",
                "shininess": "0.08",
            },
        ),
    )
    for name, attrs in materials:
        if name not in existing_mat:
            ET.SubElement(asset, "material", name=name, **attrs)
    for name, rgba in _CUBE_PALETTE:
        if name not in existing_mat:
            ET.SubElement(
                asset,
                "material",
                name=name,
                rgba=rgba,
                specular="0.20",
                shininess="0.30",
            )

    # Neutral white 3-point lighting with natural shadows and no harsh glare.
    for old_light in list(world.findall("light")):
        world.remove(old_light)
    ET.SubElement(
        world,
        "light",
        name="studio_key",
        pos="1.8 -1.6 3.0",
        dir="-0.55 0.50 -0.95",
        directional="true",
        castshadow="true",
        diffuse="0.55 0.55 0.55",
        specular="0.12 0.12 0.12",
    )
    ET.SubElement(
        world,
        "light",
        name="studio_fill",
        pos="-1.8 1.8 2.2",
        dir="0.55 -0.55 -0.75",
        directional="true",
        castshadow="false",
        diffuse="0.20 0.20 0.20",
        specular="0.03 0.03 0.03",
    )
    ET.SubElement(
        world,
        "light",
        name="studio_rim",
        pos="-1.4 -1.4 2.4",
        dir="0.45 0.45 -0.80",
        directional="true",
        castshadow="false",
        diffuse="0.12 0.12 0.12",
        specular="0.05 0.05 0.05",
    )

    floor = world.find("geom[@name='floor']")
    if floor is not None:
        floor.set("material", "lab_floor_mat")
        floor.attrib.pop("rgba", None)

    # Visual-only decorative pads (contype=0, conaffinity=0): zero physics effect.
    ET.SubElement(
        world,
        "geom",
        name="workcell_base_pad",
        type="cylinder",
        size="0.42 0.0005",
        pos="0 0 0.0005",
        material="workcell_ring_mat",
        contype="0",
        conaffinity="0",
        group="2",
    )
    for marker_name, pos in _PLACE_SLOT_MARKERS:
        ET.SubElement(
            world,
            "geom",
            name=marker_name,
            type="box",
            size="0.048 0.048 0.0008",
            pos=_numbers(pos),
            material="slot_pad_mat",
            contype="0",
            conaffinity="0",
            group="2",
        )


def _static_material_for(name: str) -> str | None:
    if name.endswith(("_table_top", "_table_body")) or name.startswith("bin_"):
        return "fixture_light_mat"
    return None


def _add_cuboids(world: ET.Element, scene: Mapping[str, Any]) -> None:
    visual = scene.get("visual", {})
    static_rgba = _vector(
        visual.get("static_geometry_rgba", [0.5, 0.55, 0.6, 1]),
        4,
        "visual.static_geometry_rgba",
    )
    dynamic_rgba = _vector(
        visual.get("dynamic_object_rgba", [0.2, 0.65, 0.3, 1]),
        4,
        "visual.dynamic_object_rgba",
    )
    dynamic_index = 0
    for entry in scene["cuboid"]:
        name = str(entry["name"])
        dims = _vector(entry["dims"], 3, f"{name}.dims")
        pose = _vector(entry["pose"], 7, f"{name}.pose")
        attributes = {
            "type": "box",
            "size": _numbers([value * 0.5 for value in dims]),
            "friction": _numbers(entry.get("friction", [0.9, 0.02, 0.002])),
            "condim": "4",
        }
        if entry.get("body_type", "static") == "static":
            mat = _static_material_for(name)
            appearance = {"material": mat} if mat else {"rgba": _numbers(static_rgba)}
            ET.SubElement(
                world,
                "geom",
                name=name,
                pos=_numbers(pose[:3]),
                quat=_numbers(pose[3:]),
                **appearance,
                **attributes,
            )
        else:
            mat_name = _CUBE_PALETTE[dynamic_index % len(_CUBE_PALETTE)][0]
            dynamic_index += 1
            body = ET.SubElement(
                world,
                "body",
                name=name,
                pos=_numbers(pose[:3]),
                quat=_numbers(pose[3:]),
            )
            ET.SubElement(body, "freejoint", name=f"{name}_free")
            ET.SubElement(
                body,
                "geom",
                name=f"{name}_geom",
                mass=str(float(entry["mass"])),
                material=mat_name,
                **attributes,
            )


def _apply_floating_base(
    root: ET.Element,
    world: ET.Element,
    *,
    wheel_brake_kp: float,
    wheel_brake_kv: float,
    base_initial_z_m: float = -0.0115,
) -> None:
    """Add a 6-DOF freejoint to ``base_Link`` and enable wheel parking brakes."""
    base_body = next(
        (body for body in world.findall("body") if body.get("name") == "base_Link"),
        None,
    )
    if base_body is None:
        raise ValueError("MuJoCo model has no base_Link body for floating_base")
    if base_body.find("freejoint") is None:
        freejoint = ET.Element("freejoint", name="base_free_joint")
        base_body.insert(0, freejoint)
    base_body.set("pos", _numbers([0.0, 0.0, base_initial_z_m]))

    for joint in base_body.iter("joint"):
        name = joint.get("name", "")
        if "wheel_joint" in name:
            joint.set("actuatorfrcrange", "-100 100")

    actuator = root.find("actuator")
    if actuator is not None:
        for act in actuator:
            name = act.get("name", "")
            if "wheel_joint" in name:
                act.set("kp", str(float(wheel_brake_kp)))
                act.set("kv", str(float(wheel_brake_kv)))
                act.set("forcerange", "-100 100")


_FINGER_COLLISION_GEOMS = (
    "Arm_L10_Link_col0",
    "Arm_L11_Link_col0",
    "Arm_R10_Link_col0",
    "Arm_R11_Link_col0",
)


def _apply_finger_contact_properties(world: ET.Element) -> None:
    """Enable torsional friction (condim=4) on gripper finger collision geoms."""
    for geom in world.iter("geom"):
        if geom.get("name") in _FINGER_COLLISION_GEOMS:
            geom.set("condim", "4")
            geom.set("friction", "1.2 0.08 0.002")


def load_model_with_scene(
    mujoco: Any,
    model_path: str | Path,
    scene_path: str | Path,
    *,
    floating_base: bool = False,
    wheel_brake_kp: float = 500.0,
    wheel_brake_kv: float = 30.0,
):
    """Compile the checked-in robot MJCF together with the shared YAML world."""
    resolved_model = Path(model_path).expanduser().resolve()
    scene = load_world_scene(scene_path)
    tree = ET.parse(resolved_model)
    root = tree.getroot()
    _configure_model_paths(root, resolved_model)
    _apply_physics(root, scene)
    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"MuJoCo model has no worldbody: {resolved_model}")
    if floating_base:
        _apply_floating_base(
            root,
            world,
            wheel_brake_kp=wheel_brake_kp,
            wheel_brake_kv=wheel_brake_kv,
        )
    _apply_finger_contact_properties(world)
    _apply_environment(root, world, scene)
    _apply_visual_theme(root, world)
    _add_cuboids(world, scene)
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml)
