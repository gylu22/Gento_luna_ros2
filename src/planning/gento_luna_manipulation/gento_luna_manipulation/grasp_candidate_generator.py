"""Config-driven multi-candidate grasp pose generator (ROS-independent)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


def _normalize_quaternion(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    if not all(math.isfinite(v) for v in (w, x, y, z)):
        raise ValueError("quaternion values must be finite")
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1.0e-9:
        raise ValueError("quaternion norm must be positive")
    return (w / norm, x / norm, y / norm, z / norm)


def _quat_multiply(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_from_axis_angle(
    axis: tuple[float, float, float], angle_rad: float
) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def _rotate_vector(
    q: Sequence[float], v: Sequence[float]
) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _extract_yaw_rad(q: Sequence[float]) -> float:
    w, x, y, z = _normalize_quaternion(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass(frozen=True)
class GraspTemplate:
    """Object-centric grasp template and expansion parameters."""

    base_grasp_in_object: tuple[float, float, float, float, float, float, float]
    yaw_angles_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    tilt_angles_deg: tuple[float, ...] = (0.0,)
    align_to_world_z: bool = True
    min_tcp_z_m: float = 0.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> GraspTemplate:
        pose = raw.get("base_grasp_in_object")
        if not isinstance(pose, Sequence) or len(pose) != 7:
            raise ValueError(
                "base_grasp_in_object must be a 7-element [x,y,z,qw,qx,qy,qz] list"
            )
        pos = tuple(float(v) for v in pose[:3])
        if not all(math.isfinite(v) for v in pos):
            raise ValueError("base_grasp_in_object position must be finite")
        quat = _normalize_quaternion(pose[3:])
        yaws = tuple(float(a) for a in raw.get("yaw_angles_deg", (0.0,)))
        tilts = tuple(float(a) for a in raw.get("tilt_angles_deg", (0.0,)))
        if not yaws or not all(math.isfinite(a) for a in yaws):
            raise ValueError("yaw_angles_deg must be a non-empty finite sequence")
        if not tilts or not all(math.isfinite(a) for a in tilts):
            raise ValueError("tilt_angles_deg must be a non-empty finite sequence")
        min_z = float(raw.get("min_tcp_z_m", 0.0))
        if not math.isfinite(min_z):
            raise ValueError("min_tcp_z_m must be finite")
        return cls(
            base_grasp_in_object=(*pos, *quat),
            yaw_angles_deg=yaws,
            tilt_angles_deg=tilts,
            align_to_world_z=bool(raw.get("align_to_world_z", True)),
            min_tcp_z_m=min_z,
        )


class GraspCandidateGenerator:
    """Expand per-object YAML templates into filtered base-frame grasp poses."""

    def __init__(
        self,
        default_template: GraspTemplate,
        object_templates: Mapping[str, GraspTemplate],
    ) -> None:
        self._default_template = default_template
        self._object_templates = dict(object_templates)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GraspCandidateGenerator:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, Mapping) or "default" not in data:
            raise ValueError(
                f"grasp templates file {path} must define a top-level 'default' entry"
            )
        default_template = GraspTemplate.from_mapping(data["default"])
        objects_raw = data.get("objects") or {}
        if not isinstance(objects_raw, Mapping):
            raise ValueError(f"'objects' in {path} must be a mapping")
        object_templates = {
            str(name): GraspTemplate.from_mapping(cfg)
            for name, cfg in objects_raw.items()
        }
        return cls(default_template, object_templates)

    def template_for(self, object_name: str) -> GraspTemplate:
        return self._object_templates.get(object_name, self._default_template)

    def generate(
        self,
        object_name: str,
        object_pose_wxyz: Sequence[float],
        *,
        max_candidates: int = 16,
    ) -> list[list[float]]:
        """Generate up to max_candidates base_Link grasp poses [x,y,z,qw,qx,qy,qz]."""
        if len(object_pose_wxyz) != 7:
            raise ValueError("object_pose_wxyz must contain 7 values")
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        obj_pos = tuple(float(v) for v in object_pose_wxyz[:3])
        if not all(math.isfinite(v) for v in obj_pos):
            raise ValueError("object_pose position must be finite")
        obj_quat = _normalize_quaternion(object_pose_wxyz[3:])

        template = self.template_for(object_name)
        if template.align_to_world_z:
            ref_quat = _quat_from_axis_angle((0.0, 0.0, 1.0), _extract_yaw_rad(obj_quat))
        else:
            ref_quat = obj_quat

        base_offset = template.base_grasp_in_object[:3]
        base_quat = template.base_grasp_in_object[3:]

        # Order by smaller tilt magnitude first so clean vertical grasps lead.
        ordered_tilts = sorted(template.tilt_angles_deg, key=lambda a: abs(a))
        candidates: list[list[float]] = []
        for tilt_deg in ordered_tilts:
            tilt_q = _quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(tilt_deg))
            for yaw_deg in template.yaw_angles_deg:
                yaw_q = _quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(yaw_deg))
                rot_ref = _quat_multiply(ref_quat, yaw_q)
                offset_base = _rotate_vector(rot_ref, base_offset)
                pos = (
                    obj_pos[0] + offset_base[0],
                    obj_pos[1] + offset_base[1],
                    obj_pos[2] + offset_base[2],
                )
                if pos[2] < template.min_tcp_z_m:
                    continue
                # Compose: world-aligned yaw -> base grasp orientation -> local finger-axis tilt.
                grasp_quat = _normalize_quaternion(
                    _quat_multiply(_quat_multiply(rot_ref, base_quat), tilt_q)
                )
                candidates.append([*pos, *grasp_quat])
                if len(candidates) >= max_candidates:
                    return candidates
        return candidates
