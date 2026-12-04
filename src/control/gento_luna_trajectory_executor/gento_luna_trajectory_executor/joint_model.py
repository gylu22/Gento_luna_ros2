"""Load the controlled-joint contract and limits from the description URDF."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import yaml


@dataclass(frozen=True)
class JointLimit:
    lower: float
    upper: float
    velocity: float


@dataclass(frozen=True)
class JointModel:
    names: tuple[str, ...]
    limits: dict[str, JointLimit]


def load_joint_model(
    config_path: str | Path | None = None,
    urdf_path: str | Path | None = None,
) -> JointModel:
    """Load the fixed 22-joint controller order and its URDF limits."""
    if config_path is None:
        executor_share = Path(
            get_package_share_directory("gento_luna_trajectory_executor")
        )
        config_path = executor_share / "config" / "controlled_joints.yaml"
    if urdf_path is None:
        description_share = Path(
            get_package_share_directory("gento_luna_description")
        )
        urdf_path = description_share / "urdf" / "gento_luna.urdf"

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("controlled-joint configuration must be a mapping")
    values = config.get("controlled_joints")
    if not isinstance(values, list):
        raise ValueError("controlled_joints must be a list")
    names = tuple(str(value) for value in values)
    if len(names) != 22 or len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("controlled_joints must contain 22 unique non-empty names")

    root = ET.parse(Path(urdf_path)).getroot()
    limits: dict[str, JointLimit] = {}
    for joint in root.findall("joint"):
        name = str(joint.get("name", ""))
        if name not in names:
            continue
        limit = joint.find("limit")
        if limit is None:
            raise ValueError(f"controlled joint {name!r} has no URDF limit")
        limits[name] = JointLimit(
            lower=float(limit.attrib["lower"]),
            upper=float(limit.attrib["upper"]),
            velocity=float(limit.attrib["velocity"]),
        )
    missing = sorted(set(names) - set(limits))
    if missing:
        raise ValueError(f"controlled joints missing from URDF: {missing}")
    return JointModel(names=names, limits=limits)


def ordered_values(
    names: Iterable[str],
    values: Iterable[float],
    expected: tuple[str, ...],
    label: str = "joint values",
) -> list[float]:
    """Reorder a named vector and reject malformed or incomplete input."""
    names_list = list(names)
    values_list = [float(value) for value in values]
    if len(names_list) != len(values_list):
        raise ValueError(f"{label}: joint name and value lengths differ")
    if len(set(names_list)) != len(names_list):
        raise ValueError(f"{label}: duplicate joint names")
    mapping = dict(zip(names_list, values_list))
    missing = [name for name in expected if name not in mapping]
    if missing:
        raise ValueError(f"{label}: missing controlled joints: {missing}")
    ordered = [mapping[name] for name in expected]
    if not all(math.isfinite(value) for value in ordered):
        raise ValueError(f"{label}: contains NaN or Inf")
    return ordered
